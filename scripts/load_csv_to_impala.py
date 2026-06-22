"""
Load CSV data from customer into ml_raw.operational_timeseries (Impala).

Workflow:
  1. Read CSV and show detected columns + sample rows
  2. Present interactive mapping: match CSV columns to required Impala columns
  3. Validate mapped rows (types, nulls, date format)
  4. Load to ml_raw.operational_timeseries via batch INSERT

Required Impala columns:
  record_id         STRING (auto-generated UUID — never in CSV)
  unit_id           STRING  — operational unit code (e.g. OPS001, UNIT-101)
  activity_date     DATE    — YYYY-MM-DD
  active_workforce  DOUBLE  — number of active workforce
  activity_count    DOUBLE  — total activity count for the unit (optional, defaults to 0)
  region            STRING  — region/area classification (optional)
  source_system     STRING  — source system tag (auto-filled if not in CSV)
  ingested_at       TIMESTAMP (auto-generated at load time)

Usage:
  # Dry run — show mapping and validation without writing to Impala
  python scripts/load_csv_to_impala.py data.csv --dry-run

  # Interactive mapping
  python scripts/load_csv_to_impala.py data.csv

  # Pre-specify column mapping (skip interactive prompts)
  python scripts/load_csv_to_impala.py data.csv \\
    --map unit_id=kode_unit \\
    --map activity_date=tanggal \\
    --map active_workforce=jumlah_aktif \\
    --map activity_count=total_aktivitas

  # Change date format if CSV uses DD/MM/YYYY
  python scripts/load_csv_to_impala.py data.csv --date-format "%d/%m/%Y"

  # Limit batch size for large CSVs
  python scripts/load_csv_to_impala.py data.csv --batch-size 500

  # Skip confirmation prompt (for automation)
  python scripts/load_csv_to_impala.py data.csv --yes
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import uuid
from datetime import datetime, date
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Project root on sys.path so src.* imports work when running from any dir
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Required Impala columns and their types
# ---------------------------------------------------------------------------

# Columns the user MUST map from their CSV
_REQUIRED_COLUMNS: list[str] = ["unit_id", "activity_date", "active_workforce"]

# Optional columns — use defaults when not mapped
_OPTIONAL_COLUMNS: dict[str, Any] = {
    "activity_count": 0.0,
    "region":         "unknown",
    "source_system":  "csv_import",
}

# Auto-generated — never from CSV
_AUTO_COLUMNS = {"record_id", "ingested_at"}

# Common aliases that auto-match without user input
_AUTO_ALIASES: dict[str, list[str]] = {
    "unit_id": ["unit_id", "kode_unit", "unit", "id_unit", "unit_code", "unitid"],
    "activity_date": ["activity_date", "tanggal", "date", "tgl", "tgl_aktivitas", "tanggal_aktivitas", "periode"],
    "active_workforce": ["active_workforce", "jumlah_aktif", "workforce_aktif", "aktif", "tenaga_aktif",
                         "active", "workforce", "jumlah_tenaga_kerja", "jumlah_karyawan"],
    "activity_count": ["activity_count", "total_aktivitas", "jumlah_aktivitas", "aktivitas", "count", "total"],
    "region": ["region", "wilayah", "area", "regional", "daerah"],
    "source_system": ["source_system", "sumber", "sistem", "source"],
}


# ---------------------------------------------------------------------------
# CSV reading
# ---------------------------------------------------------------------------

def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Return (headers, rows) from a CSV file. Handles BOM and common encodings."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            with open(path, newline="", encoding=encoding) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            if not rows:
                raise ValueError("CSV is empty (no data rows).")
            headers = list(rows[0].keys())
            return headers, rows
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path} — try saving as UTF-8.")


def print_sample(headers: list[str], rows: list[dict]) -> None:
    print(f"\nDetected {len(rows)} rows, {len(headers)} columns:")
    print("  " + " | ".join(headers))
    print("  " + "-" * min(80, sum(len(h) + 3 for h in headers)))
    for row in rows[:3]:
        print("  " + " | ".join(str(row.get(h, ""))[:20] for h in headers))
    print()


# ---------------------------------------------------------------------------
# Column mapping
# ---------------------------------------------------------------------------

def auto_map(headers: list[str]) -> dict[str, str]:
    """
    Try to auto-match CSV columns to Impala columns using known aliases.
    Returns {impala_col: csv_col} for matched columns only.
    """
    header_lower = {h.lower().strip().replace(" ", "_"): h for h in headers}
    mapping: dict[str, str] = {}
    for impala_col, aliases in _AUTO_ALIASES.items():
        for alias in aliases:
            if alias in header_lower:
                mapping[impala_col] = header_lower[alias]
                break
    return mapping


def interactive_map(
    headers: list[str],
    current_mapping: dict[str, str],
    all_columns: list[str],
) -> dict[str, str]:
    """
    Present unmapped columns interactively and collect user input.
    Returns completed mapping.
    """
    mapping = dict(current_mapping)
    unmapped = [c for c in all_columns if c not in mapping]

    if not unmapped:
        return mapping

    print("Column mapping required. Enter the CSV column name for each field.")
    print(f"Available CSV columns: {headers}\n")

    for impala_col in unmapped:
        is_required = impala_col in _REQUIRED_COLUMNS
        default = _OPTIONAL_COLUMNS.get(impala_col)
        tag = "[REQUIRED]" if is_required else f"[optional, default: {default!r}]"

        while True:
            raw = input(f"  {impala_col} {tag}  > ").strip()

            if not raw:
                if is_required:
                    print("    This column is required. Press Ctrl+C to abort.")
                    continue
                # Use default — no CSV column for this
                break

            if raw in headers:
                mapping[impala_col] = raw
                break

            # Fuzzy hint
            hints = [h for h in headers if raw.lower() in h.lower()]
            if hints:
                print(f"    Column '{raw}' not found. Did you mean: {hints}?")
            else:
                print(f"    Column '{raw}' not found. Available: {headers}")

    return mapping


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _parse_date(value: str, fmt: str) -> date | None:
    value = value.strip()
    if not value:
        return None
    try:
        return datetime.strptime(value, fmt).date()
    except ValueError:
        return None


def _parse_double(value: str) -> float | None:
    value = value.strip().replace(",", ".")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def validate_and_transform(
    rows: list[dict],
    mapping: dict[str, str],
    date_format: str,
    source_system: str,
) -> tuple[list[dict], list[str]]:
    """
    Validate and transform CSV rows into Impala-ready dicts.

    Returns (valid_rows, error_messages).
    """
    valid: list[dict] = []
    errors: list[str] = []
    now = datetime.now(__import__("datetime").timezone.utc).replace(tzinfo=None)

    for i, row in enumerate(rows, start=2):  # row 1 = header
        record: dict[str, Any] = {
            "record_id":   str(uuid.uuid4()),
            "ingested_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        }
        row_errors: list[str] = []

        # unit_id
        unit_id_col = mapping.get("unit_id")
        unit_id = row.get(unit_id_col, "").strip() if unit_id_col else ""
        if not unit_id:
            row_errors.append("unit_id is empty")
        record["unit_id"] = unit_id

        # activity_date
        date_col = mapping.get("activity_date")
        raw_date = row.get(date_col, "").strip() if date_col else ""
        parsed_date = _parse_date(raw_date, date_format)
        if parsed_date is None:
            row_errors.append(f"activity_date '{raw_date}' cannot be parsed with format '{date_format}'")
        record["activity_date"] = parsed_date.isoformat() if parsed_date else None

        # active_workforce
        wf_col = mapping.get("active_workforce")
        raw_wf = row.get(wf_col, "").strip() if wf_col else ""
        parsed_wf = _parse_double(raw_wf)
        if parsed_wf is None:
            row_errors.append(f"active_workforce '{raw_wf}' is not a number")
        elif parsed_wf < 0:
            row_errors.append(f"active_workforce {parsed_wf} is negative")
        record["active_workforce"] = parsed_wf

        # activity_count (optional)
        ac_col = mapping.get("activity_count")
        if ac_col and ac_col in row:
            parsed_ac = _parse_double(row.get(ac_col, ""))
            record["activity_count"] = parsed_ac if parsed_ac is not None else 0.0
        else:
            record["activity_count"] = float(_OPTIONAL_COLUMNS["activity_count"])

        # region (optional)
        region_col = mapping.get("region")
        if region_col and region_col in row:
            record["region"] = row.get(region_col, "").strip() or _OPTIONAL_COLUMNS["region"]
        else:
            record["region"] = _OPTIONAL_COLUMNS["region"]

        # source_system (optional override from CSV, else CLI arg)
        ss_col = mapping.get("source_system")
        if ss_col and ss_col in row:
            record["source_system"] = row.get(ss_col, "").strip() or source_system
        else:
            record["source_system"] = source_system

        if row_errors:
            errors.append(f"Row {i}: " + "; ".join(row_errors))
        else:
            valid.append(record)

    return valid, errors


# ---------------------------------------------------------------------------
# Impala write
# ---------------------------------------------------------------------------

_INSERT_SQL = """
INSERT INTO ml_raw.operational_timeseries
    (record_id, unit_id, activity_date, active_workforce,
     activity_count, region, source_system, ingested_at)
VALUES
    (%(record_id)s, %(unit_id)s, %(activity_date)s, %(active_workforce)s,
     %(activity_count)s, %(region)s, %(source_system)s, %(ingested_at)s)
"""


def write_to_impala(records: list[dict], batch_size: int) -> int:
    from src.impala.client import execute_many

    total = 0
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        # execute_many expects list of tuples matching positional args
        params_list = [
            (
                r["record_id"],
                r["unit_id"],
                r["activity_date"],
                r["active_workforce"],
                r["activity_count"],
                r["region"],
                r["source_system"],
                r["ingested_at"],
            )
            for r in batch
        ]
        sql_positional = """
            INSERT INTO ml_raw.operational_timeseries
                (record_id, unit_id, activity_date, active_workforce,
                 activity_count, region, source_system, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        execute_many(sql_positional, params_list)
        total += len(batch)
        print(f"  Inserted batch {start // batch_size + 1}: {total}/{len(records)} rows")

    return total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Load customer CSV into ml_raw.operational_timeseries (Impala)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("csv_file", metavar="CSV_FILE", help="Path to the customer CSV file")
    parser.add_argument(
        "--map", metavar="IMPALA_COL=CSV_COL", action="append", default=[],
        help="Pre-specify a column mapping. Repeat for multiple columns.",
    )
    parser.add_argument(
        "--date-format", default="%Y-%m-%d",
        help="strptime format for activity_date column (default: %%Y-%%m-%%d). "
             "Examples: %%d/%%m/%%Y for DD/MM/YYYY",
    )
    parser.add_argument(
        "--source-system", default="csv_import",
        help="Value for the source_system column (default: csv_import)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=200,
        help="Number of rows per INSERT batch (default: 200)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate and show mapping without writing to Impala",
    )
    parser.add_argument(
        "--yes", "-y", action="store_true",
        help="Skip confirmation prompt before writing",
    )
    parser.add_argument(
        "--skip-errors", action="store_true",
        help="Write valid rows even if some rows have validation errors (default: abort on any error)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    if not csv_path.exists():
        print(f"ERROR: File not found: {csv_path}")
        return 1

    # ── Read CSV ──────────────────────────────────────────────────────────────
    print(f"\nReading {csv_path} ...")
    try:
        headers, rows = read_csv(csv_path)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    print_sample(headers, rows)

    # ── Build mapping ─────────────────────────────────────────────────────────
    # Start with auto-detect
    mapping = auto_map(headers)

    # Apply --map args
    for arg in args.map:
        if "=" not in arg:
            print(f"ERROR: --map must be IMPALA_COL=CSV_COL, got: {arg!r}")
            return 1
        impala_col, csv_col = arg.split("=", 1)
        impala_col = impala_col.strip()
        csv_col = csv_col.strip()
        if csv_col not in headers:
            print(f"ERROR: CSV column '{csv_col}' not found. Available: {headers}")
            return 1
        mapping[impala_col] = csv_col

    # Auto-detected columns
    if mapping:
        print("Auto-detected column mapping:")
        for ic, cc in mapping.items():
            print(f"  {ic:25s} <- {cc}")
        print()

    # Interactive for anything still unmapped
    all_mappable = _REQUIRED_COLUMNS + list(_OPTIONAL_COLUMNS.keys())
    unmapped = [c for c in all_mappable if c not in mapping]
    if unmapped and not args.dry_run:
        try:
            mapping = interactive_map(headers, mapping, all_mappable)
        except KeyboardInterrupt:
            print("\nAborted.")
            return 1
    elif unmapped and args.dry_run:
        print("Dry run — skipping interactive mapping for:", unmapped)

    print("\nFinal mapping:")
    for ic in all_mappable:
        if ic in mapping:
            print(f"  {ic:25s} <- CSV column: {mapping[ic]!r}")
        else:
            default = _OPTIONAL_COLUMNS.get(ic, "auto-generated")
            print(f"  {ic:25s}    [default: {default!r}]")
    print()

    # ── Validate ──────────────────────────────────────────────────────────────
    print("Validating rows ...")
    valid_rows, errors = validate_and_transform(rows, mapping, args.date_format, args.source_system)

    if errors:
        print(f"\n  {len(errors)} validation error(s):")
        for e in errors[:20]:
            print(f"    {e}")
        if len(errors) > 20:
            print(f"    ... and {len(errors) - 20} more")
        print()
        if not args.skip_errors:
            print("Aborted. Fix the errors above or re-run with --skip-errors to load valid rows only.")
            return 1
        print(f"--skip-errors: continuing with {len(valid_rows)} valid rows.")
    else:
        print(f"  All {len(valid_rows)} rows valid.")

    if not valid_rows:
        print("No valid rows to load.")
        return 1

    # ── Summary before write ──────────────────────────────────────────────────
    units = sorted({r["unit_id"] for r in valid_rows})
    dates = sorted(r["activity_date"] for r in valid_rows if r["activity_date"])
    print(f"\nReady to load:")
    print(f"  Rows        : {len(valid_rows)}")
    print(f"  Units       : {len(units)} ({', '.join(units[:5])}{'...' if len(units) > 5 else ''})")
    print(f"  Date range  : {dates[0]} → {dates[-1]}" if dates else "  Date range  : unknown")
    print(f"  Target      : ml_raw.operational_timeseries")
    print(f"  Source tag  : {args.source_system}")
    print()

    if args.dry_run:
        print("DRY RUN — no data written to Impala.")
        return 0

    if not args.yes:
        try:
            confirm = input("Proceed? [y/N] ").strip().lower()
        except KeyboardInterrupt:
            print("\nAborted.")
            return 1
        if confirm not in ("y", "yes"):
            print("Aborted.")
            return 1

    # ── Write ─────────────────────────────────────────────────────────────────
    print(f"\nLoading to Impala in batches of {args.batch_size} ...")
    try:
        total = write_to_impala(valid_rows, args.batch_size)
    except Exception as exc:
        print(f"\nERROR: Impala write failed: {exc}")
        print("Check your IMPALA_HOST / IMPALA_USER / IMPALA_PASSWORD env vars.")
        return 1

    print(f"\nDone. {total} rows written to ml_raw.operational_timeseries.")
    print("Next step: run jobs/ml_preprocess_job.py to process the raw data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
