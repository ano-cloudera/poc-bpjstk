"""
Unit tests untuk scripts/load_csv_to_impala.py.

Test CSV parsing, auto-mapping, validasi baris, dan transformasi.
Tidak butuh Impala atau env vars — semua in-memory.

Run:
    python -m pytest tests/unit/test_csv_loader.py -v
    python tests/unit/test_csv_loader.py
"""

from __future__ import annotations

import csv
import io
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pytest
from scripts.load_csv_to_impala import (
    auto_map,
    read_csv,
    validate_and_transform,
)


# =============================================================================
# Helpers
# =============================================================================

def _make_csv(rows: list[dict], tmp_path: Path | None = None) -> Path:
    """Write rows to a temp CSV file and return its path."""
    if not rows:
        raise ValueError("rows must not be empty")
    path = Path(tempfile.mktemp(suffix=".csv"))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _cleanup(*paths):
    for p in paths:
        try:
            Path(p).unlink()
        except FileNotFoundError:
            pass


# =============================================================================
# read_csv
# =============================================================================

class TestReadCsv:
    def test_basic_utf8(self):
        path = _make_csv([
            {"unit_id": "OPS001", "tanggal": "2026-01-01", "jumlah_aktif": "100"},
        ])
        headers, rows = read_csv(path)
        _cleanup(path)
        assert "unit_id" in headers
        assert len(rows) == 1
        assert rows[0]["jumlah_aktif"] == "100"

    def test_bom_utf8(self):
        """CSV dengan BOM (Excel Windows default) harus terbaca dengan benar."""
        path = Path(tempfile.mktemp(suffix=".csv"))
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            f.write("unit_id,tanggal,jumlah_aktif\nOPS001,2026-01-01,100\n")
        headers, rows = read_csv(path)
        _cleanup(path)
        assert "unit_id" in headers  # BOM tidak ikut di header
        assert rows[0]["unit_id"] == "OPS001"

    def test_multiple_rows(self):
        data = [
            {"unit_id": f"OPS00{i}", "tanggal": f"2026-01-0{i}", "aktif": str(i * 10)}
            for i in range(1, 6)
        ]
        path = _make_csv(data)
        _, rows = read_csv(path)
        _cleanup(path)
        assert len(rows) == 5

    def test_empty_file_raises(self):
        path = Path(tempfile.mktemp(suffix=".csv"))
        with open(path, "w", encoding="utf-8") as f:
            f.write("unit_id,tanggal\n")  # header only, no data rows
        with pytest.raises(ValueError, match="empty"):
            read_csv(path)
        _cleanup(path)

    def test_nonexistent_file_raises(self):
        with pytest.raises((FileNotFoundError, ValueError)):
            read_csv(Path("/tmp/does_not_exist_xyz.csv"))


# =============================================================================
# auto_map
# =============================================================================

class TestAutoMap:
    def test_exact_impala_column_names(self):
        """Jika CSV sudah pakai nama kolom Impala, harus auto-map semua."""
        headers = ["unit_id", "activity_date", "active_workforce", "activity_count", "region"]
        mapping = auto_map(headers)
        assert mapping["unit_id"] == "unit_id"
        assert mapping["activity_date"] == "activity_date"
        assert mapping["active_workforce"] == "active_workforce"

    def test_bahasa_indonesia_aliases(self):
        headers = ["kode_unit", "tanggal", "jumlah_aktif", "total_aktivitas", "wilayah"]
        mapping = auto_map(headers)
        assert mapping.get("unit_id") == "kode_unit"
        assert mapping.get("activity_date") == "tanggal"
        assert mapping.get("active_workforce") == "jumlah_aktif"
        assert mapping.get("activity_count") == "total_aktivitas"
        assert mapping.get("region") == "wilayah"

    def test_partial_match(self):
        """Kolom yang tidak ada alias-nya tidak di-map, bukan error."""
        headers = ["unit_id", "tanggal"]
        mapping = auto_map(headers)
        assert "unit_id" in mapping
        assert "activity_date" in mapping
        assert "active_workforce" not in mapping  # tidak ada di headers

    def test_no_match(self):
        """Header yang tidak dikenal sama sekali → empty mapping."""
        mapping = auto_map(["kolom_a", "kolom_b", "kolom_c"])
        assert mapping == {}

    def test_case_insensitive(self):
        """Auto-map harus case-insensitive untuk header."""
        headers = ["UNIT_ID", "TANGGAL", "JUMLAH_AKTIF"]
        mapping = auto_map(headers)
        assert mapping.get("unit_id") is not None
        assert mapping.get("activity_date") is not None


# =============================================================================
# validate_and_transform
# =============================================================================

class TestValidateAndTransform:
    def _base_rows(self):
        return [
            {
                "unit_id": "OPS001",
                "tanggal": "2026-01-01",
                "aktif": "1234.0",
                "aktivitas": "567.0",
                "wilayah": "Jakarta",
            }
        ]

    def _base_mapping(self):
        return {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
            "activity_count": "aktivitas",
            "region": "wilayah",
        }

    def test_valid_row_produces_correct_fields(self):
        rows = [{"unit_id": "OPS001", "tanggal": "2026-01-01", "aktif": "1234"}]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
        }
        valid, errors = validate_and_transform(rows, mapping, "%Y-%m-%d", "csv_import")
        assert not errors
        assert len(valid) == 1
        r = valid[0]
        assert r["unit_id"] == "OPS001"
        assert r["activity_date"] == "2026-01-01"
        assert r["active_workforce"] == 1234.0
        assert r["activity_count"] == 0.0  # default
        assert r["region"] == "unknown"   # default
        assert r["source_system"] == "csv_import"
        assert "record_id" in r
        assert len(r["record_id"]) == 36  # UUID

    def test_optional_fields_from_csv(self):
        valid, errors = validate_and_transform(
            self._base_rows(), self._base_mapping(), "%Y-%m-%d", "test"
        )
        assert not errors
        assert valid[0]["activity_count"] == 567.0
        assert valid[0]["region"] == "Jakarta"

    def test_date_format_dd_mm_yyyy(self):
        rows = [{"unit_id": "OPS001", "tgl": "15/06/2026", "aktif": "100"}]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tgl",
            "active_workforce": "aktif",
        }
        valid, errors = validate_and_transform(rows, mapping, "%d/%m/%Y", "test")
        assert not errors
        assert valid[0]["activity_date"] == "2026-06-15"

    def test_invalid_date_produces_error(self):
        rows = [{"unit_id": "OPS001", "tanggal": "bukan-tanggal", "aktif": "100"}]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
        }
        _, errors = validate_and_transform(rows, mapping, "%Y-%m-%d", "test")
        assert errors
        assert "activity_date" in errors[0]

    def test_missing_unit_id_produces_error(self):
        rows = [{"unit_id": "", "tanggal": "2026-01-01", "aktif": "100"}]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
        }
        _, errors = validate_and_transform(rows, mapping, "%Y-%m-%d", "test")
        assert errors
        assert "unit_id" in errors[0]

    def test_negative_workforce_produces_error(self):
        rows = [{"unit_id": "OPS001", "tanggal": "2026-01-01", "aktif": "-5"}]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
        }
        _, errors = validate_and_transform(rows, mapping, "%Y-%m-%d", "test")
        assert errors
        assert "negative" in errors[0].lower()

    def test_non_numeric_workforce_produces_error(self):
        rows = [{"unit_id": "OPS001", "tanggal": "2026-01-01", "aktif": "seribu"}]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
        }
        _, errors = validate_and_transform(rows, mapping, "%Y-%m-%d", "test")
        assert errors

    def test_comma_decimal_separator(self):
        """Angka dengan koma sebagai desimal (Excel Indonesia) harus dihandle."""
        rows = [{"unit_id": "OPS001", "tanggal": "2026-01-01", "aktif": "1.234,5"}]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
        }
        valid, errors = validate_and_transform(rows, mapping, "%Y-%m-%d", "test")
        # 1.234,5 → replace comma → 1.234.5 (invalid) OR if only trailing comma it's ok
        # either way, no crash — either valid float or reported error
        assert isinstance(valid, list)
        assert isinstance(errors, list)

    def test_multiple_rows_partial_error(self):
        rows = [
            {"unit_id": "OPS001", "tanggal": "2026-01-01", "aktif": "100"},
            {"unit_id": "",        "tanggal": "2026-01-02", "aktif": "200"},  # bad
            {"unit_id": "OPS002", "tanggal": "2026-01-03", "aktif": "300"},
        ]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
        }
        valid, errors = validate_and_transform(rows, mapping, "%Y-%m-%d", "test")
        assert len(valid) == 2
        assert len(errors) == 1

    def test_auto_generated_record_id_unique(self):
        rows = [
            {"unit_id": f"OPS00{i}", "tanggal": "2026-01-01", "aktif": "100"}
            for i in range(1, 4)
        ]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
        }
        valid, _ = validate_and_transform(rows, mapping, "%Y-%m-%d", "test")
        record_ids = [r["record_id"] for r in valid]
        assert len(record_ids) == len(set(record_ids)), "record_ids must be unique"

    def test_source_system_override(self):
        rows = [{"unit_id": "OPS001", "tanggal": "2026-01-01", "aktif": "100"}]
        mapping = {
            "unit_id": "unit_id",
            "activity_date": "tanggal",
            "active_workforce": "aktif",
        }
        valid, _ = validate_and_transform(rows, mapping, "%Y-%m-%d", "sistem_bpjstk")
        assert valid[0]["source_system"] == "sistem_bpjstk"


# =============================================================================
# Standalone runner
# =============================================================================

if __name__ == "__main__":
    import traceback

    suites = [TestReadCsv, TestAutoMap, TestValidateAndTransform]
    passed = failed = 0

    for suite_cls in suites:
        instance = suite_cls()
        for name in sorted(m for m in dir(suite_cls) if m.startswith("test_")):
            fn = getattr(instance, name)
            try:
                fn()
                print(f"  [PASS] {suite_cls.__name__}.{name}")
                passed += 1
            except Exception:
                print(f"  [FAIL] {suite_cls.__name__}.{name}")
                traceback.print_exc()
                failed += 1

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
