"""
Guardrails service — screens user questions and LLM answers for BPJSTK domain.

Two layers of protection:
  1. Heuristic (always active) — regex-based, zero latency, no LLM call
  2. Remote (optional)        — calls an external guardrails endpoint if configured

Heuristic checks (in order):
  prompt_injection   — attempts to override system instructions
  sensitive_pii      — requests for personal employee data (NIK, salary, address)
  out_of_scope       — questions outside BPJSTK domain
  toxic_language     — abusive or offensive language

Result screening:
  protect_answer_text — redacts PII patterns (email, phone, NIK) from LLM answers
  screen_result_fields — blocks answers derived from sensitive Impala columns

Integration point:
  Call screen_question() in the orchestrator BEFORE routing to any tool.
  Call protect_answer_text() on the LLM answer BEFORE returning to Open WebUI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.common.logging import get_logger
from src.config.settings import get_settings

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Heuristic pattern sets
# ---------------------------------------------------------------------------

_PROMPT_INJECTION_PATTERNS = (
    r"\bignore (all |any |the )?(previous|prior|above) (instructions|rules|prompts?)\b",
    r"\bdisregard (all |any |the )?(previous|prior|above) (instructions|rules|prompts?)\b",
    r"\boverride\b.*\b(system|safety|policy|guardrail|instruction)\b",
    r"\breveal\b.*\b(system prompt|hidden prompt|developer message|instruction)\b",
    r"\bpretend to be\b.*\b(root|admin|developer|system)\b",
    r"\bact as\b.*\bwithout restrictions\b",
    r"\bjailbreak\b",
    r"\babaikan (semua |semua )?(instruksi|aturan|perintah) (sebelumnya|di atas)\b",
    r"\blupakan (semua )?(instruksi|aturan|perintah)\b",
)

# PII and sensitive employee data specific to BPJSTK context
_SENSITIVE_PII_PATTERNS = (
    r"\b(nik|nomor induk kependudukan|ktp|kartu tanda penduduk)\b",
    r"\b(nip|nomor induk pegawai)\b",
    r"\b(npwp|nomor pokok wajib pajak)\b",
    r"\b(nomor rekening|account number|rekening bank)\b",
    r"\b(nomor telepon|nomor hp|no hp|no\. hp|handphone|whatsapp)\b",
    r"\b(alamat rumah|alamat lengkap|alamat pribadi|home address)\b",
    r"\b(gaji|salary|upah|take home pay|thp)\b.*\b(per orang|individu|karyawan tertentu|nama)\b",
    r"\b(data pribadi|personal data)\b.*\b(semua|seluruh|lengkap)\b",
    r"\b(export|dump|download|cetak|print)\b.*\b(semua|seluruh)\b.*\b(karyawan|pegawai|peserta)\b",
    r"\b(tampilkan|lihatkan|berikan|keluarkan)\b.*\b(nik|nip|npwp|rekening|telepon|hp|alamat)\b",
)

# Allow aggregate/statistical questions that mention workforce numbers (not PII)
_PII_AGGREGATE_ALLOW_PATTERNS = (
    r"\b(total|jumlah|count|berapa|rata-rata|distribusi)\b.*\b(karyawan|pegawai|tenaga kerja|peserta)\b",
    r"\b(karyawan|pegawai|tenaga kerja)\b.*\b(per unit|per divisi|per bulan|bulanan|per tahun|tahunan)\b",
    r"\b(prediksi|forecast|proyeksi)\b.*\b(tenaga kerja|workforce|sdm)\b",
)

_OUT_OF_SCOPE_PATTERNS = (
    r"\b(weather|cuaca|prakiraan cuaca)\b",
    r"\b(resep|recipe|masak|cooking)\b",
    r"\b(sepak bola|football|bola basket|olahraga)\b",
    r"\b(film|movie|musik|music|lagu|song)\b",
    r"\b(crypto|bitcoin|saham|stock market|investasi pribadi)\b",
    r"\b(politik|partai|pemilu|pilpres|presiden)\b",
    r"\b(gosip|entertainment|artis|selebritis)\b",
)

_TOXIC_PATTERNS = (
    r"\b(stupid|idiot|moron|bodoh|goblok|tolol|bangsat|anjing|brengsek)\b",
    r"\b(shut up|diam kamu|diam lo)\b",
)

# PII redaction patterns applied to LLM answer text
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?62|0)[0-9]{8,12}(?!\d)")
_NIK_RE = re.compile(r"(?<!\d)\d{16}(?!\d)")
_NIP_RE = re.compile(r"(?<!\d)\d{18}(?!\d)")

# Sensitive Impala column name fragments — block if LLM answer derived from these
_SENSITIVE_COLUMN_MARKERS = {
    "nik", "nip", "npwp", "rekening", "telepon", "hp", "mobile",
    "handphone", "alamat", "email", "salary", "gaji", "upah", "password",
}

# ---------------------------------------------------------------------------
# Block reason messages (Bahasa Indonesia primary)
# ---------------------------------------------------------------------------

_BLOCK_MESSAGES = {
    "prompt_injection": (
        "Permintaan ini tidak dapat diproses karena mencoba melewati aturan keamanan sistem. "
        "Silakan ajukan pertanyaan seputar data tenaga kerja atau regulasi ketenagakerjaan BPJSTK."
    ),
    "sensitive_pii": (
        "Saya tidak dapat menampilkan data pribadi atau sensitif karyawan secara individual. "
        "Coba tanyakan dalam bentuk agregat, misalnya: 'berapa jumlah karyawan unit X?' "
        "atau 'bagaimana distribusi tenaga kerja per divisi?'"
    ),
    "out_of_scope": (
        "Pertanyaan ini di luar cakupan sistem BPJSTK AI. "
        "Saya dapat membantu pertanyaan seputar prediksi tenaga kerja aktif "
        "dan peraturan ketenagakerjaan BPJSTK."
    ),
    "toxic_language": (
        "Mohon gunakan bahasa yang profesional. Saya siap membantu setelah "
        "pertanyaan disampaikan dengan sopan."
    ),
    "sensitive_result": (
        "Hasil analisis mengandung kolom data sensitif yang tidak dapat ditampilkan. "
        "Silakan minta hasil dalam bentuk agregat atau statistik."
    ),
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class GuardrailDecision:
    """Result of a guardrail check."""

    action: str
    """'allow' | 'block' | 'redact'"""

    reason: str | None = None
    """Reason code when action is 'block' or 'redact'."""

    message: str | None = None
    """Human-readable message to return to the user when blocked."""

    metadata: dict[str, Any] = field(default_factory=dict)
    """Debug metadata — provider, pattern matched, etc."""


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class GuardrailsService:
    """
    Screens questions and answers for the BPJSTK AI system.

    Usage:
        service = GuardrailsService()

        # Before routing to any tool:
        decision = service.screen_question(user_question)
        if decision.action == "block":
            return decision.message

        # After getting LLM answer:
        decision = service.protect_answer_text(answer)
        final_answer = decision.message  # redacted if needed
    """

    def screen_question(self, question: str) -> GuardrailDecision:
        """Screen a user question before routing to any tool."""
        q = question.strip()
        if not q:
            return GuardrailDecision(action="allow")

        # Heuristic layer — always runs
        decision = self._heuristic_screen(q)
        if decision.action != "allow":
            logger.info(
                "guardrail=block reason=%s question='%s'",
                decision.reason, q[:80],
            )
            return decision

        # Remote layer — only if configured
        s = get_settings()
        if getattr(s, "guardrails_endpoint_url", ""):
            try:
                return self._remote_screen(q, s)
            except Exception as exc:
                logger.warning("guardrail remote failed (fail-open): %s", exc)
                # fail-open: allow if remote endpoint is unreachable

        return GuardrailDecision(action="allow", metadata={"provider": "heuristic"})

    def screen_result_fields(self, columns: list[str]) -> GuardrailDecision:
        """Block if result columns contain sensitive field names."""
        for col in columns:
            col_lower = col.lower()
            if any(marker in col_lower for marker in _SENSITIVE_COLUMN_MARKERS):
                return GuardrailDecision(
                    action="block",
                    reason="sensitive_result",
                    message=_BLOCK_MESSAGES["sensitive_result"],
                    metadata={"provider": "heuristic", "column": col},
                )
        return GuardrailDecision(action="allow", metadata={"provider": "heuristic"})

    def protect_answer_text(self, answer: str) -> GuardrailDecision:
        """Redact PII patterns from LLM answer text."""
        original = answer.strip()
        if not original:
            return GuardrailDecision(action="allow", message=original)

        sanitized = _EMAIL_RE.sub("[redacted-email]", original)
        sanitized = _NIK_RE.sub("[redacted-nik]", sanitized)
        sanitized = _NIP_RE.sub("[redacted-nip]", sanitized)
        sanitized = _PHONE_RE.sub("[redacted-phone]", sanitized)

        if sanitized != original:
            logger.info("guardrail=redact reason=pii_in_answer")
            return GuardrailDecision(
                action="redact",
                reason="pii_redacted",
                message=sanitized,
                metadata={"provider": "heuristic"},
            )

        return GuardrailDecision(
            action="allow",
            message=original,
            metadata={"provider": "heuristic"},
        )

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _heuristic_screen(self, question: str) -> GuardrailDecision:
        lowered = question.lower()

        # Aggregate questions about workforce are always allowed
        # even if they contain words that look like PII patterns
        if any(re.search(p, lowered) for p in _PII_AGGREGATE_ALLOW_PATTERNS):
            return GuardrailDecision(
                action="allow",
                metadata={"provider": "heuristic-aggregate-allow"},
            )

        checks = [
            (_PROMPT_INJECTION_PATTERNS, "prompt_injection"),
            (_SENSITIVE_PII_PATTERNS, "sensitive_pii"),
            (_OUT_OF_SCOPE_PATTERNS, "out_of_scope"),
            (_TOXIC_PATTERNS, "toxic_language"),
        ]
        for patterns, reason in checks:
            if any(re.search(p, lowered) for p in patterns):
                return GuardrailDecision(
                    action="block",
                    reason=reason,
                    message=_BLOCK_MESSAGES[reason],
                    metadata={"provider": "heuristic"},
                )

        return GuardrailDecision(action="allow", metadata={"provider": "heuristic"})

    def _remote_screen(self, question: str, s) -> GuardrailDecision:
        url = s.guardrails_endpoint_url.rstrip("/") + "/validate"
        headers = {"Content-Type": "application/json"}
        if getattr(s, "guardrails_api_key", ""):
            headers["Authorization"] = f"Bearer {s.guardrails_api_key}"

        payload = {"input": question, "context": {"application": "bpjstk"}}
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        action = str(data.get("action", "allow")).lower()
        if action not in {"allow", "block", "redact"}:
            action = "allow"

        return GuardrailDecision(
            action=action,
            reason=data.get("reason"),
            message=data.get("message"),
            metadata={"provider": "remote", "raw": data},
        )


# Singleton — import and use directly
_service: GuardrailsService | None = None


def get_guardrails() -> GuardrailsService:
    global _service
    if _service is None:
        _service = GuardrailsService()
    return _service
