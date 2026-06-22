"""
Unit tests untuk orchestrator intent classification logic.

Test keyword fallback classifier dan schema validation.
Tidak butuh LLM endpoint atau Impala.

Run:
    python -m pytest tests/unit/test_orchestrator_logic.py -v
    python tests/unit/test_orchestrator_logic.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import os
os.environ.setdefault("IMPALA_HOST", "test-host")
os.environ.setdefault("IMPALA_USER", "test-user")
os.environ.setdefault("LOG_LEVEL", "INFO")

import pytest

_mock_settings = mock.MagicMock()
_mock_settings.llm_endpoint_url = ""
_mock_settings.llm_endpoint_api_key = ""
_mock_settings.guardrails_endpoint_url = ""
_mock_settings.log_level = "INFO"


# =============================================================================
# Keyword classifier
# =============================================================================

class TestKeywordClassifier:
    """
    _keyword_classify() adalah fallback ketika LLM tidak tersedia.
    Harus classifikasi intent dasar Bahasa Indonesia dengan benar.
    """

    def _classify(self, question: str):
        with mock.patch("src.config.settings.get_settings", return_value=_mock_settings):
            from src.tools.orchestrator.service import _keyword_classify
            return _keyword_classify(question)

    # --- forecast ---

    def test_prediksi_is_forecast(self):
        r = self._classify("Berapa prediksi tenaga kerja aktif minggu depan?")
        assert r.intent == "forecast"
        assert r.confidence >= 0.5

    def test_forecast_en_is_forecast(self):
        r = self._classify("What is the workforce forecast for next week?")
        assert r.intent == "forecast"

    def test_perencanaan_sdm_is_forecast(self):
        r = self._classify("Bagaimana perencanaan SDM unit OPS001 bulan depan?")
        assert r.intent == "forecast"

    def test_berapa_orang_is_forecast(self):
        r = self._classify("Berapa orang yang dibutuhkan unit HR Q3?")
        assert r.intent == "forecast"

    # --- regulation ---

    def test_peraturan_is_regulation(self):
        r = self._classify("Apa peraturan terkait pesangon karyawan kontrak?")
        assert r.intent == "regulation"

    def test_jht_is_regulation(self):
        r = self._classify("Bagaimana cara menghitung JHT untuk karyawan tetap?")
        assert r.intent == "regulation"

    def test_sop_is_regulation(self):
        r = self._classify("Apa SOP operasional untuk penyesuaian tenaga kerja?")
        assert r.intent == "regulation"

    def test_undang_is_regulation(self):
        r = self._classify("Apa bunyi undang undang terkait JP BPJS Ketenagakerjaan?")
        assert r.intent == "regulation"

    def test_kebijakan_is_regulation(self):
        r = self._classify("Kebijakan apa yang berlaku untuk lembur pegawai?")
        assert r.intent == "regulation"

    # --- combined ---

    def test_forecast_plus_aturan_is_combined(self):
        r = self._classify("Berapa prediksi karyawan dan aturan apa yang harus diikuti?")
        assert r.intent == "combined"

    def test_kondisi_sdm_sesuai_regulasi_is_regulation(self):
        # Keyword fallback: "kondisi SDM" tidak ada di forecast_keywords
        # → hanya match regulation. LLM classifier yang akan detect combined.
        r = self._classify("Bagaimana kondisi SDM unit A sesuai regulasi yang berlaku?")
        assert r.intent in ("regulation", "combined")

    # --- unknown ---

    def test_random_question_is_unknown(self):
        r = self._classify("Halo, apa kabar hari ini?")
        assert r.intent == "unknown"

    def test_empty_is_unknown(self):
        r = self._classify("")
        assert r.intent == "unknown"

    def test_unrelated_tech_is_unknown(self):
        r = self._classify("Bagaimana cara deploy Docker container?")
        assert r.intent == "unknown"

    # --- return shape ---

    def test_returns_intent_classification(self):
        from src.tools.orchestrator.schemas import IntentClassification
        r = self._classify("prediksi tenaga kerja")
        assert isinstance(r, IntentClassification)
        assert 0.0 <= r.confidence <= 1.0
        assert r.reason


# =============================================================================
# OrchestratorRequest schema validation
# =============================================================================

class TestOrchestratorRequestSchema:
    def test_minimal_valid(self):
        from src.tools.orchestrator.schemas import OrchestratorRequest
        req = OrchestratorRequest(question="Berapa tenaga kerja unit OPS001?")
        assert req.question
        assert req.unit_id is None
        assert req.forecast_horizon is None
        assert req.top_k == 5

    def test_full_valid(self):
        from src.tools.orchestrator.schemas import OrchestratorRequest
        req = OrchestratorRequest(
            question="Bagaimana kondisi SDM?",
            unit_id="OPS001",
            forecast_horizon=14,
            top_k=10,
        )
        assert req.unit_id == "OPS001"
        assert req.forecast_horizon == 14
        assert req.top_k == 10

    def test_question_too_short_raises(self):
        from src.tools.orchestrator.schemas import OrchestratorRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            OrchestratorRequest(question="ab")  # min_length=3

    def test_forecast_horizon_out_of_range_raises(self):
        from src.tools.orchestrator.schemas import OrchestratorRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            OrchestratorRequest(question="Berapa prediksi?", forecast_horizon=91)  # max=90

    def test_top_k_out_of_range_raises(self):
        from src.tools.orchestrator.schemas import OrchestratorRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            OrchestratorRequest(question="Berapa prediksi?", top_k=21)  # max=20


# =============================================================================
# OrchestratorResponse schema
# =============================================================================

class TestOrchestratorResponseSchema:
    def test_success_response(self):
        from src.tools.orchestrator.schemas import OrchestratorResponse
        resp = OrchestratorResponse(
            request_id="orch-abc123",
            tool_name="answer_question",
            status="success",
            intent="forecast",
            confidence=0.95,
            result={"unit_id": "OPS001"},
        )
        assert resp.status == "success"
        assert resp.error_message is None

    def test_blocked_response(self):
        from src.tools.orchestrator.schemas import OrchestratorResponse
        resp = OrchestratorResponse(
            request_id="orch-xyz",
            tool_name="answer_question",
            status="blocked",
            intent="blocked",
            confidence=1.0,
            result=None,
            error_message="Pertanyaan diblock oleh guardrails.",
        )
        assert resp.status == "blocked"
        assert resp.result is None
        assert resp.error_message

    def test_confidence_bounds(self):
        from src.tools.orchestrator.schemas import OrchestratorResponse
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            OrchestratorResponse(
                request_id="x", tool_name="answer_question",
                status="error", intent="error", confidence=1.5,
            )


# =============================================================================
# IntentClassification schema
# =============================================================================

class TestIntentClassificationSchema:
    def test_valid(self):
        from src.tools.orchestrator.schemas import IntentClassification
        ic = IntentClassification(intent="forecast", confidence=0.9, reason="test")
        assert ic.intent == "forecast"
        assert ic.unit_id is None
        assert ic.forecast_horizon is None

    def test_with_extracted_fields(self):
        from src.tools.orchestrator.schemas import IntentClassification
        ic = IntentClassification(
            intent="combined", confidence=0.85, reason="both keywords",
            unit_id="OPS001", forecast_horizon=7,
        )
        assert ic.unit_id == "OPS001"
        assert ic.forecast_horizon == 7

    def test_confidence_ge_zero(self):
        from src.tools.orchestrator.schemas import IntentClassification
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            IntentClassification(intent="forecast", confidence=-0.1, reason="x")


# =============================================================================
# Standalone runner
# =============================================================================

if __name__ == "__main__":
    import traceback

    suites = [
        TestKeywordClassifier,
        TestOrchestratorRequestSchema,
        TestOrchestratorResponseSchema,
        TestIntentClassificationSchema,
    ]

    passed = failed = 0
    for suite_cls in suites:
        instance = suite_cls()
        for name in [m for m in dir(suite_cls) if m.startswith("test_")]:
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
