"""Tests for LLM drift detection."""
import pytest
from app.metrics.drift_detector import LLMDriftDetector, DriftWindow


class TestDriftWindow:
    def test_mean_empty(self):
        w = DriftWindow()
        assert w.mean is None

    def test_mean_calculated(self):
        w = DriftWindow()
        for v in [100, 200, 300]:
            w.add(v)
        assert w.mean == 200.0

    def test_anomaly_detection(self):
        w = DriftWindow()
        # Add stable baseline
        for _ in range(50):
            w.add(300.0)
        # Massive spike — should be anomaly
        assert w.is_anomaly(9999.0, z_threshold=3.0)
        # Normal value — should not be anomaly
        assert not w.is_anomaly(310.0, z_threshold=3.0)


class TestLLMDriftDetector:
    def test_no_alerts_with_stable_data(self):
        detector = LLMDriftDetector()
        for _ in range(50):
            detector.record_inference("gpt-4o", 300.0, 500, 0.005, False)
        assert len(detector.alerts) == 0

    def test_hallucination_alert_fires(self):
        detector = LLMDriftDetector(hallucination_warning_rate=0.05)
        # Record 30 inferences all flagged
        for _ in range(30):
            detector.record_inference("gpt-4o", 300.0, 500, 0.005, True)
        assert any(a.metric == "hallucination_rate" for a in detector.alerts)

    def test_summary_keys_present(self):
        detector = LLMDriftDetector()
        detector.record_inference("gpt-4o", 300.0, 500, 0.005, False)
        summary = detector.get_summary()
        assert "gpt-4o" in summary
        assert "latency_mean_ms" in summary["gpt-4o"]
        assert "hallucination_rate" in summary["gpt-4o"]
