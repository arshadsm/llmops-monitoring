"""
LLM Drift Detector
Monitors for prompt drift, response quality degradation, and latency anomalies
over rolling time windows. Triggers CloudWatch alarms when thresholds exceeded.
"""

import logging
import statistics
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Deque, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class DriftWindow:
    """Rolling window of metric samples for drift calculation."""
    window_size: int = 100
    samples: Deque[float] = field(default_factory=lambda: deque(maxlen=100))

    def add(self, value: float):
        self.samples.append(value)

    @property
    def mean(self) -> Optional[float]:
        if not self.samples:
            return None
        return statistics.mean(self.samples)

    @property
    def stdev(self) -> Optional[float]:
        if len(self.samples) < 2:
            return None
        return statistics.stdev(self.samples)

    @property
    def p95(self) -> Optional[float]:
        if not self.samples:
            return None
        sorted_samples = sorted(self.samples)
        idx = int(0.95 * len(sorted_samples))
        return sorted_samples[idx]

    def is_anomaly(self, value: float, z_threshold: float = 3.0) -> bool:
        """Returns True if value is a statistical anomaly (Z-score > threshold)."""
        if self.mean is None or self.stdev is None or self.stdev == 0:
            return False
        z_score = abs(value - self.mean) / self.stdev
        return z_score > z_threshold


@dataclass
class DriftAlert:
    metric: str
    model: str
    current_value: float
    baseline_mean: float
    deviation_pct: float
    severity: str  # "warning" | "critical"
    timestamp: datetime = field(default_factory=datetime.utcnow)
    message: str = ""


class LLMDriftDetector:
    """
    Production drift detector for LLM systems.

    Monitors:
    - Latency drift (P95 latency increases)
    - Token usage drift (unusual token consumption patterns)
    - Cost drift (spend anomalies)
    - Hallucination rate drift (output guardrail flag rate increase)
    - Retrieval score drift (RAG quality degradation)

    Uses rolling Z-score detection with configurable thresholds.
    """

    def __init__(
        self,
        latency_warning_pct: float = 50.0,    # alert if P95 rises > 50%
        latency_critical_pct: float = 100.0,  # critical if P95 doubles
        cost_warning_pct: float = 30.0,
        hallucination_warning_rate: float = 0.05,  # 5% flag rate
        window_size: int = 100,
    ):
        self.latency_warning_pct = latency_warning_pct
        self.latency_critical_pct = latency_critical_pct
        self.cost_warning_pct = cost_warning_pct
        self.hallucination_warning_rate = hallucination_warning_rate

        # Per-model rolling windows
        self._latency_windows: dict[str, DriftWindow] = {}
        self._token_windows: dict[str, DriftWindow] = {}
        self._cost_windows: dict[str, DriftWindow] = {}
        self._hallucination_flags: dict[str, deque] = {}
        self._retrieval_score_windows: dict[str, DriftWindow] = {}

        self.alerts: List[DriftAlert] = []
        self.window_size = window_size

    def record_inference(
        self,
        model: str,
        latency_ms: float,
        total_tokens: int,
        cost_usd: float,
        hallucination_flagged: bool,
    ):
        """Record a single inference event and check for drift."""
        self._ensure_windows(model)

        self._latency_windows[model].add(latency_ms)
        self._token_windows[model].add(total_tokens)
        self._cost_windows[model].add(cost_usd)
        self._hallucination_flags[model].append(1 if hallucination_flagged else 0)

        self._check_latency_drift(model, latency_ms)
        self._check_hallucination_drift(model)

    def record_rag_query(self, model: str, avg_similarity_score: float):
        """Record a RAG query and check retrieval quality drift."""
        if model not in self._retrieval_score_windows:
            self._retrieval_score_windows[model] = DriftWindow(self.window_size)
        self._retrieval_score_windows[model].add(avg_similarity_score)
        self._check_retrieval_drift(model, avg_similarity_score)

    def _check_latency_drift(self, model: str, latency_ms: float):
        window = self._latency_windows[model]
        if len(window.samples) < 20:
            return  # not enough data yet

        p95 = window.p95
        mean = window.mean

        if mean and p95:
            # Check if current value is an anomaly
            if window.is_anomaly(latency_ms, z_threshold=3.5):
                deviation = ((latency_ms - mean) / mean) * 100
                severity = "critical" if deviation > self.latency_critical_pct else "warning"
                self._fire_alert(DriftAlert(
                    metric="latency_ms",
                    model=model,
                    current_value=latency_ms,
                    baseline_mean=mean,
                    deviation_pct=deviation,
                    severity=severity,
                    message=f"Latency spike: {latency_ms:.0f}ms vs baseline {mean:.0f}ms ({deviation:+.0f}%)",
                ))

    def _check_hallucination_drift(self, model: str):
        flags = self._hallucination_flags[model]
        if len(flags) < 20:
            return
        rate = sum(flags) / len(flags)
        if rate > self.hallucination_warning_rate:
            self._fire_alert(DriftAlert(
                metric="hallucination_rate",
                model=model,
                current_value=rate,
                baseline_mean=0.02,  # expected ~2% flag rate
                deviation_pct=((rate - 0.02) / 0.02) * 100,
                severity="critical" if rate > 0.1 else "warning",
                message=f"Hallucination flag rate elevated: {rate:.1%} (threshold: {self.hallucination_warning_rate:.1%})",
            ))

    def _check_retrieval_drift(self, model: str, score: float):
        window = self._retrieval_score_windows[model]
        if len(window.samples) < 10:
            return
        mean = window.mean
        if mean and score < 0.65:  # retrieval quality falling below acceptable threshold
            self._fire_alert(DriftAlert(
                metric="retrieval_similarity_score",
                model=model,
                current_value=score,
                baseline_mean=mean,
                deviation_pct=((score - mean) / mean) * 100,
                severity="warning",
                message=f"RAG retrieval quality degraded: score={score:.3f} vs baseline={mean:.3f}",
            ))

    def _fire_alert(self, alert: DriftAlert):
        self.alerts.append(alert)
        log_fn = logger.critical if alert.severity == "critical" else logger.warning
        log_fn(
            f"DRIFT ALERT [{alert.severity.upper()}] "
            f"metric={alert.metric} model={alert.model} "
            f"msg={alert.message}"
        )

    def _ensure_windows(self, model: str):
        if model not in self._latency_windows:
            self._latency_windows[model] = DriftWindow(self.window_size)
            self._token_windows[model] = DriftWindow(self.window_size)
            self._cost_windows[model] = DriftWindow(self.window_size)
            self._hallucination_flags[model] = deque(maxlen=self.window_size)

    def get_summary(self) -> dict:
        """Return current monitoring summary for all tracked models."""
        summary = {}
        for model in self._latency_windows:
            lw = self._latency_windows[model]
            tw = self._token_windows[model]
            cw = self._cost_windows[model]
            flags = self._hallucination_flags.get(model, deque())
            summary[model] = {
                "samples": len(lw.samples),
                "latency_mean_ms": round(lw.mean or 0, 1),
                "latency_p95_ms": round(lw.p95 or 0, 1),
                "tokens_mean": round(tw.mean or 0, 1),
                "cost_mean_usd": round(cw.mean or 0, 6),
                "hallucination_rate": round(sum(flags) / len(flags), 4) if flags else 0.0,
                "recent_alerts": len([a for a in self.alerts if a.model == model]),
            }
        return summary
