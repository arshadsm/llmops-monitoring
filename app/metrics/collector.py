"""
LLMOps Monitoring — Metrics Collection & Observability
Tracks latency, token usage, cost, drift, and hallucination signals
across LLM inference and RAG pipeline in production.
"""

import time
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from enum import Enum

import boto3
from prometheus_client import Counter, Histogram, Gauge, start_http_server

logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    AZURE = "azure"


# ── Prometheus Metrics ─────────────────────────────────────────────────────

LLM_REQUEST_COUNT = Counter(
    "llm_requests_total",
    "Total number of LLM API requests",
    ["provider", "model", "endpoint", "status"],
)

LLM_LATENCY = Histogram(
    "llm_request_latency_seconds",
    "LLM API request latency in seconds",
    ["provider", "model"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
)

LLM_TOKEN_USAGE = Counter(
    "llm_tokens_total",
    "Total tokens consumed",
    ["provider", "model", "token_type"],  # token_type: prompt | completion
)

LLM_COST_USD = Counter(
    "llm_cost_usd_total",
    "Estimated total cost in USD",
    ["provider", "model"],
)

RAG_RETRIEVAL_SCORE = Histogram(
    "rag_retrieval_score",
    "Cosine similarity score of retrieved chunks",
    buckets=[0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
)

RAG_CHUNKS_RETRIEVED = Histogram(
    "rag_chunks_retrieved",
    "Number of chunks retrieved per query",
    buckets=[1, 2, 3, 5, 8, 10, 15, 20],
)

HALLUCINATION_FLAG_COUNT = Counter(
    "llm_hallucination_flags_total",
    "Number of potential hallucinations detected by output guardrails",
    ["provider", "model"],
)

CACHE_HIT_COUNT = Counter(
    "llm_cache_hits_total",
    "Number of LLM response cache hits",
    ["cache_type"],
)

ACTIVE_SESSIONS = Gauge(
    "llm_active_sessions",
    "Number of currently active LLM sessions",
)


# ── Cost Model ─────────────────────────────────────────────────────────────

COST_PER_1K_TOKENS = {
    "gpt-4o":                 {"prompt": 0.005,  "completion": 0.015},
    "gpt-4o-mini":            {"prompt": 0.00015,"completion": 0.0006},
    "gpt-3.5-turbo":          {"prompt": 0.0005, "completion": 0.0015},
    "claude-sonnet-4-6":      {"prompt": 0.003,  "completion": 0.015},
    "claude-haiku-4-5":       {"prompt": 0.00025,"completion": 0.00125},
    "text-embedding-3-small": {"prompt": 0.00002,"completion": 0.0},
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = COST_PER_1K_TOKENS.get(model, {"prompt": 0.002, "completion": 0.002})
    return (
        (prompt_tokens / 1000) * rates["prompt"]
        + (completion_tokens / 1000) * rates["completion"]
    )


# ── Metrics Event ──────────────────────────────────────────────────────────

@dataclass
class InferenceMetricsEvent:
    provider: str
    model: str
    endpoint: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    status: str = "success"
    hallucination_flagged: bool = False
    cache_hit: bool = False
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def estimated_cost_usd(self) -> float:
        return estimate_cost(self.model, self.prompt_tokens, self.completion_tokens)


@dataclass
class RAGMetricsEvent:
    query_id: str
    chunks_retrieved: int
    avg_similarity_score: float
    reranking_applied: bool
    latency_ms: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


# ── Metrics Collector ──────────────────────────────────────────────────────

class LLMOpsMetricsCollector:
    """
    Central metrics collector for LLMOps observability.

    Publishes to:
    - Prometheus (scraped by Grafana for dashboards)
    - AWS CloudWatch (for production alerting and SLO tracking)
    """

    def __init__(self, cloudwatch_enabled: bool = False, aws_region: str = "us-east-1"):
        self.cloudwatch_enabled = cloudwatch_enabled
        if cloudwatch_enabled:
            self.cloudwatch = boto3.client("cloudwatch", region_name=aws_region)
        logger.info("LLMOps Metrics Collector initialized")

    def record_inference(self, event: InferenceMetricsEvent):
        """Record all metrics for a single LLM inference call."""

        # Prometheus metrics
        LLM_REQUEST_COUNT.labels(
            provider=event.provider,
            model=event.model,
            endpoint=event.endpoint,
            status=event.status,
        ).inc()

        LLM_LATENCY.labels(
            provider=event.provider,
            model=event.model,
        ).observe(event.latency_ms / 1000)

        LLM_TOKEN_USAGE.labels(
            provider=event.provider, model=event.model, token_type="prompt"
        ).inc(event.prompt_tokens)

        LLM_TOKEN_USAGE.labels(
            provider=event.provider, model=event.model, token_type="completion"
        ).inc(event.completion_tokens)

        LLM_COST_USD.labels(
            provider=event.provider, model=event.model
        ).inc(event.estimated_cost_usd)

        if event.hallucination_flagged:
            HALLUCINATION_FLAG_COUNT.labels(
                provider=event.provider, model=event.model
            ).inc()

        if event.cache_hit:
            CACHE_HIT_COUNT.labels(cache_type="redis").inc()

        # CloudWatch metrics (production alerting)
        if self.cloudwatch_enabled:
            self._publish_to_cloudwatch(event)

        logger.debug(
            f"Inference recorded: model={event.model} "
            f"tokens={event.total_tokens} "
            f"latency={event.latency_ms:.0f}ms "
            f"cost=${event.estimated_cost_usd:.4f}"
        )

    def record_rag_query(self, event: RAGMetricsEvent):
        RAG_RETRIEVAL_SCORE.observe(event.avg_similarity_score)
        RAG_CHUNKS_RETRIEVED.observe(event.chunks_retrieved)

    def _publish_to_cloudwatch(self, event: InferenceMetricsEvent):
        """Publish key metrics to CloudWatch for production alerting."""
        try:
            self.cloudwatch.put_metric_data(
                Namespace="LLMOps/Production",
                MetricData=[
                    {
                        "MetricName": "InferenceLatency",
                        "Value": event.latency_ms,
                        "Unit": "Milliseconds",
                        "Dimensions": [
                            {"Name": "Model", "Value": event.model},
                            {"Name": "Provider", "Value": event.provider},
                        ],
                    },
                    {
                        "MetricName": "TokensConsumed",
                        "Value": event.total_tokens,
                        "Unit": "Count",
                        "Dimensions": [{"Name": "Model", "Value": event.model}],
                    },
                    {
                        "MetricName": "EstimatedCostUSD",
                        "Value": event.estimated_cost_usd,
                        "Unit": "None",
                        "Dimensions": [{"Name": "Model", "Value": event.model}],
                    },
                ],
            )
        except Exception as e:
            logger.error(f"CloudWatch publish failed: {e}")


# Singleton collector instance
_collector: Optional[LLMOpsMetricsCollector] = None


def get_metrics_collector() -> LLMOpsMetricsCollector:
    global _collector
    if _collector is None:
        _collector = LLMOpsMetricsCollector()
    return _collector
