"""
LLMOps Monitoring API
Exposes metrics, drift summaries, cost reports, and health status.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from app.metrics.collector import get_metrics_collector, InferenceMetricsEvent
from app.metrics.drift_detector import LLMDriftDetector

app = FastAPI(title="LLMOps Monitoring", version="1.0.0")

drift_detector = LLMDriftDetector()


@app.get("/health")
async def health():
    return {"status": "ok", "service": "llmops-monitoring"}


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    """Prometheus scrape endpoint — scraped by Grafana every 15s."""
    return PlainTextResponse(
        content=generate_latest().decode("utf-8"),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/api/v1/summary")
async def monitoring_summary():
    """Returns current monitoring summary for all tracked models."""
    return {
        "drift_summary": drift_detector.get_summary(),
        "recent_alerts": [
            {
                "metric": a.metric,
                "model": a.model,
                "severity": a.severity,
                "message": a.message,
                "timestamp": a.timestamp.isoformat(),
            }
            for a in drift_detector.alerts[-20:]  # last 20 alerts
        ],
    }


@app.get("/api/v1/cost-report")
async def cost_report():
    """Returns cost breakdown across models from Prometheus counters."""
    from prometheus_client import REGISTRY
    summary = {}
    for metric in REGISTRY.collect():
        if metric.name == "llm_cost_usd_total":
            for sample in metric.samples:
                model = sample.labels.get("model", "unknown")
                summary[model] = round(sample.value, 4)
    return {"cost_by_model_usd": summary}


@app.post("/api/v1/record")
async def record_inference(event: InferenceMetricsEvent):
    """Record inference metrics — called by inference service after each completion."""
    collector = get_metrics_collector()
    collector.record_inference(event)
    drift_detector.record_inference(
        model=event.model,
        latency_ms=event.latency_ms,
        total_tokens=event.prompt_tokens + event.completion_tokens,
        cost_usd=event.estimated_cost_usd,
        hallucination_flagged=event.hallucination_flagged,
    )
    return {"status": "recorded"}
