# 📊 LLMOps Monitoring

> **Production observability stack for LLM-powered applications.**  
> Tracks latency, token usage, cost, hallucination rates, and retrieval quality across models — with Prometheus metrics, Grafana dashboards, CloudWatch integration, and statistical drift detection.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![Prometheus](https://img.shields.io/badge/Prometheus-2.51-orange.svg)](https://prometheus.io)
[![Grafana](https://img.shields.io/badge/Grafana-10.4-red.svg)](https://grafana.com)
[![AWS CloudWatch](https://img.shields.io/badge/AWS-CloudWatch-yellow.svg)](https://aws.amazon.com/cloudwatch/)

---

## 🤔 Why LLMOps Monitoring?

Traditional APM tools weren't built for LLMs. You need to track:

| Traditional APM | LLMOps Adds |
|----------------|-------------|
| Request latency | Token consumption per request |
| Error rates | Hallucination flag rates |
| CPU/Memory usage | Cost per inference (USD) |
| Uptime | RAG retrieval quality score drift |
| Response codes | Prompt injection attempts |

This stack gives you **all of the above** in one place.

---

## 🏗️ Architecture

```
LLM Services (Inference + RAG)
        │
        │  POST /api/v1/record  (per inference)
        ▼
┌──────────────────────────────────────┐
│        LLMOps Monitoring Service      │
│                                       │
│  ┌─────────────────┐                 │
│  │ Metrics Collector│                 │
│  │  • Prometheus    │                 │
│  │  • CloudWatch    │                 │
│  └────────┬────────┘                 │
│           │                          │
│  ┌────────▼────────┐                 │
│  │  Drift Detector  │                 │
│  │  • Latency drift │                 │
│  │  • Cost anomaly  │                 │
│  │  • Hallucination │                 │
│  │  • RAG quality   │                 │
│  └────────┬────────┘                 │
│           │  Alerts                  │
│           ▼                          │
│  CloudWatch Alarms + Slack + PagerDuty│
└──────────────────────────────────────┘
        │
        │  /metrics  (scraped every 15s)
        ▼
┌─────────────┐     ┌─────────────────┐
│  Prometheus  │────▶│     Grafana      │
│  (metrics DB)│     │  (dashboards)    │
└─────────────┘     └─────────────────┘
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/arshadshaikk/llmops-monitoring
cd llmops-monitoring

docker-compose up --build

# Services:
# Monitoring API  → http://localhost:8000
# Grafana         → http://localhost:3000  (admin/admin)
# Prometheus      → http://localhost:9090
```

---

## 📊 What Gets Tracked

### Per-Inference Metrics
| Metric | Prometheus Name | Description |
|--------|----------------|-------------|
| Request count | `llm_requests_total` | Total requests by model, status |
| Latency | `llm_request_latency_seconds` | P50/P95/P99 per model |
| Prompt tokens | `llm_tokens_total{type="prompt"}` | Input token consumption |
| Completion tokens | `llm_tokens_total{type="completion"}` | Output token consumption |
| Cost | `llm_cost_usd_total` | Estimated USD spend |
| Hallucinations | `llm_hallucination_flags_total` | Output guardrail flags |
| Cache hits | `llm_cache_hits_total` | Redis cache efficiency |

### RAG-Specific Metrics
| Metric | Prometheus Name | Description |
|--------|----------------|-------------|
| Retrieval score | `rag_retrieval_score` | Cosine similarity distribution |
| Chunks retrieved | `rag_chunks_retrieved` | Chunks per query |

---

## 🚨 Drift Detection

The `LLMDriftDetector` uses rolling Z-score analysis to catch anomalies:

```python
from app.metrics.drift_detector import LLMDriftDetector

detector = LLMDriftDetector(
    latency_warning_pct=50,      # alert if P95 rises 50%
    hallucination_warning_rate=0.05,  # alert if 5%+ queries flagged
)

# Called automatically after each inference
detector.record_inference(
    model="gpt-4o",
    latency_ms=342,
    total_tokens=891,
    cost_usd=0.0089,
    hallucination_flagged=False,
)

# Get summary
summary = detector.get_summary()
# {
#   "gpt-4o": {
#     "latency_mean_ms": 310.2,
#     "latency_p95_ms": 580.1,
#     "hallucination_rate": 0.02,
#     "recent_alerts": 0
#   }
# }
```

---

## 💰 Cost Tracking

Built-in cost model for all major providers:

```python
from app.metrics.collector import estimate_cost

cost = estimate_cost("gpt-4o", prompt_tokens=500, completion_tokens=200)
# Returns: 0.0055 (USD)
```

Supported models: `gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo`, `claude-sonnet-4-6`, `claude-haiku-4-5`, `text-embedding-3-small`

---

## ☁️ CloudWatch Integration

```bash
# Enable in .env
CLOUDWATCH_ENABLED=true
AWS_REGION=us-east-1
```

Publishes to namespace `LLMOps/Production`:
- `InferenceLatency` — per model, per provider
- `TokensConsumed` — per model
- `EstimatedCostUSD` — per model
- `HallucinationFlags` — rolling rate

---

## 🔔 Alerting Rules

Pre-configured Prometheus alerts in `monitoring/alerts.yml`:

| Alert | Condition | Severity |
|-------|-----------|----------|
| `HighLLMLatency` | P95 > 5s for 2 min | Warning |
| `CriticalLLMLatency` | P95 > 15s for 1 min | Critical |
| `HighHallucinationRate` | Flag rate > 5% for 5 min | Warning |
| `LLMErrorRateHigh` | Error rate > 5% for 3 min | Critical |
| `CostSpikeDetected` | Projected hourly cost > $50 | Warning |
| `RAGRetrievalQualityDegraded` | Median score < 0.70 for 5 min | Warning |

---

## 📁 Project Structure

```
llmops-monitoring/
├── app/
│   ├── main.py                      # FastAPI monitoring API
│   └── metrics/
│       ├── collector.py             # Prometheus + CloudWatch metrics
│       └── drift_detector.py        # Statistical drift detection
├── monitoring/
│   ├── prometheus.yml               # Prometheus scrape config
│   ├── alerts.yml                   # Alert rules
│   └── grafana/
│       └── llmops_dashboard.json    # Pre-built Grafana dashboard
├── tests/
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 👤 Author

**Arshad Shaik** — Senior Python / GenAI Developer  
📧 arshadshaikk01@gmail.com | 🔗 [LinkedIn](https://linkedin.com/in/arshadshaikk)
