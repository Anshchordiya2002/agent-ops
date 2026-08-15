# Agent-Ops — Intelligent Inventory Agent

> A LangGraph agent that turns demand forecasts into inventory reorder decisions — with human-in-the-loop approval, cost-aware routing, and a full audit trail.

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.0.20-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.103-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![AWS](https://img.shields.io/badge/AWS-ECS%20Fargate-FF9900?logo=amazonaws&logoColor=white)](https://aws.amazon.com/ecs/)
[![Tests](https://img.shields.io/badge/eval%20harness-100%2F100-brightgreen)](#evaluation-harness)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> [!NOTE]
> The upstream forecasting service (Project 1) is currently **scaled to zero on AWS** to avoid ongoing charges. The agent runs fine locally against a mock or self-hosted forecast source, and the live service can be restarted in ~60 seconds — see [AWS Deployment Status](#aws-deployment-status).

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Agent Workflow](#agent-workflow)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Cost Engineering](#cost-engineering)
- [Governance & Audit](#governance--audit)
- [Evaluation Harness](#evaluation-harness)
- [Sample Output](#sample-output)
- [AWS Deployment Status](#aws-deployment-status)
- [Project Structure](#project-structure)
- [Roadmap](#roadmap)
- [Related Projects](#related-projects)
- [License](#license)
- [Contact](#contact)

---

## Overview

**Agent-Ops** is the decision layer of a three-part MLOps system. Project 1 predicts *what demand will be*; Agent-Ops decides *what to do about it* — and does so in a way that a real operations team could actually deploy.

The agent:

1. **Fetches a demand forecast** for a given store and date (with caching).
2. **Triages** the request with a cheap rules-based model before spending on full evaluation.
3. **Calculates a reorder quantity** from current stock, reorder level, and forecast.
4. **Escalates to a human** when the order crosses a materiality threshold.
5. **Executes or skips** the decision based on the approval outcome.
6. **Logs every step** to an append-only audit trail, then self-evaluates.

The interesting engineering isn't the reorder maths — it's the three constraints layered on top: **cost** (don't call an expensive service when you don't have to), **governance** (don't let an agent commit spend unsupervised), and **verifiability** (be able to explain any decision after the fact).

**Series:**
| | Project | Role |
|---|---|---|
| 1 | [demand-service](https://github.com/Anshchordiya2002/demand-service) | Forecasting API on AWS ECS |
| 2 | **agent-ops** *(this repo)* | Decision agent with governance |
| 3 | [edge-infer](https://github.com/Anshchordiya2002/edge-infer) | Model optimization for edge inference |

---

## Features

| Feature | Description | Why it matters |
|---|---|---|
| **LangGraph state machine** | 6 explicit nodes with typed state passed between them | Deterministic, inspectable control flow — not an opaque prompt loop |
| **Forecast caching** | In-memory cache, 1-hour TTL, keyed on `(store_id, date)` | 55% fewer upstream API calls in the eval run |
| **Triage routing** | Cheap rules model classifies priority before full evaluation | 50% fewer full evaluations |
| **Confidence gate** | Decisions ≥70% confidence auto-proceed; the rest escalate | Spend compute only where it changes the outcome |
| **Human approval** | Orders above the materiality threshold require sign-off | Bounded blast radius for agent actions |
| **Audit log** | Append-only JSON, one record per node, timestamped | Any decision can be reconstructed and replayed |
| **Evaluation harness** | 100+ scenarios across normal, holiday, edge, and random cases | Regression safety net for behaviour changes |

---

## Architecture

```mermaid
flowchart TD
    A["Input<br/>store_id · date · current_stock"] --> B{Cache hit?}
    B -- yes --> D
    B -- no --> C["demand-service API<br/>(AWS ECS Fargate)"]
    C --> D[Triage · cheap rules model]
    D --> E[Calculate reorder quantity]
    E --> F{Order > threshold?}
    F -- no --> H[Execute decision]
    F -- yes --> G[Request human approval]
    G -- approved --> H
    G -- rejected --> I[Skip · log rejection]
    H --> J[Evaluate + record metrics]
    I --> J
    J --> K[(audit_log.json)]
```

**Design decisions worth calling out**

- **Cache before triage, triage before evaluate.** Each stage is cheaper than the one after it, so work is filtered in ascending order of cost.
- **Approval is a graph node, not a wrapper.** The pause point lives inside the state machine, so the audit log captures it like any other step.
- **The audit log is append-only.** Nothing in the agent path rewrites history; corrections are new records.

---

## Agent Workflow

| # | Node | Behaviour |
|---|---|---|
| 1 | `get_forecast` | Check cache → on miss, call the forecasting API and store the result |
| 2 | `triage` | Classify as `HIGH_PRIORITY` (>$10,000), `MEDIUM_PRIORITY` (>$5,000), `LOW_PRIORITY` (stock > forecast × 1.5), or `ROUTINE` |
| 3 | `calculate_reorder` | If `stock < reorder_level`, order `max_stock − current_stock`; flag for approval if > 500 units |
| 4 | `request_approval` | Present the decision and rationale, capture the operator response |
| 5 | `execute_decision` | Execute on approval; record a no-op with reason on rejection |
| 6 | `evaluate` | Emit metrics: cache hit, triage path, latency, approval outcome |

---

## Tech Stack

| Layer | Technologies |
|---|---|
| Agent framework | LangGraph, LangChain |
| API & HTTP | FastAPI, uvicorn, requests |
| Validation | Pydantic v2 |
| Data | pandas, numpy |
| Cloud | AWS ECS Fargate, ECR, S3, CloudWatch *(via Project 1)* |
| Language | Python 3.9+ |

---

## Quick Start

### Prerequisites

- Python 3.9 or newer
- A reachable forecasting endpoint — either [demand-service](https://github.com/Anshchordiya2002/demand-service) running locally, or the AWS deployment [started on demand](#aws-deployment-status)

### Installation

```bash
git clone https://github.com/Anshchordiya2002/agent-ops.git
cd agent-ops

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Run

```bash
export FORECAST_API_URL="http://localhost:8000"   # or your ECS task's public IP
python3 agent.py
```

The agent runs an interactive decision cycle, then executes the evaluation harness and prints the cost and governance summary.

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `FORECAST_API_URL` | `http://localhost:8000` | Base URL of the forecasting service |
| `CACHE_TTL_SECONDS` | `3600` | How long forecasts stay warm in cache |
| `APPROVAL_THRESHOLD_UNITS` | `500` | Order size above which human sign-off is required |
| `CONFIDENCE_THRESHOLD` | `0.70` | Triage confidence needed to skip full evaluation |
| `AUDIT_LOG_PATH` | `audit_log.json` | Destination for the append-only audit trail |

---

## Cost Engineering

Three mechanisms reduce cost per decision, measured across the 100-case evaluation run.

| Mechanism | How it works | Measured effect |
|---|---|---|
| **Forecast cache** | Repeat `(store, date)` lookups are served from memory for 1 hour | 55 of 100 requests served without an API call |
| **Triage routing** | A rules-based classifier resolves clear-cut cases directly | 50 of 100 cases avoided full evaluation |
| **Confidence gate** | Only sub-threshold decisions escalate to the expensive path | Escalation reserved for genuinely uncertain cases |

**Combined: ~52.5% reduction in cost per decision** versus the naive path of one API call plus one full evaluation per request.

> Cache effectiveness scales with query repetition. The 55% figure comes from the eval distribution; workloads that re-query the same store-date pairs more heavily will see a higher hit rate.

---

## Governance & Audit

### Human-in-the-loop

- Orders above `APPROVAL_THRESHOLD_UNITS` (default 500) cannot execute without explicit approval.
- The operator sees the store, forecast, current stock, proposed quantity, and triage priority before deciding.
- Rejections are recorded with the same fidelity as approvals — a rejected decision is never silently retried.

### Audit trail

- Every node writes a timestamped record to `audit_log.json`.
- The log is append-only and replayable: any historical decision can be reconstructed end to end.
- Records include the inputs, the intermediate state, and the outcome — not just the final action.

```json
{
  "step": "execute_decision",
  "store_id": 1,
  "forecast": 5575.29,
  "triage": "MEDIUM_PRIORITY",
  "decision": "ORDER 800 units",
  "approval_required": true,
  "approved_by": "operator",
  "status": "EXECUTED",
  "logged_at": "2026-08-15T15:10:45.237527"
}
```

---

## Evaluation Harness

The harness runs 100+ scenarios on every execution, giving a regression check before any behaviour change ships.

| Category | Cases | Coverage |
|---|---|---|
| Normal days | 20 | Baseline reorder decisions |
| Holidays | 20 | Christmas, New Year, Valentine's Day demand spikes |
| Edge cases | 20 | Zero stock, overstocked, exactly at reorder level |
| Store variation | 20 | Differing reorder levels and capacities |
| Randomised | 20 | Fuzzed stock/forecast combinations |

### Latest run

```text
==================================================
Test Results Summary
==================================================
  Passed:            100/100  (100%)
  Failed:            0/100

Cost Engineering
  API calls:         45
  Cache hits:        55        → 55.0% saved
  Triaged:           100
  Full evaluations:  50        → 50.0% saved
  Blended saving:    52.5%

Governance
  Decisions:         45
  Approved:          38
  Rejected:          7
  Approval rate:     84.4%
==================================================
```

---

## Sample Output

```text
==================================================
Inventory Agent — Project 2: Agent-Ops
==================================================

Getting forecast for Store 1 on 2015-06-01
  Cache miss → calling demand-service
  Forecast: $5,575.29

Running triage for Store 1
  MEDIUM_PRIORITY (confidence: 70%)

Calculating reorder for Store 1
  Current stock: 200 / reorder level: 400 / max: 1000
  Proposed order: 800 units

APPROVAL REQUIRED — Store 1
  Decision: ORDER 800 units ($5,575.29 forecast demand)
  Approve order? (y/n): y
  Approved.

Executing: ORDER 800 units

==================================================
Run complete
==================================================
  Store:      1
  Date:       2015-06-01
  Forecast:   $5,575.29
  Decision:   ORDER 800 units
  Approved:   True
  Cache hit:  False
  Triage:     MEDIUM_PRIORITY
  Audit:      3 records appended to audit_log.json
```

---

## AWS Deployment Status

The forecasting service this agent depends on is deployed on AWS ECS Fargate but **scaled to zero** to avoid idle charges. Everything else in the stack remains provisioned, so the service is one command away from live.

| Resource | Status |
|---|---|
| ECS Fargate service | ⏸ Stopped (`desiredCount = 0`) |
| ECR repository | ✅ Active — container image retained |
| S3 bucket | ✅ Active — trained model retained |
| CloudWatch Logs | ✅ Active — historical logs available |

<details>
<summary><strong>Start the forecasting service</strong></summary>

```bash
aws ecs update-service \
  --cluster demand-service-cluster \
  --service demand-service \
  --desired-count 1

sleep 60   # allow the task to reach RUNNING

TASK_ARN=$(aws ecs list-tasks --cluster demand-service-cluster \
  --service-name demand-service --query 'taskArns[0]' --output text)

ENI_ID=$(aws ecs describe-tasks --cluster demand-service-cluster --tasks "${TASK_ARN}" \
  --query 'tasks[0].attachments[0].details[?name==`networkInterfaceId`].value' --output text)

PUBLIC_IP=$(aws ec2 describe-network-interfaces --network-interface-ids "${ENI_ID}" \
  --query 'NetworkInterfaces[0].Association.PublicIp' --output text)

echo "Forecast API: http://${PUBLIC_IP}:8000"
export FORECAST_API_URL="http://${PUBLIC_IP}:8000"
```

</details>

<details>
<summary><strong>Stop the service (return to zero cost)</strong></summary>

```bash
aws ecs update-service \
  --cluster demand-service-cluster \
  --service demand-service \
  --desired-count 0
```

</details>

<details>
<summary><strong>Check current status</strong></summary>

```bash
aws ecs describe-services \
  --cluster demand-service-cluster \
  --services demand-service \
  --query 'services[0].{Running:runningCount, Desired:desiredCount}'
```

</details>

---

## Project Structure

```text
agent-ops/
├── agent.py            # LangGraph agent + evaluation harness
├── requirements.txt    # Pinned dependencies
├── README.md           # This file
├── LICENSE             # MIT
├── .gitignore
└── audit_log.json      # Generated at runtime (git-ignored)
```

---

## Roadmap

- [ ] Persist the cache to Redis so it survives restarts and scales across replicas
- [ ] Replace the terminal approval prompt with a Slack approval callback
- [ ] Ship the audit log to CloudWatch / S3 for durable retention
- [ ] Add a FastAPI wrapper so the agent can be invoked as a service
- [ ] Track decision quality against realised demand, not just harness pass rate

---

## Related Projects

- **[Project 1 — demand-service](https://github.com/Anshchordiya2002/demand-service):** demand forecasting API, containerised and deployed to AWS ECS
- **[Project 3 — edge-infer](https://github.com/Anshchordiya2002/edge-infer):** model quantisation and optimisation for edge inference

---

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.

---

## Contact

**Ansh Chordiya** — [@Anshchordiya2002](https://github.com/Anshchordiya2002)

Project link: <https://github.com/Anshchordiya2002/agent-ops>
