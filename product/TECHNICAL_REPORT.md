<p align="center">
  <h1 align="center">ECP Prediction API</h1>
  <p align="center">
    <b>Know how well any LLM will perform — before you run it.</b><br/>
    One question + one model name → predicted accuracy, in milliseconds.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Calibration_R²-0.93-orange" alt="R²"/>
  <img src="https://img.shields.io/badge/MAE-4%25-orange" alt="MAE"/>
  <img src="https://img.shields.io/badge/Models-40+-purple" alt="Models"/>
  <img src="https://img.shields.io/badge/Validated_on-600K+_samples-blue" alt="Samples"/>
  <img src="https://img.shields.io/badge/Cost-$0.003/query-green" alt="Cost"/>
</p>

---

## The Problem

You have a new benchmark with 1,000 questions. You want to know how GPT-4o, DeepSeek-R1, Gemini-2.0-Flash, and 7 other models will perform. The traditional approach: run all 10 models on all 1,000 questions. That's 10,000 API calls, hours of waiting, and $50-100 in costs.

**ECP does it for $3.20. In minutes. For all models at once.**

## How It Works

ECP treats LLM reasoning like an electrical circuit. A question's difficulty is its *resistance* (R). A model's capability is its *voltage* (U). The predicted accuracy follows from physics:

```
P = (U_model + U_icl)² × R₀ / (R + R₀)²
```

The API extracts R and U_icl automatically from the question text — one LLM call to analyze difficulty, one embedding call to measure context helpfulness — then predicts accuracy for *any* supported model instantly.

```
┌──────────────┐     ┌─────────────────────────────┐     ┌──────────────────┐
│  "Solve for   │     │ ① LLM: analyze difficulty   │     │ predicted_acc:   │
│   x given..." │────▶│ ② Embed: measure context    │────▶│   0.72           │
│  model: gpt-4o│     │ ③ ECP formula + calibration │     │ R: 2.9, U_icl: 0.3│
└──────────────┘     └─────────────────────────────┘     └──────────────────┘
```

## Cost Comparison

| Approach | 1,000 questions × 10 models | Time |
|----------|----------------------------|------|
| Run every model | $50 - $100 | Hours |
| **ECP** | **$3.20** (features extracted once, all models free) | **Minutes** |
| ECP with pre-computed features | **$0** | **Seconds** |

> One feature extraction ($0.003/question) covers all 40+ models. Adding a new model costs nothing.

## What Gets Predicted — And How Well

Validated on **605,622 samples** across **10 mainstream LLMs** (GPT-4o, DeepSeek-R1, Gemini-2.0-Flash, Claude Sonnet 4, Qwen3-32B, etc.):

| Metric | Value | What it means |
|--------|-------|---------------|
| Calibration R² | **0.93** | "Predicted 60% accuracy" → actual accuracy is ~60% |
| MAE | **4%** | Average prediction error under 4 percentage points |
| Brier Score | **0.22** | Strong probabilistic calibration (random baseline: 0.25) |
| Per-model R² | **0.63 – 0.77** | Consistent across model families |

### Per-Model Breakdown

| Model | Samples | Calibration R² | MAE |
|-------|---------|----------------|-----|
| qwen2.5-32b-instruct | 50,500 | 0.77 | 0.061 |
| qwen3-32b | 50,333 | 0.77 | 0.061 |
| deepseek-v3.1 | 62,545 | 0.75 | 0.063 |
| deepseek-r1-250120 | 44,208 | 0.72 | 0.070 |
| gemini-2.0-flash | 66,540 | 0.71 | 0.084 |
| claude-sonnet-4 | 66,727 | 0.70 | 0.082 |
| gpt-3.5-turbo | 65,862 | 0.66 | 0.092 |
| gemini-1.5-flash | 66,540 | 0.65 | 0.105 |
| gpt-4o-mini | 66,137 | 0.64 | 0.108 |
| gpt-4o | 66,230 | 0.63 | 0.106 |

## Use Cases

**Benchmark Triage** — Before spending $100 running 10 models on a new benchmark, spend $3 to know which models are worth testing.

**Model Selection** — "Which model handles multi-step math best?" Extract features once, compare all models in a table.

**Difficulty Estimation** — The R decomposition (plan_r, calculate_r, local_r, entity_r) gives an interpretable difficulty profile for every question.

**Confidence Calibration** — The predicted probability is well-calibrated: if ECP says 0.7, the model gets it right ~70% of the time.

## Supported Models (40+)

**Data-fitted** (highest accuracy): gpt-4o, gpt-4o-mini, gpt-3.5-turbo, deepseek-r1, deepseek-v3.1, gemini-1.5-flash, gemini-2.0-flash, qwen2.5-32b, qwen3-32b, claude-sonnet-4

**Estimated** (linear extrapolation): gpt-5.4, o1, o3, o4-mini, claude-opus-4-6, gemini-2.5-pro, llama-4-scout, llama-4-maverick, mistral-large-2, and more

**Any new model**: pass `U_model` parameter manually → instant predictions with zero training

## Quick Start

```bash
pip install fastapi uvicorn openai pyyaml pandas numpy scikit-learn
export OPENAI_API_KEY="sk-..."
cd product && uvicorn api:app --reload --port 8000
```

### 30-Second Demo

```python
import requests

resp = requests.post("http://localhost:8000/predict", json={
    "model": "gpt-4o",
    "query": "A store sells notebooks for $3 each. Maria buys 4 notebooks "
             "and pays with a $20 bill. How much change does she receive?"
})
result = resp.json()
print(f"Predicted accuracy: {result['predicted_accuracy']:.1%}")
print(f"Difficulty (R): {result['R']:.2f}")
print(f"Rubric: {result['rubric']}")
```

## Under the Hood

### Difficulty Analysis (R)

One LLM call (gpt-4o, JSON mode) extracts a structured rubric:

```json
{
  "query": "How much change does she receive?",
  "context": "A store sells notebooks for $3 each. Maria buys 4...",
  "plan_num": 2,          // reasoning steps needed
  "calculate_num": 2,     // arithmetic operations
  "operation_num": 1,     // discrete transformations
  "entity_num": 1,        // objects to track simultaneously
  "discipline": "arithmetic",
  "knowledge_difficulty": 1.0   // domain knowledge (0-6 scale)
}
```

These map to resistance components:

| Component | Formula | Role |
|-----------|---------|------|
| plan_r | plan_num / 7 | Reasoning chain length |
| calculate_r | ln(calculate_num) / 18 | Computational load |
| local_r | operation_num / 10 | Processing volume |
| entity_r | (entity_num − 1) / 0.1 | Working memory demand |
| task_constant | from task_config or knowledge_difficulty | Domain difficulty baseline |

**In-domain tasks** (known benchmarks): task_constant looked up from calibrated table (400+ tasks covering BBH, MMLU, MATH, GSM8K, SuperGPQA, etc.)

**Out-of-domain tasks**: task_constant derived from LLM's knowledge_difficulty estimate via calibration curve — no lookup tables, no dataset-specific priors.

### Context Helpfulness (U_icl)

```
U_icl = projection(embed(context) → embed(query)) × scale_factor
```

Measures how much the provided context helps answer the query. Zero when no context is given.

### Post-hoc Calibration

Raw ECP predictions are calibrated via Logistic Regression (11 features including R components, U_model, and interaction terms). Trained on 3.6M samples with data augmentation for robustness across the full difficulty spectrum.

## API Reference

| Endpoint | What it does | External API calls | Cost |
|----------|-------------|-------------------|------|
| `POST /predict` | Full auto: text → prediction | 1× Chat + 1× Embedding | ~$0.003 |
| `POST /predict` (with R) | Skip rubric extraction | 1× Embedding | ~$0.00001 |
| `POST /predict` (with R + U_icl) | Pure formula | None | $0 |
| `POST /predict/features` | From pre-computed features | None | $0 |
| `POST /predict/batch` | Batch prediction | None | $0 |
| `GET /models` | List all supported models | None | $0 |
| `GET /tasks` | List task difficulty constants | None | $0 |

### Response Structure

```json
{
  "model": "gpt-4o",
  "predicted_accuracy": 0.588,
  "ecp_raw": 0.461,
  "U_icl": 0.30,
  "R": 2.90,
  "R_components": {
    "plan_r": 0.43, "calculate_r": 0.13,
    "local_r": 0.50, "entity_r": 0.0, "task_constant": 1.84
  },
  "rubric": {"plan_num": 3, "calculate_num": 5, "...": "..."},
  "mode": "global"
}
```

## Architecture

```
product/
├── api.py                    # FastAPI application
├── train_calibration.py      # Calibration model training
├── calibration_gb.pkl        # Trained calibration model
├── calibration_gb_meta.json  # Model metadata (feature list)
├── mlp_r_predictor.pkl       # Lite MLP: text → R components
├── mlp_u_predictor.pkl       # Lite MLP: text → U_icl
├── mlp_lite_meta.json        # Lite MLP metadata
├── config/
│   ├── model_config.yaml     # Model capability parameters
│   └── task_config.yaml      # Task difficulty constants (400+ tasks)
├── fit_params_by_model.csv   # Per-model fitted parameters
├── U_model_by_model.csv      # Global U_model values
├── ood_summary.json          # Global scaling parameters
├── verify_api_gpt4o.py       # Verification script
└── test_e2e.py               # End-to-end tests
```

## v2: Hybrid Routing — When $0.003 Is Still Too Much

We found that **text length alone correlates r=0.93 with reasoning difficulty (R)**. For short inputs, a lightweight MLP can predict R and U_icl from surface features (character count, word count, number count, etc.) — no LLM call, no embedding call, $0 cost.

### How It Works

```
POST /predict/v2
│
├─ len(query) ≤ 300 chars? ──YES──▶ Lite path ($0)
│                                    MLP_R: surface features → [R, plan_r, calculate_r, local_r]
│                                    MLP_U: surface features → U_icl
│                                    → ECP formula + calibration → prediction
│
└─ len(query) > 300 chars? ──YES──▶ Full path ($0.003)
                                     LLM rubric + embedding → ECP + calibration → prediction
```

### Why It Works

| Surface Feature | Correlation with R |
|----------------|-------------------|
| word_count | r = 0.94 |
| text_len | r = 0.93 |
| number_count | r = 0.80 (via calculate_r) |
| newline_count | r = 0.99 (via local_r) |

73% of questions are ≤300 characters. For these, the MLP predicts R with R²=0.95 overall.

### Performance Comparison

| Pipeline | R²_bin | MAE | Cost/query | Coverage |
|----------|--------|-----|-----------|----------|
| Full (v1) | 0.93 | 0.040 | $0.003 | 100% |
| Lite only | 0.87 | 0.038 | $0 | 100% |
| **Hybrid v2 (threshold=300)** | **0.90** | **0.036** | **$0.0008** | 73% lite + 27% full |

### Threshold Tuning

The routing threshold trades off quality vs cost:

| Threshold | R² | % Lite | Avg Cost | Cost Savings |
|-----------|-----|--------|----------|-------------|
| 100 chars | 0.94 | 33% | $0.0020 | 33% |
| 200 chars | 0.92 | 59% | $0.0012 | 59% |
| **300 chars** | **0.90** | **73%** | **$0.0008** | **73%** |
| 500 chars | 0.89 | 85% | $0.0004 | 85% |
| All lite | 0.87 | 100% | $0 | 100% |

Users can override the threshold per-request via the `threshold` parameter, or force a specific pipeline with `force: "lite"` or `force: "full"`.

### v2 API Endpoints

| Endpoint | Description | Cost |
|----------|------------|------|
| `POST /predict/v2` | Hybrid auto-routing (default threshold=300) | $0 – $0.003 |
| `POST /predict/lite` | Force lite path | $0 |
| `POST /predict` | Force full path (v1 behavior) | $0.003 |

### v2 Cost at Scale

| Scale | Full (v1) | Hybrid v2 | Lite only |
|-------|----------|-----------|-----------|
| 1,000 questions × 10 models | $3.00 | $0.80 | $0 |
| 10,000 questions × 10 models | $30.00 | $8.00 | $0 |
| 100,000 questions × 10 models | $300.00 | $80.00 | $0 |

> Feature extraction cost is per-question (not per-model). Once features are extracted, predicting for additional models is free.

### Concurrency & Latency

The hybrid architecture also serves as a **graceful degradation** strategy under load:

| Pipeline | Latency | Throughput | External Dependencies |
|----------|---------|-----------|----------------------|
| Full | 1-3s (LLM + embedding API) | Limited by API rate limits | OpenAI Chat + Embedding |
| Lite | <10ms (local MLP) | Unlimited | None |

Under high concurrency, increase the threshold or `force: "lite"` to absorb traffic spikes without external API bottlenecks. The system degrades from R²=0.93 → 0.87 gracefully, rather than failing on rate limits.

