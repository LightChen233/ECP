<p align="center">
  <h1 align="center">ECP Prediction API</h1>
  <p align="center">
    <b>不运行 LLM，预测 LLM 推理准确率</b><br/>
    输入一道题 + 一个模型名 → 输出该模型在这道题上的预测准确率
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-0.135+-green" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/R²-0.9754-orange" alt="R²"/>
  <img src="https://img.shields.io/badge/MAE-0.017-orange" alt="MAE"/>
  <img src="https://img.shields.io/badge/Models-10+-purple" alt="Models"/>
  <img src="https://img.shields.io/badge/Benchmarks-600K+-purple" alt="Samples"/>
</p>

---

## 它能做什么？

ECP (Estimated Calibration of Performance) 是一个**推理性能预测器**。给定一道推理题和一个目标模型，它能在**不实际调用该模型**的情况下，预测该模型回答正确的概率。

```
┌─────────────────────────────────────────────────────────────────┐
│                        ECP Prediction API                       │
│                                                                 │
│   输入                        管线                      输出    │
│  ┌──────────┐    ┌──────────────────────────┐    ┌───────────┐ │
│  │ 题目文本  │───▶│ ① LLM 拆分 query/context │    │ 预测准确率 │ │
│  │ 模型名   │    │ ② LLM 提取 rubric → R    │───▶│ U_icl     │ │
│  └──────────┘    │ ③ Embedding 投影 → U_icl  │    │ R         │ │
│                  │ ④ ECP 公式计算            │    │ rubric    │ │
│                  └──────────────────────────┘    └───────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

## 为什么需要它？

| 场景 | 传统方式 | 使用 ECP |
|------|---------|---------|
| 评估模型在新 benchmark 上的表现 | 逐题调用 LLM，耗时数小时，费用高 | 秒级预测，仅需 embedding + 轻量 LLM 调用 |
| 选择最适合某类任务的模型 | 每个候选模型都跑一遍 | 一次特征提取，所有模型瞬间出结果 |
| 预判题目难度 | 人工标注或跑完才知道 | 自动量化推理复杂度 (R) |
| 校准模型置信度 | 需要大量标注数据 | 理论驱动，少量数据即可拟合 |

## 效果

在 **60 万+** 条测试样本、**10 个主流模型**上验证：

```
                    ECP 校准曲线 (预测 vs 真实准确率)

  真实准确率
  1.0 ┤                                              ╱ ·
      │                                           ╱ ·
  0.8 ┤                                        ╱ ·
      │                                     ╱ ·        · 完美校准线
  0.6 ┤                                  ╱ ·           ─ ECP 预测
      │                               ╱ ·
  0.4 ┤                            ╱ ·
      │                         ╱ ·
  0.2 ┤                      ╱ ·
      │                   ╱ ·
  0.0 ┤────────────────╱─·──────────────────────────────
      0.0    0.2    0.4    0.6    0.8    1.0
                        ECP 预测值
```

| 指标 | ECP | BERT+MLP | Length+MLP | Random |
|------|-----|----------|------------|--------|
| 全区间校准误差 | **< 0.06** | 0.05~0.17 | 0.08~0.30 | 0.06~0.38 |
| 趋势一致性 | **单调递增** | 中段塌陷 | 粗粒度 | 无规律 |

> **R² = 0.9754** — 预测值解释了 97.5% 的真实准确率方差
> **MAE = 0.017** — 平均绝对误差不到 2 个百分点

## 快速开始

### 安装

```bash
pip install fastapi uvicorn openai pyyaml pandas numpy
```

### 启动

```bash
export OPENAI_API_KEY="sk-..."   # 全自动模式需要
cd product && uvicorn api:app --reload --port 8000
```

打开 **http://localhost:8000/docs** 查看交互式文档。

### 30 秒体验

```python
import requests

# 全自动：传题目文本，API 搞定一切
resp = requests.post("http://localhost:8000/predict", json={
    "model": "gpt-4o",
    "query": "A book club has 3 couples and 5 single people plus Ron and his wife. "
             "Members take turns picking a book weekly. "
             "How many times a year does Ron get to pick?"
})
print(resp.json())
# {
#   "predicted_accuracy": 0.52,
#   "U_icl": 0.023,
#   "R": 1.85,
#   "query_part": "How many times a year does Ron get to pick?",
#   "context_part": "A book club has 3 couples and 5 single people plus Ron and his wife...",
#   "rubric": {"plan_num": 3, "calculate_num": 2, "operation_num": 1, "entity_num": 4}
# }
```

## API 参考

### `POST /predict` — 全自动预测

一次请求完成全部流程：LLM 拆分 query/context + 提取 rubric → Embedding 投影 → ECP 预测。

```json
{
  "model": "gpt-4o",          // 必填：目标模型
  "query": "题目文本...",       // 必填：完整题目
  "task_name": "GSM8K",       // 可选：任务名，用于查找任务难度常数
  "R": 1.5,                   // 可选：直接提供 R，跳过 LLM rubric 调用
  "U_icl": 0.03,              // 可选：直接提供 U_icl，跳过 embedding 调用
  "U_model": 30.0,            // 可选：覆盖模型能力值（支持未收录模型）
  "mode": "global"            // 可选："global"(默认) 或 "per_model"
}
```

**灵活跳过**：传了 `R` 就不调 LLM rubric，传了 `U_icl` 就不调 embedding，两个都传则零外部调用。

### `POST /predict/features` — 特征预测

已有 U_icl 和 R，纯公式计算，**不调用任何外部 API**。

```python
requests.post("http://localhost:8000/predict/features", json={
    "model": "gpt-4o", "U_icl": 0.5, "R": 2.0
})
# {"predicted_accuracy": 0.495, "mode": "global"}
```

### `POST /predict/batch` — 批量预测

```python
requests.post("http://localhost:8000/predict/batch", json={
    "model": "deepseek-r1-250120",
    "U_icl": [0.1, 0.3, 0.5, 0.8],
    "R":     [1.0, 2.0, 3.0, 4.0]
})
# {"predicted_accuracy": [0.43, 0.43, 0.43, 0.44], "count": 4}
```

### `GET /models` — 模型列表

返回所有支持的模型及其参数（U_model、拟合参数等）。

### `GET /tasks` — 任务难度常数

返回所有已标定任务的 R 常数，覆盖 BBH (27 tasks)、MMLU (57 subjects)、MMLU-Pro (14 subjects)、MATH (7 topics)、GSM8K、MGSM (11 languages)、SuperGPQA (300+ disciplines) 等。

## 核心公式

```
P = (a · U_model + b · U_icl)² × d · R₀ / (c · R + d · R₀)²
```

| 变量 | 含义 | 获取方式 |
|------|------|---------|
| `U_model` | 模型推理能力 | 内置常数，或用户指定 |
| `U_icl` | 上下文对解题的信息增益 | Context embedding → Query embedding 的向量投影 |
| `R` | 题目推理复杂度 | LLM 分析题目的推理步骤、计算量、知识需求 |
| `R₀` | 基线难度常数 | 固定 2.5 |
| `a,b,c,d` | 缩放参数 | 从 60 万+ 样本拟合得到 |

**两种参数模式**：
- **Global**（默认）：所有模型共享 b, c, d，每模型仅一个 U_model 标量，泛化性好
- **Per-model**：每模型独立 a, b, c, d，拟合更精确，需要该模型有历史数据

## 支持的模型

| 模型 | Global | Per-model |
|------|--------|-----------|
| gpt-4o | ✅ | ✅ |
| gpt-4o-mini | ✅ | ✅ |
| gpt-3.5-turbo | ✅ | ✅ |
| deepseek-r1-250120 | ✅ | ✅ |
| deepseek-v3.1 | ✅ | — |
| gemini-1.5-flash | ✅ | ✅ |
| gemini-2.0-flash | ✅ | ✅ |
| gemini-1.5-pro | ✅ | — |
| qwen2.5-7B-instruct | ✅ | — |
| qwen2.5-72B-instruct | ✅ | — |
| claude-sonnet-4-20250514 | ✅ | — |

> **新模型接入**：传入 `U_model` 参数即可使用 Global 模式预测，无需重新训练。

## 配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `EMB_MODEL` | `text-embedding-3-small` | OpenAI embedding 模型 |
| `RUBRIC_MODEL` | `gpt-4o-mini` | 用于 rubric 提取的 LLM |
| `U_W` | `0.05` | embedding 投影权重 |
| `R0_DEFAULT` | `2.5` | 基线难度常数 |

可在 `api.py` 顶部直接修改，或后续扩展为环境变量。

## 调用成本

| 端点 | OpenAI 调用 | 估算成本 (per request) |
|------|------------|----------------------|
| `POST /predict` (全自动) | 1× Chat + 1× Embedding | ~$0.0003 |
| `POST /predict` (传了 R) | 1× Embedding | ~$0.00002 |
| `POST /predict` (传了 R + U_icl) | 无 | $0 |
| `POST /predict/features` | 无 | $0 |
| `POST /predict/batch` | 无 | $0 |

## 文件结构

```
product/
├── api.py                          # API 主文件
├── README.md                       # 本文档
├── fit_params_by_model.csv         # 每模型拟合参数 (a, b, c, d)
├── ood_summary.json                # 全局参数 + 评估指标 (R²=0.9754)
├── U_model_by_model.csv            # 全局拟合的每模型 U_model
├── plot_data_combined.csv          # 校准曲线数据 (ECP vs baselines)
├── binned_curve_*_C.csv            # 各模型分箱校准曲线
├── binned_curve_ecp_overall_C.csv  # ECP 整体校准曲线
├── aggregate_ecp.py                # 聚合脚本
├── export_plot_data.py             # 导出绘图数据
└── gen_baseline_curves.py          # 生成 baseline 校准曲线
```
