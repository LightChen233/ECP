"""
ECP Prediction API (Full Pipeline)
===================================
输入模型名 + 题目文本，自动提取特征，预测推理准确率。

管线:
    1. query_text → OpenAI Chat → 拆分 query/context + rubric 指标
    2. query, context → OpenAI Embedding → 投影 → U_icl
    3. rubric → R
    4. ECP 公式: P = ((a·U_model + b·U_icl)² · d·R0) / ((c·R + d·R0)² + ε)

启动:
    cd product && uvicorn api:app --reload --port 8000
文档:
    http://localhost:8000/docs
"""

import os, json, math, pickle
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
from openai import OpenAI

app = FastAPI(title="ECP Prediction API", description="预测 LLM 推理准确率", version="2.0")

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = BASE  # config/ 在同级目录

# ── 加载配置 ──────────────────────────────────────────────

_fit_df = pd.read_csv(os.path.join(BASE, "fit_params_by_model.csv"))
with open(os.path.join(BASE, "ood_summary.json"), "r") as f:
    GLOBAL_PARAMS = json.load(f)["global_params"]
_u_df = pd.read_csv(os.path.join(BASE, "U_model_by_model.csv"))
with open(os.path.join(ROOT, "config", "model_config.yaml"), "r") as f:
    _model_config = yaml.safe_load(f)
with open(os.path.join(ROOT, "config", "task_config.yaml"), "r") as f:
    TASK_CONFIG = yaml.safe_load(f)

# 校准参数
_calib_path = os.path.join(BASE, "calibration_params.json")
if os.path.exists(_calib_path):
    with open(_calib_path, "r") as f:
        CALIBRATION = json.load(f)
else:
    CALIBRATION = None

# GradientBoosting 校准模型 (优先使用)
_gb_path = os.path.join(BASE, "calibration_gb.pkl")
_gb_meta_path = os.path.join(BASE, "calibration_gb_meta.json")
if os.path.exists(_gb_path) and os.path.exists(_gb_meta_path):
    with open(_gb_path, "rb") as f:
        CALIBRATION_GB = pickle.load(f)
    with open(_gb_meta_path, "r") as f:
        CALIBRATION_GB_META = json.load(f)
else:
    CALIBRATION_GB = None
    CALIBRATION_GB_META = None

# ── Lite MLP 模型 (surface features → R, U_icl) ────────
import re
_mlp_r_path = os.path.join(BASE, "mlp_r_predictor.pkl")
_mlp_u_path = os.path.join(BASE, "mlp_u_predictor.pkl")
_mlp_meta_path = os.path.join(BASE, "mlp_lite_meta.json")
if os.path.exists(_mlp_r_path) and os.path.exists(_mlp_u_path):
    with open(_mlp_r_path, "rb") as f:
        MLP_R = pickle.load(f)
    with open(_mlp_u_path, "rb") as f:
        MLP_U = pickle.load(f)
    with open(_mlp_meta_path, "r") as f:
        MLP_META = json.load(f)
else:
    MLP_R = None
    MLP_U = None
    MLP_META = None

def _surface_features(text: str) -> list:
    """Extract surface features from raw text for lite prediction"""
    return [
        len(text),
        len(text.split()),
        len(text) / max(len(text.split()), 1),
        len(re.findall(r'\d+', text)),
        max(len(re.split(r'[.?!]\s', text)), 1),
        1 if re.search(r'\([A-E]\)', text) or re.search(r'\b[A-E]\.\s', text) else 0,
        text.count('\n'),
        np.log1p(len(text)),
    ]

# ── 查找表 ────────────────────────────────────────────────

def _clean(col: str) -> str:
    return col.replace("-zero-cot_param.jsonl_C", "")

PER_MODEL = {}
for _, r in _fit_df.iterrows():
    PER_MODEL[_clean(r["model_acc_col"])] = dict(
        a=float(r["a_scale_E_model"]), b=float(r["b_scale_E_itl"]),
        c=float(r["c_scale_R_itr"]),   d=float(r["d_scale_R0"]),
    )

U_MODEL_GLOBAL = {}
for _, r in _u_df.iterrows():
    name, split = _clean(r["model_acc_col"]), r["split"]
    if split == "test" or name not in U_MODEL_GLOBAL:
        U_MODEL_GLOBAL[name] = float(r["U_model"])

U_MODEL_YAML = {k: float(v) for k, v in _model_config.items()}

# ── Data-fitted U_model (Brier-optimal on ground truth, 覆盖 CSV 值) ──
# 拟合关系: U_model = 1.7874 * mean_acc + 0.4347 (R²=0.965)
U_MODEL_FITTED = {
    # 有 ground truth 数据拟合的 (覆盖 CSV)
    "gpt-3.5-turbo":     1.1132,
    "gpt-4o-mini":       1.3623,
    "gpt-4o":            1.4888,
    "gemini-1.5-flash":  1.3088,
    "gemini-2.0-flash":  1.4616,
    "deepseek-r1-250120":1.5671,
    "deepseek-v3.1":     0.9587,
    "qwen2.5-32b-instruct": 1.1246,
    "qwen3-32b":         1.1274,
    "claude-sonnet-4-20250514": 1.0830,
    # 线性外推 (U = 1.7874 * est_acc + 0.4347)
    "gpt-5.4":           1.6501,  # est_acc=0.68
    "gpt-5.4-mini":      1.4527,  # est_acc=0.57
    "claude-opus-4-6":   1.6143,  # est_acc=0.66
    "claude-4.6":        1.6143,  # alias
    "o1":                1.5432,  # est_acc=0.62
    "o1-mini":           1.3982,  # est_acc=0.54
    "o1-pro":            1.6322,  # est_acc=0.67
    "o3":                1.7216,  # est_acc=0.72
    "o3-mini":           1.5432,  # est_acc=0.62
    "o4-mini":           1.6322,  # est_acc=0.67
}
# 未拟合模型的估算 (仅填补空缺)
U_MODEL_GLOBAL_EST = {
    "gpt-4-turbo":       1.38,
    "gpt-4.1":           1.45,
    "gpt-4.1-mini":      1.28,
    "gpt-4.1-nano":      1.08,
    "claude-3-5-sonnet-20241022": 1.08,
    "claude-3-5-haiku-20241022":  0.95,
    "claude-3-opus-20240229":     1.15,
    "claude-opus-4":     1.55,
    "claude-sonnet-4":   1.08,
    "gemini-2.0-pro":    1.46,
    "gemini-2.5-pro":    1.58,
    "gemini-2.5-flash":  1.50,
    "deepseek-v3":       1.20,
    "deepseek-r1-0528":  1.57,
    "qwen2.5-14B-instruct": 1.00,
    "qwen3-8b":          0.95,
    "qwen3-14b":         1.05,
    "qwen3-72b":         1.30,
    "qwen3-235b":        1.45,
    "llama-3.1-8b-instruct":   0.85,
    "llama-3.1-70b-instruct":  1.10,
    "llama-3.1-405b-instruct": 1.28,
    "llama-3.3-70b-instruct":  1.15,
    "llama-4-scout":     1.22,
    "llama-4-maverick":  1.32,
    "mistral-large-2":   1.20,
    "mistral-small":     0.95,
}
# 合并优先级: fitted > CSV > EST > yaml
for k, v in U_MODEL_FITTED.items():
    U_MODEL_GLOBAL[k] = v  # fitted 覆盖一切
for k, v in U_MODEL_GLOBAL_EST.items():
    if k not in U_MODEL_GLOBAL:
        U_MODEL_GLOBAL[k] = v

ALL_MODELS = sorted(set(list(PER_MODEL) + list(U_MODEL_GLOBAL) + list(U_MODEL_YAML)))

def _resolve_u_model(model: str, override: Optional[float], mode: str = "global") -> float:
    if override is not None:
        return override
    if mode == "global":
        # global 模式只用 global 量纲 (~0.8-1.7)
        if model in U_MODEL_GLOBAL:
            return U_MODEL_GLOBAL[model]
        raise ValueError(f"模型 '{model}' 无 global U_model，请手动传入 U_model 参数")
    else:
        # per_model 模式用 yaml 量纲 (~28-31)
        if model in U_MODEL_YAML:
            return U_MODEL_YAML[model]
        raise ValueError(f"模型 '{model}' 无 per_model U_model，请手动传入 U_model 参数")

# ── OpenAI 客户端 & 常量 ──────────────────────────────────

_client: Optional[OpenAI] = None
EMB_MODEL = "text-embedding-3-small"
RUBRIC_MODEL = "gpt-4o"

def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()  # 从 OPENAI_API_KEY 环境变量读取
    return _client
U_W = 0.05       # embedding 投影权重
R0_DEFAULT = 2.5  # 基线常数

RUBRIC_PROMPT = """You are a reasoning difficulty assessor. Given a question (which may include context, examples, or background), do FOUR things:

1. **Separate** the input into:
   - "query": the core question being asked (the part the model must answer)
   - "context": any background information, examples, definitions, or supporting context provided (empty string "" if none)

2. **Count and estimate** reasoning difficulty by carefully examining the problem structure:
   - "plan_num": number of high-level reasoning/planning steps needed to solve (int, typically 1-20, can be higher for complex proofs)
   - "calculate_num": TOTAL number of individual arithmetic operations needed to reach the answer. For multi-step problems, multiply: (operations per step) × (number of steps). E.g., if a problem requires adding 300 six-digit numbers, calculate_num ≈ 300. If it requires 50 steps each with 10 multiplications, calculate_num ≈ 500. Use 0 if no calculation needed.
   - "operation_num": number of discrete local operations, transformations, or items to process. IMPORTANT: Actually COUNT items in lists, steps in sequences, moves in paths, rows in tables, objects to track, etc. If the problem lists 200 moves/steps/items, operation_num = 200. No upper limit — report the true count.
   - "entity_num": number of distinct entities, objects, or variables that must be tracked simultaneously to solve the problem (int, typically 1-20). E.g., tracking 3 people's positions = 3, solving a system of 4 equations with 4 unknowns = 4.

3. **Classify** the specific academic discipline:
   - "discipline": the most specific standard academic discipline or subject this question belongs to, in English (e.g., "organic chemistry", "number theory", "anatomy", "criminal law", "fluid mechanics", "boolean expressions", "word sorting", "clinical knowledge", "abstract algebra", "pediatrics")
   Use standard academic discipline names. Be as specific as possible.

4. **Estimate** domain knowledge requirement (float, 0.0-6.0):
   - "knowledge_difficulty": how much specialized domain knowledge is needed to answer correctly
     - 0.0-0.5: pure logic/pattern matching, no domain knowledge at all
     - 1.0-1.5: basic common sense or elementary school knowledge
     - 2.0-2.5: standard academic knowledge (typical exam question, undergraduate intro)
     - 3.0-3.5: solid domain expertise needed (advanced coursework, professional certification)
     - 4.0-4.5: deep specialized knowledge (graduate level, medical/legal exams, niche engineering)
     - 5.0-6.0: extremely rare or cutting-edge expertise

Return ONLY a JSON object with these eight fields: query, context, plan_num, calculate_num, operation_num, entity_num, discipline, knowledge_difficulty."""

# OOD 校准曲线: knowledge_difficulty → task_constant (基于 task_config R 分位数)
_all_task_R = sorted([c["R"] if isinstance(c, dict) else c for c in TASK_CONFIG.values()])
_KD_BREAKPOINTS = [
    (0, float(np.percentile(_all_task_R, 5))),
    (1, float(np.percentile(_all_task_R, 15))),
    (2, float(np.percentile(_all_task_R, 30))),
    (3, float(np.percentile(_all_task_R, 50))),
    (4, float(np.percentile(_all_task_R, 70))),
    (5, float(np.percentile(_all_task_R, 85))),
    (6, float(np.percentile(_all_task_R, 97))),
]

def calibrate_knowledge_difficulty(kd: float) -> float:
    """Map knowledge_difficulty (0-6) to calibrated task_constant using task_config R percentiles"""
    kd = max(0.0, min(6.0, kd))
    for i in range(len(_KD_BREAKPOINTS) - 1):
        x0, y0 = _KD_BREAKPOINTS[i]
        x1, y1 = _KD_BREAKPOINTS[i + 1]
        if kd <= x1:
            t = (kd - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return _KD_BREAKPOINTS[-1][1]

EMB_SCALE = 2.8  # OpenAI text-embedding-3-small → bge-m3 投影量纲补偿

# ── 特征提取 ──────────────────────────────────────────────

def compute_u_icl(query_text: str, context_text: str) -> float:
    """分别 embed query 和 context，context 投影到 query → U_icl"""
    if not context_text or not context_text.strip():
        return 0.0
    resp = _get_client().embeddings.create(input=[query_text, context_text], model=EMB_MODEL)
    q_emb = np.array(resp.data[0].embedding)
    c_emb = np.array(resp.data[1].embedding)
    norm_q = np.linalg.norm(q_emb) + 1e-12
    flux = float(np.dot(c_emb, q_emb) / norm_q)
    return flux * EMB_SCALE  # 补偿 OpenAI vs bge-m3 投影量纲差异


def extract_rubric(query_text: str) -> dict:
    """调 LLM 提取 rubric 指标 + query/context 拆分 (一次调用)"""
    resp = _get_client().chat.completions.create(
        model=RUBRIC_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": RUBRIC_PROMPT},
            {"role": "user", "content": query_text},
        ],
        temperature=0,
    )
    return json.loads(resp.choices[0].message.content)


def compute_r(rubric: dict, task_name: Optional[str] = None) -> dict:
    """从 rubric 指标计算 R (串联电阻: plan_r + calculate_r + local_r + entity_r + task_constant)

    task_constant: in-domain 用 task_config 查表, OOD 用 LLM 预测的 knowledge_difficulty
    返回 dict 包含各分量和总 R，供 calibrate 使用"""
    plan_num = rubric.get("plan_num", 0)
    calculate_num = rubric.get("calculate_num", 0)
    operation_num = rubric.get("operation_num", 0)
    entity_num = rubric.get("entity_num", 1)

    plan_r = abs(plan_num) / 7.0
    calculate_r = abs(math.log(calculate_num)) / 18 if calculate_num > 0 else 0
    local_r = abs(operation_num) / 10 if operation_num > 0 else 0
    entity_r = abs(entity_num - 1) / 0.1 if entity_num is not None and entity_num != 0 else 0

    # task_constant: in-domain 查表, OOD 由 LLM knowledge_difficulty 预测
    if task_name and task_name in TASK_CONFIG:
        tc = TASK_CONFIG[task_name]
        task_constant = tc["R"] if isinstance(tc, dict) else tc
    else:
        kd = float(rubric.get("knowledge_difficulty", 2.0))
        task_constant = calibrate_knowledge_difficulty(kd)

    R = plan_r + calculate_r + local_r + entity_r + task_constant
    return {
        "R": R, "plan_r": plan_r, "calculate_r": calculate_r,
        "local_r": local_r, "entity_r": entity_r, "task_constant": task_constant,
    }


# ── ECP 核心 ──────────────────────────────────────────────

def _ecp_raw(E_model, E_itl, Ritr_s, R0_s, eps=1e-12):
    denom = (Ritr_s + R0_s) ** 2 + eps
    return ((E_model + E_itl) ** 2) * R0_s / denom


def predict_global(model, U_icl, R, R0, U_model_override=None):
    um = _resolve_u_model(model, U_model_override, mode="global")
    b, c, d = GLOBAL_PARAMS["b_scale_E_itl"], GLOBAL_PARAMS["c_scale_R_itr"], GLOBAL_PARAMS["d_scale_R0"]
    P = _ecp_raw(um, b * np.asarray(U_icl), c * np.asarray(R), d * np.asarray(R0))
    return np.clip(P, 0.0, 1.0)


def predict_per_model(model, U_icl, R, R0, U_model_override=None):
    p = PER_MODEL.get(model)
    if p is None:
        raise ValueError(f"模型 '{model}' 无独立拟合参数，可用: {list(PER_MODEL)}")
    um = _resolve_u_model(model, U_model_override, mode="per_model")
    P = _ecp_raw(p["a"]*um, p["b"]*np.asarray(U_icl), p["c"]*np.asarray(R), p["d"]*np.asarray(R0))
    return np.clip(P, 0.0, 1.0)


# ── Post-hoc 校准 ────────────────────────────────────────

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def calibrate(ecp_raw, model: str, R, U_ICL, plan_r, calculate_r, local_r, entity_r=0):
    """校准: 优先用 GradientBoosting (含 U_model), fallback 到 Logistic"""
    ecp_raw = np.asarray(ecp_raw, dtype=float)
    R = np.asarray(R, dtype=float)
    U_ICL = np.asarray(U_ICL, dtype=float)
    plan_r = np.asarray(plan_r, dtype=float)
    calculate_r = np.asarray(calculate_r, dtype=float)
    local_r = np.asarray(local_r, dtype=float)
    entity_r = np.asarray(entity_r, dtype=float)

    # 获取 U_model
    um = U_MODEL_GLOBAL.get(model, 1.3)

    if CALIBRATION_GB is not None:
        feat_map = {
            "ecp_raw": ecp_raw, "ecp_sq": ecp_raw ** 2,
            "ecp_R": ecp_raw * R, "R": R, "log_R": np.log1p(R),
            "U_ICL": U_ICL, "U_model": np.full_like(ecp_raw, um),
            "plan_r": plan_r, "calculate_r": calculate_r, "local_r": local_r,
            "entity_r": entity_r,
        }
        feat_names = CALIBRATION_GB_META["features"]
        X = np.column_stack([feat_map[f] for f in feat_names])
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return CALIBRATION_GB.predict_proba(X)[:, 1] if X.shape[0] > 1 else float(CALIBRATION_GB.predict_proba(X)[0, 1])

    # Fallback: logistic regression
    if CALIBRATION is None:
        return np.clip(ecp_raw, 0, 1)
    params = CALIBRATION.get("per_model", {}).get(model, CALIBRATION.get("global"))
    if params is None:
        return np.clip(ecp_raw, 0, 1)
    c = params["coefficients"]
    feat_map = {
        "ecp_raw": ecp_raw, "ecp_sq": ecp_raw ** 2,
        "ecp_R": ecp_raw * R, "R": R, "log_R": np.log1p(R),
        "U_ICL": U_ICL, "plan_r": plan_r, "calculate_r": calculate_r, "local_r": local_r,
        "entity_r": entity_r,
    }
    logit = params["intercept"]
    for feat_name, coef in c.items():
        if feat_name in feat_map:
            logit = logit + coef * feat_map[feat_name]
    return _sigmoid(logit)


# ── 请求/响应模型 ─────────────────────────────────────────

class AutoPredictReq(BaseModel):
    model: str = Field(..., description="目标模型名, 如 'gpt-4o'")
    query: str = Field(..., description="题目文本")
    task_name: Optional[str] = Field(None, description="任务名 (用于查 task_constant)")
    R: Optional[float] = Field(None, description="直接提供 R (跳过 LLM rubric)")
    U_icl: Optional[float] = Field(None, description="直接提供 U_icl (跳过 embedding)")
    U_model: Optional[float] = Field(None, description="覆盖 U_model")
    mode: str = Field("global", description="'global' 或 'per_model'")

class AutoPredictResp(BaseModel):
    model: str
    predicted_accuracy: float
    ecp_raw: float
    U_icl: float
    R: float
    R_components: Optional[dict] = None
    query_part: Optional[str] = None
    context_part: Optional[str] = None
    rubric: Optional[dict] = None
    mode: str

class FeaturePredictReq(BaseModel):
    model: str
    U_icl: float
    R: float
    R0: float = Field(R0_DEFAULT)
    U_model: Optional[float] = None
    mode: str = "global"

class PredictResp(BaseModel):
    model: str
    predicted_accuracy: float
    mode: str

class BatchReq(BaseModel):
    model: str
    U_icl: List[float]
    R: List[float]
    R0: Optional[List[float]] = None
    U_model: Optional[float] = None
    mode: str = "global"

class BatchResp(BaseModel):
    model: str
    predicted_accuracy: List[float]
    mode: str
    count: int


# ── 路由 ──────────────────────────────────────────────────

@app.get("/models")
def list_models():
    out = {}
    for m in ALL_MODELS:
        info = {}
        if m in U_MODEL_YAML: info["U_model_yaml"] = U_MODEL_YAML[m]
        if m in U_MODEL_GLOBAL: info["U_model_global"] = U_MODEL_GLOBAL[m]
        if m in PER_MODEL: info["per_model_params"] = PER_MODEL[m]
        out[m] = info
    return {"models": out, "global_params": {
        "b": GLOBAL_PARAMS["b_scale_E_itl"],
        "c": GLOBAL_PARAMS["c_scale_R_itr"],
        "d": GLOBAL_PARAMS["d_scale_R0"],
    }}


@app.get("/tasks")
def list_tasks():
    """列出所有已知任务及其 R 常数"""
    return {k: v["R"] if isinstance(v, dict) else v for k, v in TASK_CONFIG.items()}


@app.post("/predict", response_model=AutoPredictResp)
def predict_auto(req: AutoPredictReq):
    """全自动预测: 题目文本 + 模型 → LLM 拆分 query/context + rubric → embedding 投影 → 预测准确率

    可选: 直接传入 R 或 U_icl 跳过对应的 API 调用"""
    try:
        # 1) 调 LLM: 拆分 query/context + 提取 rubric (一次调用)
        rubric = None
        query_part, context_part = None, None
        if req.R is None or req.U_icl is None:
            rubric = extract_rubric(req.query)
            query_part = rubric.get("query", req.query)
            context_part = rubric.get("context", "")

        # 2) U_icl: 用户提供 or context→query 投影
        u_icl = req.U_icl if req.U_icl is not None else compute_u_icl(query_part, context_part)

        # 3) R: 用户提供 or 从 rubric 计算
        r_components = None
        if req.R is not None:
            r_val = req.R
            plan_r = calculate_r = local_r = entity_r = 0.0
        else:
            r_dict = compute_r(rubric, req.task_name)
            r_val = r_dict["R"]
            plan_r = r_dict["plan_r"]
            calculate_r = r_dict["calculate_r"]
            local_r = r_dict["local_r"]
            entity_r = r_dict["entity_r"]
            r_components = r_dict

        # 4) ECP raw prediction
        fn = predict_per_model if req.mode == "per_model" else predict_global
        p_raw = fn(req.model, [u_icl], [r_val], [R0_DEFAULT], req.U_model)
        ecp_raw = float(p_raw[0])

        # 5) Calibration
        p_cal = calibrate(
            [ecp_raw], req.model, [r_val], [u_icl],
            [plan_r], [calculate_r], [local_r], [entity_r],
        )
        predicted = float(p_cal) if np.ndim(p_cal) == 0 else float(np.asarray(p_cal).flat[0])

        return AutoPredictResp(
            model=req.model, predicted_accuracy=round(predicted, 6),
            ecp_raw=round(ecp_raw, 6),
            U_icl=round(u_icl, 6), R=round(r_val, 6),
            R_components=r_components,
            query_part=query_part, context_part=context_part,
            rubric=rubric, mode=req.mode,
        )
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/predict/features", response_model=PredictResp)
def predict_features(req: FeaturePredictReq):
    """从已有特征预测 (不调用外部 API)"""
    try:
        fn = predict_per_model if req.mode == "per_model" else predict_global
        p = fn(req.model, [req.U_icl], [req.R], [req.R0], req.U_model)
        return PredictResp(model=req.model, predicted_accuracy=round(float(p[0]), 6), mode=req.mode)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/predict/batch", response_model=BatchResp)
def predict_batch(req: BatchReq):
    """批量预测 (从已有特征)"""
    n = len(req.U_icl)
    if len(req.R) != n:
        raise HTTPException(400, "U_icl 和 R 长度必须一致")
    R0 = req.R0 if req.R0 is not None else [R0_DEFAULT] * n
    if len(R0) != n:
        raise HTTPException(400, "R0 长度不一致")
    try:
        fn = predict_per_model if req.mode == "per_model" else predict_global
        p = fn(req.model, np.array(req.U_icl), np.array(req.R), np.array(R0), req.U_model)
        return BatchResp(model=req.model, predicted_accuracy=[round(float(x), 6) for x in p],
                         mode=req.mode, count=n)
    except ValueError as e:
        raise HTTPException(400, str(e))


# ── Lite / Hybrid 端点 (v2) ──────────────────────────────

LITE_LENGTH_THRESHOLD = 300  # chars, R²=0.90 at this threshold, 73% queries go lite

class LitePredictResp(BaseModel):
    model: str
    predicted_accuracy: float
    ecp_raw: float
    R: float
    U_icl: float
    R_components: Optional[dict] = None
    mode: str
    pipeline: str  # "lite" or "full"

class HybridPredictReq(BaseModel):
    model: str = Field(..., description="目标模型名")
    query: str = Field(..., description="题目文本")
    task_name: Optional[str] = Field(None, description="任务名 (full pipeline only)")
    U_model: Optional[float] = Field(None, description="覆盖 U_model")
    mode: str = Field("global", description="'global' 或 'per_model'")
    force: Optional[str] = Field(None, description="强制 'lite' 或 'full'，不传则自动路由")
    threshold: Optional[int] = Field(None, description="自定义路由阈值 (chars)")


@app.post("/predict/lite", response_model=LitePredictResp)
def predict_lite(req: HybridPredictReq):
    """Lite 预测: 纯 MLP，零外部 API 调用，$0 成本

    R²=0.87 (全局), 适合短文本快速预测"""
    if MLP_R is None or MLP_U is None:
        raise HTTPException(500, "Lite MLP 模型未加载")
    try:
        X = np.array([_surface_features(req.query)])
        pred_r = MLP_R.predict(X)[0]  # [R, plan_r, calculate_r, local_r]
        pred_u = float(MLP_U.predict(X)[0])

        r_val = float(pred_r[0])
        plan_r = float(pred_r[1])
        calculate_r = float(pred_r[2])
        local_r = float(pred_r[3])

        fn = predict_per_model if req.mode == "per_model" else predict_global
        p_raw = fn(req.model, [pred_u], [r_val], [R0_DEFAULT], req.U_model)
        ecp_raw = float(p_raw[0])

        p_cal = calibrate([ecp_raw], req.model, [r_val], [pred_u],
                          [plan_r], [calculate_r], [local_r], [0.0])
        predicted = float(p_cal) if np.ndim(p_cal) == 0 else float(np.asarray(p_cal).flat[0])

        return LitePredictResp(
            model=req.model, predicted_accuracy=round(predicted, 6),
            ecp_raw=round(ecp_raw, 6), R=round(r_val, 4), U_icl=round(pred_u, 4),
            R_components={"R": round(r_val,4), "plan_r": round(plan_r,4),
                          "calculate_r": round(calculate_r,4), "local_r": round(local_r,4),
                          "entity_r": 0.0},
            mode=req.mode, pipeline="lite",
        )
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/predict/v2", response_model=LitePredictResp)
def predict_v2(req: HybridPredictReq):
    """Hybrid v2: 短输入走 lite ($0)，长输入走 full ($0.003)

    自动路由阈值 300 chars → 全局 R²=0.90, 平均成本 $0.0008/query"""
    threshold = req.threshold or LITE_LENGTH_THRESHOLD
    use_lite = req.force == "lite" or (req.force != "full" and len(req.query) <= threshold)

    if use_lite and MLP_R is not None:
        return predict_lite(req)

    # Full pipeline
    try:
        rubric = extract_rubric(req.query)
        query_part = rubric.get("query", req.query)
        context_part = rubric.get("context", "")
        u_icl = compute_u_icl(query_part, context_part)
        r_dict = compute_r(rubric, req.task_name)
        r_val = r_dict["R"]

        fn = predict_per_model if req.mode == "per_model" else predict_global
        p_raw = fn(req.model, [u_icl], [r_val], [R0_DEFAULT], req.U_model)
        ecp_raw = float(p_raw[0])

        p_cal = calibrate([ecp_raw], req.model, [r_val], [u_icl],
                          [r_dict["plan_r"]], [r_dict["calculate_r"]],
                          [r_dict["local_r"]], [r_dict["entity_r"]])
        predicted = float(p_cal) if np.ndim(p_cal) == 0 else float(np.asarray(p_cal).flat[0])

        return LitePredictResp(
            model=req.model, predicted_accuracy=round(predicted, 6),
            ecp_raw=round(ecp_raw, 6), R=round(r_val, 4), U_icl=round(u_icl, 4),
            R_components=r_dict, mode=req.mode, pipeline="full",
        )
    except Exception as e:
        raise HTTPException(400, str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
