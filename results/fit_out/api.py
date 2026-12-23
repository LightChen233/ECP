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
    cd results/fit_out && uvicorn api:app --reload --port 8000
文档:
    http://localhost:8000/docs
"""

import os, json, math
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
from openai import OpenAI

app = FastAPI(title="ECP Prediction API", description="预测 LLM 推理准确率", version="2.0")

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(BASE))

# ── 加载配置 ──────────────────────────────────────────────

_fit_df = pd.read_csv(os.path.join(BASE, "fit_params_by_model.csv"))
with open(os.path.join(BASE, "ood_summary.json"), "r") as f:
    GLOBAL_PARAMS = json.load(f)["global_params"]
_u_df = pd.read_csv(os.path.join(BASE, "U_model_by_model.csv"))
with open(os.path.join(ROOT, "config", "model_config.yaml"), "r") as f:
    _model_config = yaml.safe_load(f)
with open(os.path.join(ROOT, "config", "task_config.yaml"), "r") as f:
    TASK_CONFIG = yaml.safe_load(f)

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
ALL_MODELS = sorted(set(list(PER_MODEL) + list(U_MODEL_GLOBAL) + list(U_MODEL_YAML)))

def _resolve_u_model(model: str, override: Optional[float]) -> float:
    if override is not None:
        return override
    for d in [U_MODEL_GLOBAL, U_MODEL_YAML]:
        if model in d:
            return d[model]
    raise ValueError(f"未找到模型 '{model}' 的 U_model，请手动传入")

# ── OpenAI 客户端 & 常量 ──────────────────────────────────

_client: Optional[OpenAI] = None
EMB_MODEL = "text-embedding-3-small"
RUBRIC_MODEL = "gpt-4o-mini"

def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()  # 从 OPENAI_API_KEY 环境变量读取
    return _client
U_W = 0.05       # embedding 投影权重
R0_DEFAULT = 2.5  # 基线常数

RUBRIC_PROMPT = """You are a reasoning difficulty assessor. Given a question (which may include context, examples, or background), do TWO things:

1. **Separate** the input into:
   - "query": the core question being asked (the part the model must answer)
   - "context": any background information, examples, definitions, or supporting context provided (empty string "" if none)

2. **Estimate** reasoning difficulty:
   - "plan_num": reasoning/planning steps needed (int, 0-20)
   - "calculate_num": arithmetic operations needed (int, 0-1000000, 0 if none)
   - "operation_num": local operations/transformations (int, 0-30)
   - "entity_num": distinct entities/objects involved (int, 1-50)

Return ONLY a JSON object with these six fields: query, context, plan_num, calculate_num, operation_num, entity_num."""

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
    return U_W * flux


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


def compute_r(rubric: dict, task_name: Optional[str] = None) -> float:
    """从 rubric 指标计算 R"""
    plan_num = rubric.get("plan_num", 0)
    calculate_num = rubric.get("calculate_num", 0)
    operation_num = rubric.get("operation_num", 0)
    entity_num = rubric.get("entity_num", 1)

    plan_r = abs(plan_num) / 7.0
    calculate_r = abs(math.log(calculate_num)) / 18 if calculate_num > 0 else 0
    local_r = abs(operation_num) / 10 if operation_num > 0 else 0
    entity_r = abs(entity_num - 1) / 0.1 if entity_num > 0 else 0

    task_constant = 0
    if task_name and task_name in TASK_CONFIG:
        tc = TASK_CONFIG[task_name]
        task_constant = tc["R"] if isinstance(tc, dict) else tc

    return plan_r + calculate_r + local_r + entity_r + task_constant


# ── ECP 核心 ──────────────────────────────────────────────

def _ecp_raw(E_model, E_itl, Ritr_s, R0_s, eps=1e-12):
    denom = (Ritr_s + R0_s) ** 2 + eps
    return ((E_model + E_itl) ** 2) * R0_s / denom


def predict_global(model, U_icl, R, R0, U_model_override=None):
    um = _resolve_u_model(model, U_model_override)
    b, c, d = GLOBAL_PARAMS["b_scale_E_itl"], GLOBAL_PARAMS["c_scale_R_itr"], GLOBAL_PARAMS["d_scale_R0"]
    P = _ecp_raw(um, b * np.asarray(U_icl), c * np.asarray(R), d * np.asarray(R0))
    return np.clip(P, 0.0, 1.0)


def predict_per_model(model, U_icl, R, R0, U_model_override=None):
    p = PER_MODEL.get(model)
    if p is None:
        raise ValueError(f"模型 '{model}' 无独立拟合参数，可用: {list(PER_MODEL)}")
    um = _resolve_u_model(model, U_model_override)
    P = _ecp_raw(p["a"]*um, p["b"]*np.asarray(U_icl), p["c"]*np.asarray(R), p["d"]*np.asarray(R0))
    return np.clip(P, 0.0, 1.0)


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
    U_icl: float
    R: float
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
        if req.R is not None:
            r_val = req.R
        else:
            r_val = compute_r(rubric, req.task_name)

        fn = predict_per_model if req.mode == "per_model" else predict_global
        p = fn(req.model, [u_icl], [r_val], [R0_DEFAULT], req.U_model)

        return AutoPredictResp(
            model=req.model, predicted_accuracy=round(float(p[0]), 6),
            U_icl=round(u_icl, 6), R=round(r_val, 6),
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
