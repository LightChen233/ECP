"""端到端测试: 50 个真实样本, 从原始题目文本开始, 全管线预测 vs 真实准确率"""
import os, sys, json, random, time, math
import numpy as np
import pandas as pd
from dotenv import load_dotenv

# 加载 .env
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, BASE)

from api import predict_global, compute_u_icl, extract_rubric, compute_r, R0_DEFAULT, U_MODEL_GLOBAL, calibrate, match_discipline, match_task_by_embedding, _ecp_raw, GLOBAL_PARAMS

# ── 加载原始题目 ──
questions = {}
with open(os.path.join(ROOT, "data", "all_data.jsonl")) as f:
    for line in f:
        obj = json.loads(line)
        questions[obj["id"]] = obj

# ── 加载真实准确率 ──
df = pd.read_csv(os.path.join(ROOT, "experiments/theory_verification/itl_verification/merged_output.csv"))
df = df.set_index("index")
model_col = "gpt-4o-zero-cot_param.jsonl_C"

# 找到有 gpt-4o 真实结果 且 在 all_data 中有题目文本的样本
valid_idx = [idx for idx in df.index if idx in questions and not pd.isna(df.loc[idx, model_col])]

print(f"可用样本: {len(valid_idx)}")
random.seed(123)  # 新 seed
sample_ids = random.sample(valid_idx, 50)

# ── API 结果缓存 ──
CACHE_PATH = os.path.join(BASE, "e2e_cache.json")
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, "r") as f:
        _cache = json.load(f)
    print(f"已加载缓存: {len(_cache)} 条")
else:
    _cache = {}

def _save_cache():
    with open(CACHE_PATH, "w") as f:
        json.dump(_cache, f, ensure_ascii=False, indent=1)

# ── 逐样本全管线预测 ──
results = []
for i, sid in enumerate(sample_ids):
    q = questions[sid]
    row = df.loc[sid]
    actual = float(row[model_col])

    # 原始题目文本
    query_text = q["question"]
    source = row["source"]

    # 预存特征 (用于对比)
    stored_R = float(row["R"])
    stored_U_ICL = float(row["U_ICL"])

    try:
        # 从缓存读取或调用 API
        if sid in _cache:
            rubric = _cache[sid]["rubric"]
            u_icl = _cache[sid]["u_icl"]
            t_rubric = 0.0
            t_emb = 0.0
        else:
            # Step 1: LLM 提取 rubric + 拆分 query/context
            t0 = time.time()
            rubric = extract_rubric(query_text)
            t_rubric = time.time() - t0

            query_part = rubric.get("query", query_text)
            context_part = rubric.get("context", "")

            # Step 2: Embedding 投影 → U_icl
            t0 = time.time()
            u_icl = compute_u_icl(query_part, context_part)
            t_emb = time.time() - t0

            # 缓存
            _cache[sid] = {"rubric": rubric, "u_icl": u_icl}
            _save_cache()

        query_part = rubric.get("query", query_text)
        context_part = rubric.get("context", "")

        # Step 3: Rubric → R (with embedding + discipline matching)
        discipline = rubric.get("discipline", "")
        kd = float(rubric.get("knowledge_difficulty", 2.0))
        disc_match_r = match_discipline(discipline, kd=kd) if discipline else None
        try:
            emb_match_r, emb_sim, emb_task = match_task_by_embedding(query_text)
        except Exception:
            emb_match_r, emb_sim, emb_task = None, 0.0, None
        try:
            r_val = compute_r(rubric, query_text=query_text)
        except Exception:
            r_val = compute_r(rubric)  # fallback without embedding

        # Step 4: ECP 预测 (unclipped for calibration)
        _b = GLOBAL_PARAMS["b_scale_E_itl"]
        _c = GLOBAL_PARAMS["c_scale_R_itr"]
        _d = GLOBAL_PARAMS["d_scale_R0"]
        _um = U_MODEL_GLOBAL["gpt-4o"]
        ecp_unc = float(_ecp_raw(_um, _b * u_icl, _c * r_val, _d * R0_DEFAULT))
        pred = float(np.clip(ecp_unc, 0, 1))

        # Step 5: Post-hoc 校准 (用 unclipped ECP)
        plan_r = abs(rubric.get("plan_num", 0)) / 7.0
        calc_num = rubric.get("calculate_num", 0)
        calculate_r = abs(math.log(calc_num)) / 18 if calc_num > 0 else 0
        local_r = abs(rubric.get("operation_num", 0)) / 10 if rubric.get("operation_num", 0) > 0 else 0
        pred_cal = float(calibrate(ecp_unc, "gpt-4o", r_val, u_icl, plan_r, calculate_r, local_r))

        # gpt-5.4 预测
        _um_5 = U_MODEL_GLOBAL["gpt-5.4"]
        ecp_5_unc = float(_ecp_raw(_um_5, _b * u_icl, _c * r_val, _d * R0_DEFAULT))
        pred_5 = float(np.clip(ecp_5_unc, 0, 1))
        pred_5_cal = float(calibrate(ecp_5_unc, "gpt-5.4", r_val, u_icl, plan_r, calculate_r, local_r))

        # claude-4.6 预测
        _um_c = U_MODEL_GLOBAL["claude-opus-4-6"]
        ecp_c_unc = float(_ecp_raw(_um_c, _b * u_icl, _c * r_val, _d * R0_DEFAULT))
        pred_c = float(np.clip(ecp_c_unc, 0, 1))
        pred_c_cal = float(calibrate(ecp_c_unc, "claude-opus-4-6", r_val, u_icl, plan_r, calculate_r, local_r))

        # 也用预存特征预测 (对照, 也用 unclipped)
        ecp_stored_unc = float(_ecp_raw(_um, _b * stored_U_ICL, _c * stored_R, _d * R0_DEFAULT))
        pred_stored = float(np.clip(ecp_stored_unc, 0, 1))
        pred_stored_cal = float(calibrate(ecp_stored_unc, "gpt-4o", stored_R, stored_U_ICL,
                                          float(row["plan_r"]), float(row["calculate_r"]), float(row["local_r"])))

        results.append({
            "id": sid, "source": source, "actual": actual,
            "pred_live": pred, "pred_cal": pred_cal,
            "pred_5": pred_5, "pred_5_cal": pred_5_cal,
            "pred_c": pred_c, "pred_c_cal": pred_c_cal,
            "pred_stored": pred_stored, "pred_stored_cal": pred_stored_cal,
            "R_live": r_val, "R_stored": stored_R,
            "U_icl_live": u_icl, "U_icl_stored": stored_U_ICL,
            "discipline": discipline, "disc_matched": disc_match_r is not None,
            "emb_matched": emb_match_r is not None, "emb_match_r": emb_match_r,
            "emb_sim": emb_sim, "emb_task": emb_task,
            "rubric": rubric, "t_rubric": t_rubric, "t_emb": t_emb,
        })
        status = "OK"
    except Exception as e:
        results.append({
            "id": sid, "source": source, "actual": actual,
            "pred_live": None, "pred_stored": None,
            "R_live": None, "R_stored": stored_R,
            "U_icl_live": None, "U_icl_stored": stored_U_ICL,
            "rubric": None, "error": str(e),
        })
        status = f"ERR: {e}"

    _pred = results[-1].get("pred_live", None)
    _pred_str = f"{_pred:.3f}" if isinstance(_pred, (int, float)) and _pred is not None else "?"
    print(f"  [{i+1:2d}/50] {sid[:50]:50s}  actual={actual:.0f}  pred={_pred_str}  {status}")

# ── 汇总 ──
ok = [r for r in results if r["pred_live"] is not None]
print(f"\n成功: {len(ok)}/50")

if len(ok) < 10:
    print("样本太少，无法评估")
    sys.exit(1)

y_true = np.array([r["actual"] for r in ok])
y_live = np.array([r["pred_live"] for r in ok])
y_cal = np.array([r["pred_cal"] for r in ok])
y_5 = np.array([r["pred_5"] for r in ok])
y_5_cal = np.array([r["pred_5_cal"] for r in ok])
y_c = np.array([r["pred_c"] for r in ok])
y_c_cal = np.array([r["pred_c_cal"] for r in ok])
y_stored = np.array([r["pred_stored"] for r in ok])
y_stored_cal = np.array([r["pred_stored_cal"] for r in ok])

from scipy import stats

def _metrics(y_true, y_pred, label):
    brier = np.mean((y_pred - y_true)**2)
    r_pb, _ = stats.pointbiserialr(y_true, y_pred)
    mae = np.mean(np.abs(y_pred - y_true))
    print(f"{label}:")
    print(f"  预测均值: {y_pred.mean():.4f}  Brier: {brier:.4f}  r_pb: {r_pb:.4f}  MAE: {mae:.4f}")

print(f"\n{'='*80}")
print(f"gpt-4o 端到端测试 ({len(ok)} samples)")
print(f"{'='*80}")
print(f"真实准确率均值: {y_true.mean():.4f}\n")

_metrics(y_true, y_live, "gpt-4o Live ECP (raw)")
_metrics(y_true, y_cal, "gpt-4o Live ECP + 校准")
_metrics(y_true, y_stored, "gpt-4o 预存特征 ECP (raw)")
_metrics(y_true, y_stored_cal, "gpt-4o 预存特征 ECP + 校准")
print()
_metrics(y_true, y_5, "gpt-5.4 Live ECP (raw)")
_metrics(y_true, y_5_cal, "gpt-5.4 Live ECP + 校准")
print()
_metrics(y_true, y_c, "claude-4.6 Live ECP (raw)")
_metrics(y_true, y_c_cal, "claude-4.6 Live ECP + 校准")

# R 和 U_icl 对比
R_live = np.array([r["R_live"] for r in ok])
R_stored = np.array([r["R_stored"] for r in ok])
U_live = np.array([r["U_icl_live"] for r in ok])
U_stored = np.array([r["U_icl_stored"] for r in ok])

print(f"\n特征对比:")
print(f"  R:     live mean={R_live.mean():.3f}  stored mean={R_stored.mean():.3f}  corr={np.corrcoef(R_live, R_stored)[0,1]:.4f}")
print(f"  U_icl: live mean={U_live.mean():.4f}  stored mean={U_stored.mean():.4f}  corr={np.corrcoef(U_live, U_stored)[0,1]:.4f}")

# 匹配统计
n_disc = sum(1 for r in ok if r.get("disc_matched"))
n_emb = sum(1 for r in ok if r.get("emb_matched"))
print(f"\n匹配统计:")
print(f"  Embedding匹配: {n_emb}/{len(ok)} ({100*n_emb/len(ok):.0f}%)")
print(f"  学科匹配:      {n_disc}/{len(ok)} ({100*n_disc/len(ok):.0f}%)")
for r in ok:
    disc = r.get("discipline", "?")
    e_flag = "E" if r.get("emb_matched") else " "
    d_flag = "D" if r.get("disc_matched") else " "
    emb_r_str = f"{r.get('emb_match_r', 0):.2f}" if r.get("emb_matched") else "  - "
    print(f"  [{e_flag}{d_flag}] {disc:40s}  emb_R={emb_r_str}  R_live={r['R_live']:.2f}  R_stored={r['R_stored']:.2f}  src={r['source']}")

# 耗时
t_rubrics = [r.get("t_rubric", 0) for r in ok]
t_embs = [r.get("t_emb", 0) for r in ok]
print(f"\n耗时:")
print(f"  Rubric LLM: {np.mean(t_rubrics):.2f}s avg")
print(f"  Embedding:  {np.mean(t_embs):.2f}s avg")
print(f"  总计:       {sum(t_rubrics)+sum(t_embs):.1f}s for {len(ok)} samples")

# ── 逐样本明细 ──
print(f"\n{'='*80}")
print(f"{'ID':>45s}  actual  live  stored  R_live  R_stored")
for r in ok:
    print(f"  {r['id'][:43]:43s}  {r['actual']:5.0f}   {r['pred_live']:.3f}  {r['pred_stored']:.3f}   {r['R_live']:6.2f}   {r['R_stored']:6.2f}")
