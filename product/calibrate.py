"""ECP 后校准: Platt scaling + context-aware calibration, 逐样本评估"""
import os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from scipy import stats
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, BASE)
from api import predict_global, U_MODEL_GLOBAL

# ── 加载数据 ──
df = pd.read_csv(os.path.join(ROOT, "experiments/theory_verification/itl_verification/merged_output.csv"))

def _clean(col):
    return col.replace("-zero-cot_param.jsonl_C", "")

model_cols = [c for c in df.columns if c.endswith("_param.jsonl_C")]

# 构建长表: (sample, model) → (ecp_pred, actual, context_features)
rows = []
for mcol in model_cols:
    mname = _clean(mcol)
    if mname not in U_MODEL_GLOBAL:
        continue
    mask = df[mcol].notna()
    sub = df[mask]
    preds = predict_global(mname, sub["U_ICL"].values, sub["R"].values, sub["R_0"].values)
    for i, idx in enumerate(sub.index):
        rows.append({
            "model": mname,
            "source": sub.loc[idx, "source"],
            "ecp_raw": float(preds[i]),
            "actual": float(sub.loc[idx, mcol]),
            "U_ICL": float(sub.loc[idx, "U_ICL"]),
            "R": float(sub.loc[idx, "R"]),
            "plan_r": float(sub.loc[idx, "plan_r"]),
            "calculate_r": float(sub.loc[idx, "calculate_r"]),
            "local_r": float(sub.loc[idx, "local_r"]),
        })

long = pd.DataFrame(rows)
print(f"总样本: {len(long)}, 模型数: {long['model'].nunique()}, 任务数: {long['source'].nunique()}")
print(f"Raw ECP 均值: {long['ecp_raw'].mean():.4f}, 真实均值: {long['actual'].mean():.4f}\n")

# ── train/test split (按 source 分层) ──
sources = long["source"].unique()
src_train, src_test = train_test_split(sources, test_size=0.2, random_state=42)
train = long[long["source"].isin(src_train)]
test = long[long["source"].isin(src_test)]
print(f"Train: {len(train)} samples, {train['source'].nunique()} tasks")
print(f"Test:  {len(test)} samples, {test['source'].nunique()} tasks\n")

# ── 评估函数 ──
def evaluate(y_true, y_pred, label):
    y_pred = np.clip(y_pred, 1e-7, 1-1e-7)
    brier = brier_score_loss(y_true, y_pred)
    ll = log_loss(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    r_pb, _ = stats.pointbiserialr(y_true, y_pred)
    # ECE (20 bins)
    bins = np.linspace(0, 1, 21)
    ece = 0
    for j in range(len(bins)-1):
        m = (y_pred >= bins[j]) & (y_pred < bins[j+1])
        if m.sum() == 0: continue
        ece += m.sum() * abs(y_pred[m].mean() - y_true[m].mean())
    ece /= len(y_true)
    print(f"  {label:30s}  Brier={brier:.4f}  LogLoss={ll:.4f}  AUC={auc:.4f}  r_pb={r_pb:.4f}  ECE={ece:.4f}")
    return {"label": label, "brier": brier, "logloss": ll, "auc": auc, "r_pb": r_pb, "ece": ece}

# ── 方法 1: Raw ECP (无校准) ──
print("=" * 100)
print("Test set 评估:")
evaluate(test["actual"].values, test["ecp_raw"].values, "Raw ECP (no calibration)")

# ── 方法 2: Platt scaling (全局) ──
platt = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
platt.fit(train[["ecp_raw"]], train["actual"])
test_platt = platt.predict_proba(test[["ecp_raw"]])[:, 1]
evaluate(test["actual"].values, test_platt, "Platt scaling (global)")

# ── 方法 3: Isotonic regression ──
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(train["ecp_raw"], train["actual"])
test_iso = iso.predict(test["ecp_raw"])
evaluate(test["actual"].values, test_iso, "Isotonic regression")

# ── 方法 4: Platt + context (U_ICL, R) ──
feat_cols = ["ecp_raw", "U_ICL", "R"]
platt_ctx = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
platt_ctx.fit(train[feat_cols], train["actual"])
test_platt_ctx = platt_ctx.predict_proba(test[feat_cols])[:, 1]
evaluate(test["actual"].values, test_platt_ctx, "Platt + context (U_ICL, R)")

# ── 方法 5: Platt + context + rubric ──
feat_cols2 = ["ecp_raw", "U_ICL", "R", "plan_r", "calculate_r", "local_r"]
platt_full = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
platt_full.fit(train[feat_cols2], train["actual"])
test_platt_full = platt_full.predict_proba(test[feat_cols2])[:, 1]
evaluate(test["actual"].values, test_platt_full, "Platt + context + rubric")

# ── 方法 6: Isotonic + 按 source 分组微调 ──
# 先全局 isotonic, 再按 source 做残差校正
test_iso_src = test.copy()
test_iso_src["iso_pred"] = iso.predict(test["ecp_raw"])
# 训练集按 source 算偏移
train_iso = train.copy()
train_iso["iso_pred"] = iso.predict(train["ecp_raw"])
src_bias = train_iso.groupby("source").apply(lambda g: (g["actual"] - g["iso_pred"]).mean())
test_iso_src["bias"] = test_iso_src["source"].map(src_bias).fillna(0)
test_iso_src_pred = np.clip(test_iso_src["iso_pred"] + test_iso_src["bias"], 0, 1)
evaluate(test["actual"].values, test_iso_src_pred.values, "Isotonic + source bias")

print("=" * 100)

# ── 单独看 gpt-4o ──
print("\ngpt-4o 单模型:")
gpt4o = test[test["model"] == "gpt-4o"]
if len(gpt4o) > 0:
    evaluate(gpt4o["actual"].values, gpt4o["ecp_raw"].values, "Raw ECP")
    evaluate(gpt4o["actual"].values, platt.predict_proba(gpt4o[["ecp_raw"]])[:, 1], "Platt global")
    evaluate(gpt4o["actual"].values, iso.predict(gpt4o["ecp_raw"]), "Isotonic")
    evaluate(gpt4o["actual"].values, platt_ctx.predict_proba(gpt4o[feat_cols])[:, 1], "Platt + context")
    evaluate(gpt4o["actual"].values, platt_full.predict_proba(gpt4o[feat_cols2])[:, 1], "Platt + full context")
