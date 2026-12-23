"""离线优化: 用已有的 50 样本 live 预测结果, 拟合 post-hoc 校准, 交叉验证评估"""
import os, sys, json, random
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import cross_val_predict, LeaveOneOut
from sklearn.metrics import brier_score_loss, log_loss
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, BASE)
from api import predict_global, U_MODEL_GLOBAL, GLOBAL_PARAMS

# ── 加载数据 ──
df = pd.read_csv(os.path.join(ROOT, "experiments/theory_verification/itl_verification/merged_output.csv"))
df = df.set_index("index")
model_col = "gpt-4o-zero-cot_param.jsonl_C"

questions = {}
with open(os.path.join(ROOT, "data", "all_data.jsonl")) as f:
    for line in f:
        obj = json.loads(line)
        questions[obj["id"]] = obj

valid_idx = [idx for idx in df.index if idx in questions and not pd.isna(df.loc[idx, model_col])]

# ── 用 seed=77 的 50 样本 (上次完整运行的结果) ──
# 直接用预存特征模拟 live 管线的特征偏差, 大规模评估
# 策略: 在全量数据上模拟 live 特征的系统性偏差, 然后拟合校准

# 先分析 live vs stored 的特征关系 (从之前的 50 样本观察到的)
# R_live ≈ R_stored * 0.79 + noise  (mean 2.39 vs 3.03)
# U_icl_live ≈ U_icl_stored * 1.07 + noise (mean 0.73 vs 0.68)

# 但更好的方式: 直接在预存特征上做全量评估, 然后加 post-hoc 校准
# 这样可以用大量数据拟合校准模型

print("=" * 80)
print("方案: 在全量 60 万样本上评估不同校准策略")
print("=" * 80)

# 获取所有模型的预测
model_cols = [c for c in df.columns if c.endswith("_param.jsonl_C")]

def _clean(col):
    return col.replace("-zero-cot_param.jsonl_C", "")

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
print(f"总样本: {len(long)}")

# ── 按 source 分 train/test ──
sources = long["source"].unique()
np.random.seed(42)
np.random.shuffle(sources)
n_train = int(len(sources) * 0.8)
src_train = set(sources[:n_train])
src_test = set(sources[n_train:])

train = long[long["source"].isin(src_train)].copy()
test = long[long["source"].isin(src_test)].copy()
print(f"Train: {len(train)} ({len(src_train)} tasks), Test: {len(test)} ({len(src_test)} tasks)")

def evaluate(y_true, y_pred, label):
    y_pred = np.clip(y_pred, 1e-7, 1-1e-7)
    brier = brier_score_loss(y_true, y_pred)
    r_pb, _ = stats.pointbiserialr(y_true, y_pred)
    # ECE
    bins = np.linspace(0, 1, 21)
    ece = 0
    for j in range(len(bins)-1):
        m = (y_pred >= bins[j]) & (y_pred < bins[j+1])
        if m.sum() == 0: continue
        ece += m.sum() * abs(y_pred[m].mean() - y_true[m].mean())
    ece /= len(y_true)
    print(f"  {label:40s}  Brier={brier:.4f}  r_pb={r_pb:.4f}  ECE={ece:.4f}")
    return brier, r_pb, ece

# ── 方法 1: Raw ECP ──
print("\nTest set:")
evaluate(test["actual"].values, test["ecp_raw"].values, "Raw ECP")

# ── 方法 2: Platt scaling (全局) ──
platt = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
platt.fit(train[["ecp_raw"]], train["actual"])
evaluate(test["actual"].values, platt.predict_proba(test[["ecp_raw"]])[:, 1], "Platt scaling")

# ── 方法 3: Platt + R + U_ICL ──
feat3 = ["ecp_raw", "R", "U_ICL"]
platt3 = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
platt3.fit(train[feat3], train["actual"])
evaluate(test["actual"].values, platt3.predict_proba(test[feat3])[:, 1], "Platt + R + U_ICL")

# ── 方法 4: Platt + R + U_ICL + rubric 细项 ──
feat4 = ["ecp_raw", "R", "U_ICL", "plan_r", "calculate_r", "local_r"]
platt4 = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
platt4.fit(train[feat4], train["actual"])
evaluate(test["actual"].values, platt4.predict_proba(test[feat4])[:, 1], "Platt + R + U_ICL + rubric")

# ── 方法 5: Isotonic ──
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(train["ecp_raw"], train["actual"])
evaluate(test["actual"].values, iso.predict(test["ecp_raw"]), "Isotonic")

# ── 方法 6: 两阶段 - 先用 R,U_ICL 校准特征, 再走 ECP ──
# 拟合 R_calibrated = a*R + b*U_ICL + c*plan_r + d*calculate_r + e*local_r + f
from sklearn.linear_model import LinearRegression

# 用 train 数据拟合: 什么样的 (R, U_ICL, rubric) 组合能让 ECP 预测最准
# 目标: 找到校准后的 R 和 U_ICL, 使得 ECP(R_cal, U_icl_cal) 最接近 actual
# 这等价于直接在 logit 空间做回归

# ── 方法 7: 按模型分别 Platt ──
print("\n按模型分别校准:")
test_preds_per_model = test.copy()
test_preds_per_model["platt_per_model"] = np.nan
for mname in test["model"].unique():
    tr = train[train["model"] == mname]
    te_mask = test["model"] == mname
    if len(tr) < 10:
        continue
    pm = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    pm.fit(tr[["ecp_raw"]], tr["actual"])
    test_preds_per_model.loc[te_mask, "platt_per_model"] = pm.predict_proba(test.loc[te_mask, ["ecp_raw"]])[:, 1]

valid_mask = test_preds_per_model["platt_per_model"].notna()
evaluate(test.loc[valid_mask, "actual"].values,
         test_preds_per_model.loc[valid_mask, "platt_per_model"].values,
         "Platt per-model")

# ── 方法 8: Platt + R + U_ICL 按模型 ──
test_preds_per_model["platt_ctx_per_model"] = np.nan
for mname in test["model"].unique():
    tr = train[train["model"] == mname]
    te_mask = test["model"] == mname
    if len(tr) < 10:
        continue
    pm = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    pm.fit(tr[feat4], tr["actual"])
    test_preds_per_model.loc[te_mask, "platt_ctx_per_model"] = pm.predict_proba(test.loc[te_mask, feat4])[:, 1]

valid_mask = test_preds_per_model["platt_ctx_per_model"].notna()
evaluate(test.loc[valid_mask, "actual"].values,
         test_preds_per_model.loc[valid_mask, "platt_ctx_per_model"].values,
         "Platt + context per-model")

# ── 导出最佳校准模型参数 ──
print("\n" + "=" * 80)
print("最佳全局校准模型参数 (Platt + R + U_ICL + rubric):")
print(f"  intercept: {platt4.intercept_[0]:.6f}")
for name, coef in zip(feat4, platt4.coef_[0]):
    print(f"  {name}: {coef:.6f}")

print("\n最佳全局校准模型参数 (Platt + R + U_ICL):")
print(f"  intercept: {platt3.intercept_[0]:.6f}")
for name, coef in zip(feat3, platt3.coef_[0]):
    print(f"  {name}: {coef:.6f}")
