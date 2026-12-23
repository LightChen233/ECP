"""训练统一校准模型 (LogisticRegression, U_model 作为特征, 一个模型覆盖所有 LLM)"""
import os, sys, json, pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from scipy import stats

P = lambda *a, **k: print(*a, **k, flush=True)

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, BASE)
from api import U_MODEL_GLOBAL, GLOBAL_PARAMS, _ecp_raw, R0_DEFAULT

df = pd.read_csv(os.path.join(ROOT, "experiments/theory_verification/itl_verification/merged_output.csv"))
model_cols = [c for c in df.columns if c.endswith("_param.jsonl_C")]

def _clean(col):
    return col.replace("-zero-cot_param.jsonl_C", "")

b = GLOBAL_PARAMS["b_scale_E_itl"]
c = GLOBAL_PARAMS["c_scale_R_itr"]
d = GLOBAL_PARAMS["d_scale_R0"]

# ── 构建长表 ──
frames = []
for mcol in model_cols:
    mname = _clean(mcol)
    if mname not in U_MODEL_GLOBAL:
        continue
    mask = df[mcol].notna()
    sub = df[mask]
    um = U_MODEL_GLOBAL[mname]
    ecp_unclipped = _ecp_raw(um, b * sub["U_ICL"].values, c * sub["R"].values, d * sub["R_0"].values)
    frames.append(pd.DataFrame({
        "model": mname, "U_model": um,
        "ecp_raw": ecp_unclipped,
        "actual": sub[mcol].values.astype(float),
        "R": sub["R"].values.astype(float),
        "U_ICL": sub["U_ICL"].values.astype(float),
        "R_0": sub["R_0"].values.astype(float),
        "plan_r": sub["plan_r"].values.astype(float),
        "calculate_r": sub["calculate_r"].values.astype(float),
        "local_r": sub["local_r"].values.astype(float),
        "entity_r": sub["entity_r"].values.astype(float) if "entity_r" in sub.columns else 0.0,
    }))

long = pd.concat(frames, ignore_index=True)
long["ecp_sq"] = long["ecp_raw"] ** 2
long["ecp_R"] = long["ecp_raw"] * long["R"]
long["log_R"] = np.log1p(long["R"])
P(f"原始样本: {len(long)}")

# ── R 噪声增强 + entity_r 增强 ──
np.random.seed(42)
N_AUG = 2
R_NOISE_STD = 3.0

# 先计算 task_constant (原始数据 entity_r=0, 所以 task_constant = R - plan_r - calculate_r - local_r)
long["task_constant"] = long["R"] - long["plan_r"] - long["calculate_r"] - long["local_r"]

aug_frames = []
for aug_i in range(N_AUG):
    aug = long.copy()
    noise = np.random.normal(0, R_NOISE_STD, size=len(aug))
    aug["R"] = np.clip(aug["R"].values + noise, 0.01, None)
    for mname in aug["model"].unique():
        mask = aug["model"] == mname
        um = U_MODEL_GLOBAL[mname]
        ecp = _ecp_raw(um, b * aug.loc[mask, "U_ICL"].values,
                        c * aug.loc[mask, "R"].values,
                        d * aug.loc[mask, "R_0"].values)
        aug.loc[mask, "ecp_raw"] = ecp
    aug["ecp_sq"] = aug["ecp_raw"] ** 2
    aug["ecp_R"] = aug["ecp_raw"] * aug["R"]
    aug["log_R"] = np.log1p(aug["R"])
    aug_frames.append(aug)
    P(f"  R噪声增强 {aug_i+1}/{N_AUG}")

# entity_r 增强: 模拟 entity_num=2~8 的情况
N_ENTITY_AUG = 3
for aug_i in range(N_ENTITY_AUG):
    aug = long.copy()
    # 随机 entity_num in [2, 8], entity_r = (entity_num - 1) / 0.1
    entity_nums = np.random.randint(2, 9, size=len(aug))
    aug["entity_r"] = (entity_nums - 1) / 0.1
    aug["R"] = aug["plan_r"] + aug["calculate_r"] + aug["local_r"] + aug["entity_r"] + aug["task_constant"]
    aug["R"] = np.clip(aug["R"].values, 0.01, None)
    for mname in aug["model"].unique():
        mask = aug["model"] == mname
        um = U_MODEL_GLOBAL[mname]
        ecp = _ecp_raw(um, b * aug.loc[mask, "U_ICL"].values,
                        c * aug.loc[mask, "R"].values,
                        d * aug.loc[mask, "R_0"].values)
        aug.loc[mask, "ecp_raw"] = ecp
    aug["ecp_sq"] = aug["ecp_raw"] ** 2
    aug["ecp_R"] = aug["ecp_raw"] * aug["R"]
    aug["log_R"] = np.log1p(aug["R"])
    aug_frames.append(aug)
    P(f"  entity_r增强 {aug_i+1}/{N_ENTITY_AUG}")

combined = pd.concat([long] + aug_frames, ignore_index=True)
combined.drop(columns=["task_constant"], inplace=True, errors="ignore")
P(f"合并样本: {len(combined)}")

# 已经包含非线性特征 (ecp_sq, ecp_R, log_R), 无需 PolynomialFeatures
feat_cols = ["ecp_raw", "ecp_sq", "ecp_R", "R", "log_R", "U_ICL", "U_model", "plan_r", "calculate_r", "local_r", "entity_r"]

X_train = np.nan_to_num(combined[feat_cols].values, nan=0.0, posinf=10.0, neginf=-10.0)
y_train = combined["actual"].values.astype(int)

# ── 训练 Pipeline: Scaler + LogisticRegression ──
P("训练 LogisticRegression 校准模型...")
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(C=0.1, max_iter=300, solver="lbfgs")),
])
pipe.fit(X_train, y_train)
P("训练完成")

# 训练集评估 (原始数据)
X_orig = np.nan_to_num(long[feat_cols].values, nan=0.0, posinf=10.0, neginf=-10.0)
train_pred = pipe.predict_proba(X_orig)[:, 1]
brier = np.mean((train_pred - long["actual"].values)**2)
r_pb, _ = stats.pointbiserialr(long["actual"].values, train_pred)
P(f"\n训练集 (原始): Brier={brier:.4f}  r_pb={r_pb:.4f}")

# Per-model 评估
for mname in sorted(long["model"].unique()):
    mask = long["model"] == mname
    sub_pred = train_pred[mask]
    sub_true = long.loc[mask, "actual"].values
    b_m = np.mean((sub_pred - sub_true)**2)
    r_m, _ = stats.pointbiserialr(sub_true, sub_pred)
    P(f"  {mname:35s}  Brier={b_m:.4f}  r_pb={r_m:.4f}  n={mask.sum()}")

# ── 保存 (保持文件名兼容 api.py) ──
model_path = os.path.join(BASE, "calibration_gb.pkl")
with open(model_path, "wb") as f:
    pickle.dump(pipe, f)

meta = {"features": feat_cols, "type": "LogisticRegression_Unified", "n_samples": len(combined)}
meta_path = os.path.join(BASE, "calibration_gb_meta.json")
with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)

P(f"\n保存到 {model_path}")
P(f"特征: {feat_cols}")
