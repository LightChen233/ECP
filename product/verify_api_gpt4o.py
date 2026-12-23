"""直接调用 API 预测函数，验证 gpt-4o 预测 vs 真实结果的相关性"""
import os, sys
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, BASE)

from api import predict_global, U_MODEL_GLOBAL

# ── 加载真实数据 ──
df = pd.read_csv(os.path.join(ROOT, "experiments/theory_verification/itl_verification/merged_output.csv"))
model_col = "gpt-4o-zero-cot_param.jsonl_C"
mask = df[model_col].notna()
sub = df[mask]
u_icl = sub["U_ICL"].values
R = sub["R"].values
R0 = sub["R_0"].values
y_true = sub[model_col].values.astype(float)
print(f"gpt-4o 样本数: {len(y_true)}")
print(f"gpt-4o U_model (global): {U_MODEL_GLOBAL.get('gpt-4o', 'N/A')}")
print(f"真实准确率: {y_true.mean():.4f}")

# ── API predict_global 预测 ──
y_pred = predict_global("gpt-4o", u_icl, R, R0)
print(f"预测均值: {y_pred.mean():.4f}")

# ── 相关性分析 ──
from scipy import stats

# 1) Point-biserial (二值 vs 连续)
r_pb, p_pb = stats.pointbiserialr(y_true, y_pred)
print(f"\n逐样本 Point-Biserial r = {r_pb:.4f}  (p={p_pb:.2e})")

# 2) 分箱校准
bins_edges = np.arange(0, 1.02, 0.02)
bin_pmeans, bin_accs, bin_ns = [], [], []
for j in range(len(bins_edges)-1):
    m = (y_pred >= bins_edges[j]) & (y_pred < bins_edges[j+1])
    n = m.sum()
    if n < 5: continue
    bin_pmeans.append(y_pred[m].mean())
    bin_accs.append(y_true[m].mean())
    bin_ns.append(n)

bin_pmeans = np.array(bin_pmeans)
bin_accs = np.array(bin_accs)
bin_ns = np.array(bin_ns)

r_bin, p_bin = stats.pearsonr(bin_pmeans, bin_accs)
w = bin_ns / bin_ns.sum()
mae_bin = np.sum(w * np.abs(bin_pmeans - bin_accs))
ss_res = np.sum(w * (bin_accs - bin_pmeans)**2)
ss_tot = np.sum(w * (bin_accs - np.average(bin_accs, weights=bin_ns))**2)
r2_bin = 1 - ss_res / ss_tot

print(f"\n分箱校准 (gpt-4o, {len(bin_pmeans)} bins):")
print(f"  Pearson r = {r_bin:.4f}")
print(f"  R²        = {r2_bin:.6f}")
print(f"  MAE       = {mae_bin:.6f}")

# 3) 校准曲线
print(f"\n{'bin':>12s} {'n':>6s} {'pred':>8s} {'actual':>8s} {'gap':>8s}")
for j in range(len(bin_pmeans)):
    print(f"  [{bins_edges[j]:.2f},{bins_edges[j]+0.02:.2f})  "
          f"{bin_ns[j]:6.0f}  {bin_pmeans[j]:8.4f}  {bin_accs[j]:8.4f}  {bin_pmeans[j]-bin_accs[j]:+8.4f}")
