"""验证 product API 的预测精度，对比 ood_summary.json 报告的指标"""
import os, json, sys
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)

# ── 加载数据 ──
df = pd.read_csv(os.path.join(ROOT, "experiments/theory_verification/itl_verification/merged_output.csv"))
with open(os.path.join(BASE, "ood_summary.json")) as f:
    ood = json.load(f)

gp = ood["global_params"]
b, c, d = gp["b_scale_E_itl"], gp["c_scale_R_itr"], gp["d_scale_R0"]

# U_model (test split)
u_df = pd.read_csv(os.path.join(BASE, "U_model_by_model.csv"))
u_test = {}
for _, r in u_df.iterrows():
    if r["split"] == "test":
        u_test[r["model_acc_col"]] = float(r["U_model"])

# 模型列
model_cols = [c for c in df.columns if c.endswith("_param.jsonl_C")]
print(f"数据行数: {len(df)}, 模型数: {len(model_cols)}")
print(f"Global params: b={b:.4f}, c={c:.4f}, d={d:.4f}\n")

# ── ECP 公式 ──
def ecp_predict(u_model, u_icl, R, R0, eps=1e-12):
    E_model = u_model
    E_itl = b * np.asarray(u_icl)
    Ritr_s = c * np.asarray(R)
    R0_s = d * np.asarray(R0)
    denom = (Ritr_s + R0_s) ** 2 + eps
    P = ((E_model + E_itl) ** 2) * R0_s / denom
    return np.clip(P, 0.0, 1.0)

# ── 逐模型验证 ──
all_pred, all_true = [], []
for mcol in model_cols:
    if mcol not in u_test:
        print(f"  跳过 {mcol} (无 test U_model)")
        continue
    um = u_test[mcol]
    mask = df[mcol].notna()
    sub = df[mask]
    pred = ecp_predict(um, sub["U_ICL"].values, sub["R"].values, sub["R_0"].values)
    true = sub[mcol].values.astype(float)
    mae = np.mean(np.abs(pred - true))
    clean = mcol.replace("-zero-cot_param.jsonl_C", "")
    print(f"  {clean:30s}  U_model={um:.4f}  n={len(sub):6d}  MAE={mae:.4f}")
    all_pred.append(pred)
    all_true.append(true)

all_pred = np.concatenate(all_pred)
all_true = np.concatenate(all_true)

# ── 总体指标 ──
mae = np.mean(np.abs(all_pred - all_true))
ss_res = np.sum((all_true - all_pred) ** 2)
ss_tot = np.sum((all_true - np.mean(all_true)) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"\n{'='*60}")
print(f"总样本数 (raw): {len(all_pred)}")
print(f"Raw MAE:  {mae:.6f}  (二值预测, 预期较大)")
print(f"Raw R²:   {r2:.6f}  (二值预测, 预期较低)")

# ── 分箱校准指标 (和报告值对比) ──
bins_edges = np.arange(0, 1.02, 0.02)
bin_pmeans, bin_accs, bin_ns = [], [], []
for i in range(len(bins_edges)-1):
    mask = (all_pred >= bins_edges[i]) & (all_pred < bins_edges[i+1])
    n = mask.sum()
    if n < 5:
        continue
    bin_pmeans.append(all_pred[mask].mean())
    bin_accs.append(all_true[mask].mean())
    bin_ns.append(n)

bin_pmeans = np.array(bin_pmeans)
bin_accs = np.array(bin_accs)
bin_ns = np.array(bin_ns)

# weighted MAE
w = bin_ns / bin_ns.sum()
binned_mae = np.sum(w * np.abs(bin_pmeans - bin_accs))
# weighted R²
binned_ss_res = np.sum(w * (bin_accs - bin_pmeans) ** 2)
binned_ss_tot = np.sum(w * (bin_accs - np.average(bin_accs, weights=bin_ns)) ** 2)
binned_r2 = 1 - binned_ss_res / binned_ss_tot

print(f"\n分箱校准指标 (bin=0.02, n_bins={len(bin_pmeans)}):")
print(f"Binned MAE:  {binned_mae:.6f}  (报告值: {ood['test']['mae']:.6f})")
print(f"Binned R²:   {binned_r2:.6f}  (报告值: {ood['test']['r2']:.6f})")
print(f"{'='*60}")

# ── 分箱校准 (和 binned_curve 对比) ──
print(f"\n分箱校准曲线 (bin_size=0.02):")
print(f"{'bin':>10s} {'n':>6s} {'pred_mean':>10s} {'true_mean':>10s} {'gap':>8s}")
bins = np.arange(0, 1.02, 0.02)
for i in range(len(bins)-1):
    mask = (all_pred >= bins[i]) & (all_pred < bins[i+1])
    n = mask.sum()
    if n < 5:
        continue
    pm = all_pred[mask].mean()
    am = all_true[mask].mean()
    print(f"  [{bins[i]:.2f},{bins[i+1]:.2f})  {n:6d}  {pm:10.4f}  {am:10.4f}  {pm-am:+8.4f}")
