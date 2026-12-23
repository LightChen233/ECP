import numpy as np
import pandas as pd
from scipy.optimize import least_squares

df = pd.read_csv("experiments/theory-verification/itl-verification/merged_output.csv")

# ---- 你需要确认：每个模型对应哪个 Acc 列（以 _C 结尾）----
acc_cols = [c for c in df.columns if c.endswith("_C")]

U_model = df["U_Model"].to_numpy(dtype=float)
U_icl   = df["U_ICL"].to_numpy(dtype=float)
R0_raw  = df["R_0"].to_numpy(dtype=float)
Ritr_raw = df["R"].to_numpy(dtype=float)  # 或者 plan_r+calculate_r+local_r 等

def p_out(params, U_model, U_icl, Ritr_raw, R0_raw):
    # 用 log 参数保证系数为正：a=exp(x0) ...
    x0, x1, x2, x3 = params
    a, b, c, d = np.exp([x0, x1, x2, x3])
    E_model = a * U_model
    E_itl   = b * U_icl
    Ritr    = c * Ritr_raw
    R0      = d * R0_raw
    return ((E_model + E_itl)**2 * R0) / ((Ritr + R0)**2 + 1e-12)
def residuals(x):
        return p_out(x, U_model, U_icl, Ritr_raw, R0_raw) - y

def bin_stats(p, y, step=0.02, min_count=5):
    # bins: [0,1] 等宽；与 uniform 策略一致（n_bins = 1/step）[web:21]
    edges = np.linspace(0.0, 1.0, int(1/step) + 1)
    idx = np.digitize(p, edges, right=True) - 1
    idx = np.clip(idx, 0, len(edges)-2)

    acc_list, pmean_list, w_list = [], [], []
    for k in range(len(edges)-1):
        mask = (idx == k)
        n = mask.sum()
        if n < min_count:   # 小 bin 可直接跳过或降权 [web:27]
            continue
        acc_k = y[mask].mean()
        pmean_k = p[mask].mean()
        acc_list.append(acc_k)
        pmean_list.append(pmean_k)
        w_list.append(n)
    return np.array(pmean_list), np.array(acc_list), np.array(w_list)

results = []
for col in acc_cols:
    y = df[col].to_numpy(dtype=float)

    

    x_init = np.log([1.0, 1.0, 1.0, 1.0])  # 初值
    res = least_squares(residuals, x_init)  # 如需 bounds，可在此加 bounds=(lo, hi)

    a, b, c, d = np.exp(res.x)
    yhat = p_out(res.x, U_model, U_icl, Ritr_raw, R0_raw)
    mse = np.mean((yhat - y)**2)

    results.append({
        "model_acc_col": col,
        "a_scale_E_model": a,
        "b_scale_E_itl": b,
        "c_scale_R_itr": c,
        "d_scale_R0": d,
        "mse": mse
    })

out = pd.DataFrame(results).sort_values("mse")
out.to_csv("fit_scales_by_model.csv", index=False)
print(out.head(10))
