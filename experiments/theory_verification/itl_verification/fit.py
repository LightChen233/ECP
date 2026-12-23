import argparse
import os
import re
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from tqdm import tqdm
import yaml

yaml_config = yaml.load(open("config/model_config.yaml", "r", encoding="utf8"), Loader=yaml.FullLoader)
# ----------------------------
# Utils
# ----------------------------
def sigmoid(z):
    z = np.clip(z, -60, 60)
    return 1.0 / (1.0 + np.exp(-z))

def find_acc_cols(df, suffix="_C"):
    cols = [c for c in df.columns if isinstance(c, str) and c.endswith(suffix)]
    # 过滤掉明显不是 acc 的列名（可按需扩展）
    # 例如你表里可能有 "xxx_param.jsonl_C" 这种也确实是 acc，就不过滤
    return cols

def compute_Ritr_raw(df, mode, cols):
    """
    mode:
      - "single": 用 cols[0] 作为 R_ITR_raw
      - "sum":   用 cols 列求和作为 R_ITR_raw
    """
    if mode == "single":
        return df[cols[0]].astype(float).to_numpy()
    if mode == "sum":
        return df[cols].astype(float).sum(axis=1).to_numpy()
    raise ValueError(f"Unknown R_ITR mode: {mode}")

def p_out_from_scales(U_model, U_icl, Ritr_raw, R0_raw, x, eps=1e-12):
    """
    x 参数向量（每个模型单独拟合）：
      x[0:4]  -> log(a), log(b), log(c), log(d)  （保证 a,b,c,d > 0）
      x[4:6]  -> log(s), bias                    （把 P_out_raw 映射到 (0,1)）
    映射方式：
      P_raw = (( (a U_model + b U_icl)^2 * (d R0) ) / ( (c Ritr + d R0)^2 ))
      P_prob = sigmoid( s * log(P_raw + eps) + bias )
    """
    loga, logb, logc, logd, logs, bias = x
    a, b, c, d, s = np.exp([loga, logb, logc, logd, logs])

    E_model = a * U_model
    E_itl   = b * U_icl
    Ritr    = c * Ritr_raw
    R0      = d * R0_raw

    denom = (Ritr + R0) ** 2 + eps
    P_raw = ((E_model + E_itl) ** 2) * R0 / denom

    # 将非负的 P_raw 平滑映射到 (0,1)，便于按 0.02 做概率分箱
    # P_prob = sigmoid(s * np.log(P_raw + eps) + bias)
    P_prob = P_raw.copy()
    return P_prob, P_raw

def uniform_bin_stats(p_prob, y01, step=0.02, min_count=5):
    """
    等宽 bins: [0,1] 按 step 切分；返回非空且样本数>=min_count 的 bins。
    输出：
      pmean_k, acc_k, n_k, left_k, right_k
    """
    p = np.asarray(p_prob, dtype=float)
    y = np.asarray(y01, dtype=float)

    n_bins = int(round(1.0 / step))
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    # digitize: bin index in [0, n_bins-1]
    idx = np.digitize(p, edges, right=True) - 1
    idx = np.clip(idx, 0, n_bins - 1)

    pmean_list, acc_list, n_list, left_list, right_list = [], [], [], [], []
    for k in range(n_bins):
        mask = (idx == k)
        n = int(mask.sum())
        if n < min_count:
            continue
        pmean = float(p[mask].mean())
        acc   = float(y[mask].mean())
        pmean_list.append(pmean)
        acc_list.append(acc)
        n_list.append(n)
        left_list.append(edges[k])
        right_list.append(edges[k + 1])

    return (np.array(pmean_list), np.array(acc_list), np.array(n_list),
            np.array(left_list), np.array(right_list))

def fit_one_model(U_model, U_icl, Ritr_raw, R0_raw, y01,
                  step=0.02, min_count=5,
                  n_restarts=5, loss="linear", f_scale=1.0, max_nfev=2000,
                  seed=0):
    rng = np.random.default_rng(seed)

    def residuals(x):
        p_prob, _ = p_out_from_scales(U_model, U_icl, Ritr_raw, R0_raw, x)
        pmean, acc, n, _, _ = uniform_bin_stats(p_prob, y01, step=step, min_count=min_count)
        if len(n) == 0:
            # 没有任何可用 bin：返回一个大残差，逼迫优化离开当前解
            return np.array([1e3], dtype=float)
        # 加权：sqrt(n_k) * (pmean_k - acc_k)
        return np.sqrt(n) * (pmean - acc)

    # 多次随机初始化，避免局部最优
    best = None
    for r in tqdm(range(n_restarts)):
        # x = [loga, logb, logc, logd, logs, bias]
        # 给一个稳定的初值：a,b,c,d,s 约在 exp(0)=1 附近，bias 让 sigmoid 不饱和
        x0 = np.array([0, 0, 0, 0, 0, 0.0], dtype=float)
        x0[:5] += rng.normal(0, 0.5, size=5)
        x0[5]  += rng.normal(0, 0.5)

        res = least_squares(
            residuals, x0,
            method="trf",
            loss=loss,
            f_scale=f_scale,
            max_nfev=max_nfev,
        )

        if best is None or res.cost < best.cost:
            best = res

    return best

# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="experiments/theory-verification/itl-verification/merged_output.csv", help="Input table csv path")
    parser.add_argument("--outdir", default="results/fit_out", help="Output directory")

    # 公式字段映射（按需改）
    parser.add_argument("--col_u_model", default="U_Model")
    parser.add_argument("--col_u_icl", default="U_ICL")
    parser.add_argument("--col_r0", default="R_0")

    # R_ITR 的构造方式（二选一）
    parser.add_argument("--ritr_mode", choices=["single", "sum"], default="single")
    parser.add_argument("--ritr_cols", default="R",
                        help="Comma-separated columns for R_ITR_raw. "
                             "If ritr_mode=single, only the first is used. "
                             "If ritr_mode=sum, sum all listed cols. "
                             "Example: plan_r,calculate_r,local_r")

    # 分箱与过滤
    parser.add_argument("--bin_step", type=float, default=0.02)
    parser.add_argument("--min_count", type=int, default=5)

    # 拟合超参
    parser.add_argument("--loss", default="linear", choices=["linear", "soft_l1", "huber", "cauchy", "arctan"])
    parser.add_argument("--f_scale", type=float, default=1.0)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--max_nfev", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.csv)

    # 找到所有模型 acc 列
    acc_cols = find_acc_cols(df, suffix="_C")
    if len(acc_cols) == 0:
        raise ValueError("No acc columns found (ending with _C).")

    # 准备公共特征列
    need_cols = [args.col_u_model, args.col_u_icl, args.col_r0] + args.ritr_cols.split(",")
    for c in need_cols:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")
    
    
    U_icl   = df[args.col_u_icl].astype(float).to_numpy()
    R0_raw  = df[args.col_r0].astype(float).to_numpy()
    Ritr_raw = compute_Ritr_raw(df, args.ritr_mode, args.ritr_cols.split(","))

    # 只保留特征为有限值的样本
    

    rows = []
    for j, col in enumerate(tqdm(acc_cols)):
        U_model = np.array([yaml_config[col.split("-zero-cot_param.jsonl")[0]] for _ in range(len(df))]).astype(float)  # 假设 yaml_config 里存了每个模型对应的 U_Model 值
        base_mask = np.isfinite(U_model) & np.isfinite(U_icl) & np.isfinite(R0_raw) & np.isfinite(Ritr_raw)
        y = df[col].to_numpy()

        # y 需要是 0/1；这里允许是 bool 或 0/1 或 [0,1] 浮点（会阈值化）
        if y.dtype == bool:
            y01 = y.astype(float)
        else:
            y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy()
            # 如果是连续分数，可以自行改阈值；默认 >0.5 视为正确
            y01 = (y > 0.5).astype(float)

        mask = base_mask & np.isfinite(y01)
        if mask.sum() < 10:
            # 太少就跳过，避免拟合不稳定
            continue

        res = fit_one_model(
            U_model[mask], U_icl[mask], Ritr_raw[mask], R0_raw[mask], y01[mask],
            step=args.bin_step, min_count=args.min_count,
            n_restarts=args.restarts, loss=args.loss, f_scale=args.f_scale, max_nfev=args.max_nfev,
            seed=args.seed + j * 997
        )

        # 解码参数
        loga, logb, logc, logd, logs, bias = res.x
        a, b, c, d, s = np.exp([loga, logb, logc, logd, logs])

        # 输出拟合后的分箱曲线
        p_prob, p_raw = p_out_from_scales(U_model[mask], U_icl[mask], Ritr_raw[mask], R0_raw[mask], res.x)
        pmean, acc, n, left, right = uniform_bin_stats(p_prob, y01[mask], step=args.bin_step, min_count=args.min_count)

        curve = pd.DataFrame({
            "bin_left": left,
            "bin_right": right,
            "n": n,
            "acc_bin": acc,
            "pmean_bin": pmean,
            "gap": pmean - acc,
        })
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", col)
        curve.to_csv(os.path.join(args.outdir, f"binned_curve_{safe_name}.csv"), index=False)
        mse = np.mean((pmean - acc) ** 2)
        rows.append({
            "model_acc_col": col,
            "n_samples_used": int(mask.sum()),
            "a_scale_E_model": float(a),
            "b_scale_E_itl": float(b),
            "c_scale_R_itr": float(c),
            "d_scale_R0": float(d),
            "mse": float(mse),
            "s_log_slope": float(s),
            "bias": float(bias),
            "cost": float(res.cost),
            # "success": bool(res.success),
            # "status": int(res.status),
            # "message": str(res.message),
            # "nfev": int(res.nfev),
            
        })

    out = pd.DataFrame(rows).sort_values(["cost", "n_samples_used"], ascending=[True, False])
    out_path = os.path.join(args.outdir, "fit_params_by_model.csv")
    out.to_csv(out_path, index=False)

    print(f"Done. Wrote: {out_path}")
    print(out.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
