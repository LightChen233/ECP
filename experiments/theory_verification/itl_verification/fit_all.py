import argparse
import os
import re
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from tqdm import tqdm
import yaml


# ----------------------------
# Utils
# ----------------------------
def sigmoid(z):
    z = np.clip(z, -60, 60)
    return 1.0 / (1.0 + np.exp(-z))


def find_acc_cols(df, suffix="_C"):
    return [c for c in df.columns if isinstance(c, str) and c.endswith(suffix)]


def compute_Ritr_raw(df, mode, cols):
    if mode == "single":
        return df[cols[0]].astype(float).to_numpy()
    if mode == "sum":
        return df[cols].astype(float).sum(axis=1).to_numpy()
    raise ValueError(f"Unknown R_ITR mode: {mode}")


def p_out_from_scales(U_model_scalar, U_icl, Ritr_raw, R0_raw, x_global, eps=1e-12):
    """
    共享全局参数 x_global:
      x_global = [logb, logc, logd, logs, bias]
    每模型参数:
      U_model_scalar (>0), 用 exp(logU_m) 保证正值

    计算：
      E_model = U_model_scalar            # 方案A：固定 a=1，避免 (a, U_model) 不可辨识
      E_itl   = b * U_icl
      Ritr    = c * Ritr_raw
      R0      = d * R0_raw

      P_raw  = ((E_model + E_itl)^2) * R0 / (Ritr + R0)^2
      P_prob = sigmoid(s * log(P_raw + eps) + bias)
    """
    logb, logc, logd, logs, bias = x_global
    b, c, d, s = np.exp([logb, logc, logd, logs])

    E_model = U_model_scalar
    E_itl   = b * U_icl
    Ritr    = c * Ritr_raw
    R0      = d * R0_raw

    denom = (Ritr + R0) ** 2 + eps
    P_raw = ((E_model + E_itl) ** 2) * R0 / denom

    P_prob = sigmoid(s * np.log(P_raw + eps) + bias)
    return P_prob, P_raw


def uniform_bin_stats(p_prob, y01, step=0.02, min_count=5):
    """
    等宽 bins: [0,1] 按 step 切分；返回非空且样本数>=min_count 的 bins。
    输出：pmean_k, acc_k, n_k, left_k, right_k
    """
    p = np.asarray(p_prob, dtype=float)
    y = np.asarray(y01, dtype=float)

    n_bins = int(round(1.0 / step))
    edges = np.linspace(0.0, 1.0, n_bins + 1)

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


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="experiments/theory-verification/itl-verification/merged_output.csv",
                        help="Input table csv path")
    parser.add_argument("--outdir", default="results/fit_out_global", help="Output directory")

    # 特征列名
    parser.add_argument("--col_u_icl", default="U_ICL")
    parser.add_argument("--col_r0", default="R_0")

    # R_ITR 的构造方式
    parser.add_argument("--ritr_mode", choices=["single", "sum"], default="single")
    parser.add_argument("--ritr_cols", default="R",
                        help="Comma-separated columns for R_ITR_raw. "
                             "If ritr_mode=single, only the first is used. "
                             "If ritr_mode=sum, sum all listed cols.")

    # 分箱与过滤
    parser.add_argument("--bin_step", type=float, default=0.02)
    parser.add_argument("--min_count", type=int, default=5)
    parser.add_argument("--min_samples_per_model", type=int, default=10)

    # 拟合超参
    parser.add_argument("--loss", default="linear",
                        choices=["linear", "soft_l1", "huber", "cauchy", "arctan"])
    parser.add_argument("--f_scale", type=float, default=1.0)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--max_nfev", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)

    # 初始化 U_model 的 yaml（可选）
    parser.add_argument("--model_u_yaml", default="config/model_config.yaml",
                        help="YAML path containing per-model initial guess for U_model. "
                             "If missing or key not found, init uses 1.0.")

    # 从 acc 列名解析 yaml key（可按你的命名规则改）
    parser.add_argument("--yaml_key_split", default="-zero-cot_param.jsonl",
                        help="Split token to map acc column -> yaml key prefix. "
                             "Example: col = 'gpt-xxx-zero-cot_param.jsonl_C' -> key 'gpt-xxx'.")

    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # 读取 yaml（可选）
    yaml_config = {}
    if args.model_u_yaml and os.path.exists(args.model_u_yaml):
        with open(args.model_u_yaml, "r", encoding="utf8") as f:
            yaml_config = yaml.load(f, Loader=yaml.FullLoader) or {}

    df = pd.read_csv(args.csv)

    acc_cols = find_acc_cols(df, suffix="_C")
    if len(acc_cols) == 0:
        raise ValueError("No acc columns found (ending with _C).")

    # 检查必需列
    need_cols = [args.col_u_icl, args.col_r0] + args.ritr_cols.split(",")
    for c in need_cols:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    U_icl   = df[args.col_u_icl].astype(float).to_numpy()
    R0_raw  = df[args.col_r0].astype(float).to_numpy()
    Ritr_raw = compute_Ritr_raw(df, args.ritr_mode, args.ritr_cols.split(","))

    base_mask = np.isfinite(U_icl) & np.isfinite(R0_raw) & np.isfinite(Ritr_raw)

    # 准备每个模型的数据（y01 + mask）
    model_data = []
    for col in acc_cols:
        y = df[col].to_numpy()
        if y.dtype == bool:
            y01 = y.astype(float)
        else:
            y_num = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy()
            y01 = (y_num > 0.5).astype(float)

        mask = base_mask & np.isfinite(y01)
        n = int(mask.sum())
        if n < args.min_samples_per_model:
            model_data.append(None)
            continue

        model_data.append({"col": col, "mask": mask, "y01": y01})

    valid_models = [i for i, md in enumerate(model_data) if md is not None]
    if len(valid_models) == 0:
        raise ValueError("No models have enough valid samples to fit.")

    M = len(acc_cols)

    # 残差函数（联合拟合）
    def residuals_all(x):
        # x = [logb, logc, logd, logs, bias, logU_0..logU_{M-1}]
        x_global = x[:5]
        logU = x[5:]
        res_all = []

        for m in valid_models:
            md = model_data[m]
            mask = md["mask"]
            y01 = md["y01"][mask]

            U_model_m = float(np.exp(logU[m]))
            p_prob, _ = p_out_from_scales(U_model_m, U_icl[mask], Ritr_raw[mask], R0_raw[mask], x_global)

            pmean, acc, n, _, _ = uniform_bin_stats(
                p_prob, y01, step=args.bin_step, min_count=args.min_count
            )
            if len(n) == 0:
                res_all.append(np.array([1e3], dtype=float))
                continue

            res_all.append(np.sqrt(n) * (pmean - acc))

        if len(res_all) == 0:
            return np.array([1e3], dtype=float)
        return np.concatenate(res_all)

    # 初值
    rng = np.random.default_rng(args.seed)
    x0 = np.zeros(5 + M, dtype=float)  # 全局参数 5 个 + 每模型 logU

    # 用 yaml 初始化每模型 U_model（仅做初值）
    for m, col in enumerate(acc_cols):
        key = col
        if args.yaml_key_split and args.yaml_key_split in col:
            key = col.split(args.yaml_key_split)[0]
        init_u = yaml_config.get(key, 1.0)
        try:
            init_u = float(init_u)
        except Exception:
            init_u = 1.0
        init_u = max(init_u, 1e-6)
        x0[5 + m] = np.log(init_u)

    # 多次随机重启，取最优
    best = None
    for r in tqdm(range(args.restarts), desc="global_restarts"):
        x0r = x0.copy()
        x0r[:5] += rng.normal(0, 0.5, size=5)          # 全局参数扰动
        x0r[5:] += rng.normal(0, 0.5, size=M)          # 每模型 logU 扰动

        res = least_squares(
            residuals_all,
            x0r,
            method="trf",
            loss=args.loss,
            f_scale=args.f_scale,
            max_nfev=args.max_nfev,
        )
        if best is None or res.cost < best.cost:
            best = res

    x_hat = best.x
    x_global_hat = x_hat[:5]
    logU_hat = x_hat[5:]
    U_hat = np.exp(logU_hat)

    # 写全局参数
    logb, logc, logd, logs, bias = x_global_hat
    b, c, d, s = np.exp([logb, logc, logd, logs])

    global_out = pd.DataFrame([{
        "logb": float(logb), "logc": float(logc), "logd": float(logd), "logs": float(logs), "bias": float(bias),
        "b_scale_E_itl": float(b),
        "c_scale_R_itr": float(c),
        "d_scale_R0": float(d),
        "s_log_slope": float(s),
        "cost": float(best.cost),
        "n_models_used": int(len(valid_models)),
    }])
    global_path = os.path.join(args.outdir, "fit_params_global.csv")
    global_out.to_csv(global_path, index=False)

    # 写每模型参数（包含共享参数 + U_model）
    rows = []
    for m, col in enumerate(acc_cols):
        md = model_data[m]
        if md is None:
            rows.append({
                "model_acc_col": col,
                "used_in_fit": False,
                "n_samples_used": 0,
                "U_model": float(U_hat[m]),
                "b_scale_E_itl": float(b),
                "c_scale_R_itr": float(c),
                "d_scale_R0": float(d),
                "s_log_slope": float(s),
                "bias": float(bias),
                "cost_global": float(best.cost),
            })
            continue

        mask = md["mask"]
        y01 = md["y01"][mask]
        U_model_m = float(U_hat[m])

        p_prob, _ = p_out_from_scales(U_model_m, U_icl[mask], Ritr_raw[mask], R0_raw[mask], x_global_hat)
        pmean, acc, n, left, right = uniform_bin_stats(p_prob, y01, step=args.bin_step, min_count=args.min_count)
        mse = float(np.mean((pmean - acc) ** 2)) if len(n) else float("nan")

        rows.append({
            "model_acc_col": col,
            "used_in_fit": True,
            "n_samples_used": int(mask.sum()),
            "U_model": float(U_model_m),
            "b_scale_E_itl": float(b),
            "c_scale_R_itr": float(c),
            "d_scale_R0": float(d),
            "s_log_slope": float(s),
            "bias": float(bias),
            "mse_bins": mse,
            "cost_global": float(best.cost),
        })

        # 写分箱曲线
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

    per_model_out = pd.DataFrame(rows).sort_values(
        ["used_in_fit", "n_samples_used"], ascending=[False, False]
    )
    per_model_path = os.path.join(args.outdir, "fit_params_by_model.csv")
    per_model_out.to_csv(per_model_path, index=False)

    print(f"Done. Wrote:\n  {global_path}\n  {per_model_path}")
    print(global_out.to_string(index=False))
    print(per_model_out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
