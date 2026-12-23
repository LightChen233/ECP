import argparse
import json
import os
import numpy as np
import pandas as pd

from scipy.optimize import least_squares
from tqdm import tqdm
from experiments.theory_verification.itl_verification.dataset_utils import get_dataset_in_domain
from experiments.theory_verification.itl_verification.metric_utils import metric
from experiments.theory_verification.itl_verification.model_utils import model


# ----------------------------
# OOD Optimizer
# ----------------------------
def fit_ood_U_models(
        model_fn,
        ood_dataset,
        x_global,
        bin_step,
        min_count,
        n_models,
        loss="linear",
        f_scale=1.0,
        max_nfev=2000,
        restarts=5,
        seed=42,
        bounds_logU=(-10, 10)):
    """
    固定全局参数 x_global，只优化每个新LLM的 U_model。

    参数:
        model_fn: 模型函数
        ood_dataset: OOD数据集字典
        x_global: 固定的全局参数 [logb, logc, logd, logs, bias]
        bin_step: binning step
        min_count: 最小样本数
        n_models: 模型数量
        loss: 损失函数类型
        f_scale: robust loss scale
        max_nfev: 最大函数评估次数
        restarts: 重启次数
        seed: 随机种子
        bounds_logU: logU的边界

    返回:
        U_hat: 优化后的U_model数组 (长度为n_models)
        result: 优化结果对象
    """
    rng = np.random.default_rng(seed)

    # 初始化 logU (所有模型)
    init_logU = np.zeros(n_models, dtype=float)

    # bounds
    lb = np.full(n_models, bounds_logU[0], dtype=float)
    ub = np.full(n_models, bounds_logU[1], dtype=float)

    def residuals_ood(logU):
        """
        计算OOD数据集上的残差
        """
        U_hat = np.exp(logU)

        y01 = ood_dataset["C"]
        U_model_m = U_hat[ood_dataset["model"]]
        U_icl = ood_dataset["U_icl"]
        Ritr_raw = ood_dataset["Ritr_raw"]
        R0_raw = ood_dataset["R0_raw"]

        pmean, acc, n = model_fn(U_model_m, U_icl, Ritr_raw, R0_raw, x_global, y01, bin_step, min_count)

        if len(n) == 0:
            return np.array([1e3], dtype=float)

        # 加权残差
        res = np.sqrt(n) * (pmean - acc)

        # padding to fixed size for consistency
        if res.shape[0] < 50:
            res = np.pad(res, (0, 50 - res.shape[0]), mode="constant", constant_values=0.0)

        return res

    # 多次重启优化
    best = None
    for r in range(restarts):
        x0 = init_logU.copy()
        if r > 0:
            x0 += rng.normal(0, 0.5, size=n_models)

        res = least_squares(
            residuals_ood,
            x0,
            bounds=(lb, ub),
            method="trf",
            loss=loss,
            f_scale=f_scale,
            max_nfev=max_nfev,
        )

        if best is None or res.cost < best.cost:
            best = res

    U_hat = np.exp(best.x)
    return U_hat, best


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Fit OOD LLM U_model parameters using pre-trained global parameters"
    )

    # 输入输出路径
    parser.add_argument("--csv", default="experiments/theory_verification/itl_verification/merged_output.csv",
                        help="Path to merged CSV data")
    parser.add_argument("--trained_dir", default="results/train_fit_out",
                        help="Directory containing trained global parameters (run_summary.json)")
    parser.add_argument("--outdir", default="results/fit_out",
                        help="Output directory for OOD fitting results")

    # 数据集配置
    parser.add_argument("--task_col", default="task")
    parser.add_argument("--train_frac", type=float, default=0.8)
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--test_frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    # 特征列
    parser.add_argument("--col_u_icl", default="U_ICL")
    parser.add_argument("--col_r0", default="R_0")
    parser.add_argument("--ritr_mode", choices=["single", "sum"], default="single")
    parser.add_argument("--ritr_cols", default="R")

    # 准确率列后缀
    parser.add_argument("--acc_suffix", default="_C")

    # 数据过滤
    parser.add_argument("--min_samples_per_model", type=int, default=10)

    # 优化配置
    parser.add_argument("--loss", default="linear", choices=["linear", "soft_l1", "huber"],
                        help="Loss function for optimization")
    parser.add_argument("--f_scale", type=float, default=1.0,
                        help="f_scale parameter for robust loss")
    parser.add_argument("--ood_restarts", type=int, default=5,
                        help="Number of random restarts for OOD optimization")
    parser.add_argument("--max_nfev", type=int, default=2000,
                        help="Maximum function evaluations per restart")

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.outdir, exist_ok=True)

    # ----------------------------
    # 1. 加载已训练的全局参数
    # ----------------------------
    summary_path = os.path.join(args.trained_dir, "run_summary.json")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"Cannot find {summary_path}. Please run train.py first.")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    # 提取全局参数
    final_fit = summary["final_fit"]
    x_global = np.array([
        final_fit["logb"],
        final_fit["logc"],
        final_fit["logd"],
        final_fit["logs"],
        final_fit["bias"]
    ])

    # 提取最佳超参数
    best_cfg = summary["best_cfg"]
    bin_step = best_cfg["bin_step"]
    min_count = best_cfg["min_count"]

    print("Loaded global parameters from training:")
    print(f"  b (scale_E_itl) = {final_fit['b_scale_E_itl']:.4f}")
    print(f"  c (scale_R_itr) = {final_fit['c_scale_R_itr']:.4f}")
    print(f"  d (scale_R0)    = {final_fit['d_scale_R0']:.4f}")
    print(f"  s (log_slope)   = {final_fit['s_log_slope']:.4f}")
    print(f"  bias            = {final_fit['bias']:.4f}")
    print(f"  bin_step        = {bin_step}")
    print(f"  min_count       = {min_count}")
    print()

    # ----------------------------
    # 2. 加载数据集 (OOD LLM setting)
    # ----------------------------
    (all_acc_cols, train_dataset, valid_dataset, test_dataset) = get_dataset_in_domain(args)
    train_acc_cols = all_acc_cols
    valid_acc_cols = all_acc_cols
    test_acc_cols = all_acc_cols
    print(f"\nDataset loaded (In-Domain setting):")
    print(f"  Total models: {len(all_acc_cols)}")
    print(f"  Train models: {len(train_acc_cols)} - used to fit global params")
    print(f"  Valid models: {len(valid_acc_cols)} - OOD models for U_model tuning")
    print(f"  Test models:  {len(test_acc_cols)} - OOD models for final evaluation")
    print(f"\n  Train samples: {len(train_dataset['C'])}")
    print(f"  Valid samples: {len(valid_dataset['C'])}")
    print(f"  Test samples:  {len(test_dataset['C'])}")
    print()

    # ----------------------------
    # 3. 在 Validation 集上优化 U_model (仅In-Domain模型)
    # ----------------------------
    print("Fitting U_model parameters on validation set (In-Domain models only)...")
    U_hat_valid, fit_result = fit_ood_U_models(
        model_fn=model,
        ood_dataset=valid_dataset,
        x_global=x_global,
        bin_step=bin_step,
        min_count=min_count,
        n_models=len(all_acc_cols),  # 只优化validation集的模型
        loss=args.loss,
        f_scale=args.f_scale,
        max_nfev=args.max_nfev,
        restarts=args.ood_restarts,
        seed=args.seed,
    )

    print(f"Optimization completed:")
    print(f"  Final cost: {fit_result.cost:.6f}")
    print(f"  Success: {fit_result.success}")
    print(f"  Message: {fit_result.message}")
    print()

    # ----------------------------
    # 4. 在 Validation 集上评估
    # ----------------------------
    val_mse, val_details = metric(
        model,
        x_global=x_global,
        U_hat=U_hat_valid,
        dataset=valid_dataset,
        bin_step=bin_step,
        min_count=min_count
    )

    print("Validation set metrics (OOD models):")
    print(f"  Weighted MSE: {val_mse:.6f}")
    if len(val_details) > 0:
        print(f"  MAE:          {val_details[0]['mae']:.6f}")
        print(f"  R²:           {val_details[0]['r2']:.6f}")
    print()

    # ----------------------------
    # 5. 在 Test 集上优化并评估 (In-Domain模型)
    # ----------------------------
    print("Fitting U_model parameters on test set (In-Domain models only)...")
    U_hat_test, test_fit_result = fit_ood_U_models(
        model_fn=model,
        ood_dataset=test_dataset,
        x_global=x_global,
        bin_step=bin_step,
        min_count=min_count,
        n_models=len(all_acc_cols),  # 只优化test集的模型
        loss=args.loss,
        f_scale=args.f_scale,
        max_nfev=args.max_nfev,
        restarts=args.ood_restarts,
        seed=args.seed + 999,  # 不同的seed
    )

    test_mse, test_details = metric(
        model,
        x_global=x_global,
        U_hat=U_hat_test,
        dataset=test_dataset,
        bin_step=bin_step,
        min_count=min_count
    )

    print("Test set metrics (OOD models):")
    print(f"  Weighted MSE: {test_mse:.6f}")
    if len(test_details) > 0:
        print(f"  MAE:          {test_details[0]['mae']:.6f}")
        print(f"  R²:           {test_details[0]['r2']:.6f}")
    print()

    # ----------------------------
    # 6. 保存结果
    # ----------------------------

    # 保存整体摘要
    ood_summary = {
        "config": {
            "trained_dir": args.trained_dir,
            "csv": args.csv,
            "loss": args.loss,
            "f_scale": args.f_scale,
            "ood_restarts": args.ood_restarts,
            "max_nfev": args.max_nfev,
            "seed": args.seed,
            "train_frac": args.train_frac,
            "val_frac": args.val_frac,
            "test_frac": args.test_frac,
        },
        "model_split": {
            "total_models": len(all_acc_cols),
            "train_models": len(train_acc_cols),
            "valid_models": len(valid_acc_cols),
            "test_models": len(test_acc_cols),
            "train_model_names": train_acc_cols,
            "valid_model_names": valid_acc_cols,
            "test_model_names": test_acc_cols,
        },
        "global_params": {
            "logb": float(x_global[0]),
            "logc": float(x_global[1]),
            "logd": float(x_global[2]),
            "logs": float(x_global[3]),
            "bias": float(x_global[4]),
            "b_scale_E_itl": float(final_fit['b_scale_E_itl']),
            "c_scale_R_itr": float(final_fit['c_scale_R_itr']),
            "d_scale_R0": float(final_fit['d_scale_R0']),
            "s_log_slope": float(final_fit['s_log_slope']),
        },
        "hyperparams": {
            "bin_step": bin_step,
            "min_count": min_count,
        },
        "optimization_valid": {
            "cost": float(fit_result.cost),
            "success": bool(fit_result.success),
            "nfev": int(fit_result.nfev),
        },
        "optimization_test": {
            "cost": float(test_fit_result.cost),
            "success": bool(test_fit_result.success),
            "nfev": int(test_fit_result.nfev),
        },
        "validation": {
            "weighted_mse": float(val_mse) if np.isfinite(val_mse) else None,
            "mae": val_details[0]["mae"] if len(val_details) > 0 else None,
            "r2": val_details[0]["r2"] if len(val_details) > 0 else None,
            "n_samples": len(valid_dataset["C"]),
            "n_models": len(valid_acc_cols),
        },
        "test": {
            "weighted_mse": float(test_mse) if np.isfinite(test_mse) else None,
            "mae": test_details[0]["mae"] if len(test_details) > 0 else None,
            "r2": test_details[0]["r2"] if len(test_details) > 0 else None,
            "n_samples": len(test_dataset["C"]),
            "n_models": len(test_acc_cols),
        }
    }

    summary_out_path = os.path.join(args.outdir, "ood_summary.json")
    with open(summary_out_path, "w", encoding="utf-8") as f:
        json.dump(ood_summary, f, ensure_ascii=False, indent=2)

    # 保存每个模型的 U_model (分别保存 valid 和 test)
    u_model_valid_rows = []
    for m, col in enumerate(valid_acc_cols):
        u_model_valid_rows.append({
            "model_idx": m,
            "model_acc_col": col,
            "split": "valid",
            "U_model": float(U_hat_valid[m]),
        })

    u_model_test_rows = []
    for m, col in enumerate(test_acc_cols):
        u_model_test_rows.append({
            "model_idx": m,
            "model_acc_col": col,
            "split": "test",
            "U_model": float(U_hat_test[m]),
        })

    u_model_rows = u_model_valid_rows + u_model_test_rows
    u_model_path = os.path.join(args.outdir, "U_model_by_model.csv")
    pd.DataFrame(u_model_rows).to_csv(u_model_path, index=False)

    print("=" * 60)
    print("In-Domain Fitting completed successfully!")
    print(f"Results saved to: {args.outdir}")
    print(f"  - Summary: {summary_out_path}")
    print(f"  - U_model per model: {u_model_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
