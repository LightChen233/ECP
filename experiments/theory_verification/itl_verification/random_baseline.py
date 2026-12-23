import argparse
import json
import os
import numpy as np
import pandas as pd
from experiments.theory_verification.itl_verification.dataset_utils import get_dataset_ood_llm
from experiments.theory_verification.itl_verification.model_utils import uniform_bin_stats

def calculate_metrics(pmean, acc, n):
    if len(n) == 0:
        return np.nan, np.nan, np.nan

    gap = pmean - acc
    se = float(np.sum(n * (gap ** 2)))
    w = float(np.sum(n))

    mse = se / w if w > 0 else np.nan
    mae = float(np.sum(n * np.abs(gap))) / w if w > 0 else np.nan

    # R2 calculation
    mean_acc = np.mean(acc)
    total_ss = np.sum(n * (acc - mean_acc) ** 2)
    r2 = 1.0 - (se / total_ss) if total_ss > 0 else np.nan

    return mse, mae, r2

def main():
    parser = argparse.ArgumentParser(
        description="Calculate random baseline metrics (MSE, MAE, R2)"
    )

    # Input paths
    parser.add_argument("--csv", default="experiments/theory_verification/itl_verification/merged_output.csv",
                        help="Path to merged CSV data")
    parser.add_argument("--outdir", default="results/baseline_out",
                        help="Output directory for baseline results")
    parser.add_argument("--trained_dir", default="results/train_fit_out",
                        help="Directory containing trained global parameters (to get bin_step/min_count)")

    # Dataset configuration
    parser.add_argument("--task_col", default="task")
    parser.add_argument("--train_frac", type=float, default=0.6)
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--test_frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    # Feature columns
    parser.add_argument("--col_u_icl", default="U_ICL")
    parser.add_argument("--col_r0", default="R_0")
    parser.add_argument("--ritr_mode", choices=["single", "sum"], default="single")
    parser.add_argument("--ritr_cols", default="R")
    parser.add_argument("--acc_suffix", default="_C")

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load hyperparameters from trained_dir if available
    bin_step = 0.05
    min_count = 5
    summary_path = os.path.join(args.trained_dir, "run_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        bin_step = summary["best_cfg"]["bin_step"]
        min_count = summary["best_cfg"]["min_count"]
        print(f"Loaded hyperparameters: bin_step={bin_step}, min_count={min_count}")
    else:
        print(f"Warning: {summary_path} not found. Using default bin_step=0.05, min_count=5")

    # Load dataset
    (all_acc_cols, train_acc_cols, valid_acc_cols, test_acc_cols,
     train_dataset, valid_dataset, test_dataset) = get_dataset_ood_llm(args)

    rng = np.random.default_rng(args.seed)

    results = {}

    for split_name, dataset in [("valid", valid_dataset), ("test", test_dataset)]:
        if len(dataset["C"]) == 0:
            print(f"Skipping {split_name} (empty)")
            continue

        # Generate random predictions
        y01 = dataset["C"]
        p_random = rng.uniform(0, 1, size=len(y01))

        # Binning
        pmean, acc_binned, n, _, _ = uniform_bin_stats(p_random, y01, step=bin_step, min_count=min_count)

        # Metrics
        mse, mae, r2 = calculate_metrics(pmean, acc_binned, n)

        results[split_name] = {
            "weighted_mse": mse,
            "mae": mae,
            "r2": r2,
            "n_samples": len(y01),
            "n_bins": len(n)
        }

        print(f"\nRandom Baseline - {split_name.capitalize()} set:")
        print(f"  Weighted MSE: {mse:.6f}")
        print(f"  MAE:          {mae:.6f}")
        print(f"  R²:           {r2:.6f}")
        print(f"  Samples:      {len(y01)}")

    # Save results
    output_path = os.path.join(args.outdir, "random_baseline_summary.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    main()
