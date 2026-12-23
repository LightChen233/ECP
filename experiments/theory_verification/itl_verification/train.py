import argparse
import itertools
import json
import os
import re
import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut
from tqdm import tqdm
from experiments.theory_verification.itl_verification.dataset_utils import get_dataset
from experiments.theory_verification.itl_verification.metric_utils import metric
from experiments.theory_verification.itl_verification.model_utils import model
from experiments.theory_verification.itl_verification.optimizer_utils import fit_global_params


# ----------------------------
# Utils
# ----------------------------
def sigmoid(z):
    z = np.clip(z, -60, 60)
    return 1.0 / (1.0 + np.exp(-z))



# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", default="experiments/theory_verification/itl_verification/merged_output.csv")
    parser.add_argument("--outdir", default="results/train_fit_out")

    # split
    parser.add_argument("--task_col", default="task")
    parser.add_argument("--train_frac", type=float, default=0.8)
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--test_frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    # features
    parser.add_argument("--col_u_icl", default="U_ICL")
    parser.add_argument("--col_r0", default="R_0")
    parser.add_argument("--ritr_mode", choices=["single", "sum"], default="single")
    parser.add_argument("--ritr_cols", default="R")

    # acc cols
    parser.add_argument("--acc_suffix", default="_C")

    # data filtering
    parser.add_argument("--min_samples_per_model", type=int, default=10)

    # tuning grid (comma-separated)
    parser.add_argument("--loss_grid", default="linear,soft_l1,huber")
    parser.add_argument("--f_scale_grid", default="0.5,1.0,2.0")
    parser.add_argument("--bin_step_grid", default="0.02")
    parser.add_argument("--min_count_grid", default="5")

    # optimization budget
    parser.add_argument("--tune_restarts", type=int, default=3)
    parser.add_argument("--max_nfev", type=int, default=4000)

    # output
    parser.add_argument("--write_test_curves", action="store_true")

    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    
    
    acc_cols, train_dataset, valid_dataset, test_dataset = get_dataset(args)
    # init logU = 0 for all models
    init_logU = np.zeros(len(acc_cols), dtype=float)

    # grid parse
    loss_list = [s.strip() for s in args.loss_grid.split(",") if s.strip()]
    f_scale_list = [float(s) for s in args.f_scale_grid.split(",") if s.strip()]
    bin_step_list = [float(s) for s in args.bin_step_grid.split(",") if s.strip()]
    min_count_list = [int(s) for s in args.min_count_grid.split(",") if s.strip()]

    grid = list(itertools.product(loss_list, f_scale_list, bin_step_list, min_count_list))
    if len(grid) == 0:
        raise ValueError("Empty hyperparameter grid.")

    # --- Tune on val ---
    tune_rows = []
    best_cfg = None
    best_val = None
    best_fit = None

    for gi, (loss, f_scale, bin_step, min_count) in enumerate(tqdm(grid, desc="tuning_grid")):
        res, xg, Uh = fit_global_params(
            model=model,
            train_dataset=train_dataset,
            acc_cols=acc_cols,
            bin_step=bin_step, min_count=min_count,
            loss=loss, f_scale=f_scale,
            max_nfev=args.max_nfev,
            restarts=args.tune_restarts,
            seed=args.seed + 10007 * gi,
            init_logU=init_logU,
        )

        # val metric: 只在“val里有足够样本”的模型上算（也避免 val 太稀的模型影响）
        val_mse, _ = metric(
            model,
            x_global=xg, U_hat=Uh,
            dataset=valid_dataset,
            bin_step=bin_step, min_count=min_count
        )

        row = {
            "loss": loss,
            "f_scale": f_scale,
            "bin_step": bin_step,
            "min_count": min_count,
            "val_weighted_mse": float(val_mse) if np.isfinite(val_mse) else np.nan,
            "train_cost": float(res.cost),
            "n_train_models": int(len(train_dataset["model"])),
            "n_val_models_scored": int(len(valid_dataset["model"])),
        }
        print(row)
        tune_rows.append(row)

        if np.isfinite(val_mse) and (best_val is None or val_mse < best_val):
            best_val = val_mse
            best_cfg = (loss, f_scale, bin_step, min_count)
            best_fit = (res, xg, Uh)

    tune_df = pd.DataFrame(tune_rows).sort_values(["val_weighted_mse", "train_cost"], ascending=[True, True])
    tune_path = os.path.join(args.outdir, "tuning_results.csv")
    tune_df.to_csv(tune_path, index=False)

    if best_cfg is None:
        raise ValueError("No valid hyperparameter config produced finite val score.")

    best_loss, best_f_scale, best_bin_step, best_min_count = best_cfg
    

    # --- Test evaluation ---
    test_mse, test_details = metric(
            model,
            x_global=xg, U_hat=Uh,
            dataset=test_dataset,
            bin_step=best_bin_step, min_count=best_min_count
        )
    
    # save summary
    logb, logc, logd, logs, bias = best_fit[1]
    b, c, d, s = np.exp([logb, logc, logd, logs])

    summary = {
        "best_cfg": {
            "loss": best_loss,
            "f_scale": best_f_scale,
            "bin_step": best_bin_step,
            "min_count": best_min_count,
        },
        "final_fit": {
            "cost": float(best_fit[0].cost),
            "logb": float(logb),
            "logc": float(logc),
            "logd": float(logd),
            "logs": float(logs),
            "bias": float(bias),
            "b_scale_E_itl": float(b),
            "c_scale_R_itr": float(c),
            "d_scale_R0": float(d),
            "s_log_slope": float(s),
        },
        "test": {
            "weighted_binned_mse": float(test_mse) if np.isfinite(test_mse) else None,
            "n_models_scored": int(len(test_dataset)),
            "mae": test_details[0]["mae"] if len(test_details) > 0 else None,
            "r2": test_details[0]["r2"] if len(test_details) > 0 else None,
        }
    }

    with open(os.path.join(args.outdir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # save per-model U
    # rows = []
    # for m, col in enumerate(acc_cols):
    #     rows.append({
    #         "model_acc_col": col,
    #         "U_model": float(best_fit[1][m]),
    #     })
    # pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "U_model_by_model.csv"), index=False)

    # save test per-model metrics
    # pd.DataFrame(test_details).to_csv(os.path.join(args.outdir, "test_metrics_by_model.csv"), index=False)

    # optional: write test binned curves per model
    # if args.write_test_curves:
    #     for m in test_dataset:
    #         md = test_model_data[m]
    #         mask = md["mask"]
    #         y01 = md["y01"][mask]
    #         U_model_m = float(best_fit[1][m])
    #         U_icl = md["U_icl"][mask]
    #         Ritr_raw = md["Ritr_raw"][mask]
    #         R0_raw = md["R0_raw"][mask]
    #         p_prob, _ =model(U_model_m, U_icl, Ritr_raw, R0_raw, x_global, y01, mask, best_bin_step, best_min_count)
    #         pmean, acc, n, left, right = uniform_bin_stats(
    #             p_prob, y01, step=best_bin_step, min_count=best_min_count
    #         )

            

    print("Done.")
    print("Tuning results:", tune_path)
    print("Best cfg:", best_cfg, "best val mse:", best_val)
    print("Test weighted binned mse:", test_mse)
    print("Test mae:", test_details[0]["mae"] if len(test_details) > 0 else None)
    print("Test r2:", test_details[0]["r2"] if len(test_details) > 0 else None)
    print("Wrote:", args.outdir)


if __name__ == "__main__":
    main()
