import numpy as np


def metric(model, x_global, U_hat, dataset, bin_step, min_count):
    """
    返回：overall_weighted_mse, details(list)
    overall 用 sum(n_bin * gap^2) / sum(n_bin)
    """
    tot_w = 0.0
    tot_se = 0.0
    details = []

   
    y01 = dataset["C"]
    U_model_m = U_hat[dataset["model"]]
    U_icl = dataset["U_icl"]
    Ritr_raw = dataset["Ritr_raw"]
    R0_raw = dataset["R0_raw"]
    pmean, acc, n = model(U_model_m, U_icl, Ritr_raw, R0_raw, x_global, y01, bin_step, min_count)
    if len(n) == 0:
        return np.nan, details

    gap = pmean - acc
    se = float(np.sum(n * (gap ** 2)))
    w = float(np.sum(n))

    tot_se += se
    tot_w += w
    mae = float(np.sum(n * np.abs(gap))) / w if w > 0 else np.nan
    r2 = 1.0 - (se / np.sum(n * (acc - np.mean(acc)) ** 2)) if np.sum(n * (acc - np.mean(acc)) ** 2) > 0 else np.nan
    basic_metric = {
        "n_samples": int(len(pmean)),
        "n_bins": int(len(n)),
        "weighted_mse": (se / w) if w > 0 else np.nan,
        "mae": mae,
        "r2": r2
    }
    details.append(basic_metric)
        
    overall = (tot_se / tot_w) if tot_w > 0 else np.nan
    return overall, details