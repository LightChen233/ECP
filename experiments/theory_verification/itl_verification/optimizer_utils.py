import numpy as np
from scipy.optimize import least_squares


def fit_global_params(
        model,
        train_dataset,
        acc_cols,
        bin_step,
        min_count,
        loss, f_scale, max_nfev, restarts, seed,
        init_logU=None,
        bounds_global=(-10, 10), bounds_logU=(-10, 10), bounds_bias=(-10, 10)):
    """
    拟合 x = [logb,logc,logd,logs,bias, logU_0..logU_{M-1}]
    仅对 train_valid_models 产生残差；其余模型的 logU 用 bounds 固定在 init 值（避免漂移）。
    """
    rng = np.random.default_rng(seed)
    M = len(acc_cols)

    if init_logU is None:
        init_logU = np.zeros(M, dtype=float)

    x0 = np.zeros(5 + M, dtype=float)
    x0[5:] = init_logU

    # bounds
    lb = np.full_like(x0, -np.inf, dtype=float)
    ub = np.full_like(x0, +np.inf, dtype=float)

    lb[:4] = bounds_global[0]
    ub[:4] = bounds_global[1]
    lb[4] = bounds_bias[0]
    ub[4] = bounds_bias[1]

    lb[5:] = bounds_logU[0]
    ub[5:] = bounds_logU[1]


    def residuals_all(x):
        x_global = x[:5]
        logU = x[5:]
        res_all = []

        y01 = train_dataset["C"]

        U_model_m = np.exp(logU[train_dataset["model"]])
        U_icl = train_dataset["U_icl"]
        Ritr_raw = train_dataset["Ritr_raw"]
        R0_raw = train_dataset["R0_raw"]
        pmean, acc, n = model(U_model_m, U_icl, Ritr_raw, R0_raw, x_global, y01, bin_step, min_count)
        if len(n) == 0:
            return np.array([1e3], dtype=float)
            

        res_all.append(np.sqrt(n) * (pmean - acc))

        if len(res_all) == 0:
            return np.array([1e3], dtype=float)
        for i in range(len(res_all)):
            if res_all[i].shape[0] != 50:
                res_all[i] = np.pad(res_all[i], (0, 50 - res_all[i].shape[0]), mode="constant", constant_values=0.0)
        return np.concatenate(res_all)

    best = None
    for r in range(restarts):
        x0r = x0.copy()
        x0r[:5] += rng.normal(0, 0.5, size=5)
        x0r[5:] += rng.normal(0, 0.5, size=M)
        # 只扰动参与训练的模型 logU
        res = least_squares(
            residuals_all,
            x0r,
            method="trf",
            loss=loss,
            f_scale=f_scale,
            max_nfev=max_nfev,
        )
        if best is None or res.cost < best.cost:
            best = res

    x_hat = best.x
    x_global_hat = x_hat[:5]
    U_hat = np.exp(x_hat[5:])
    return best, x_global_hat, U_hat
