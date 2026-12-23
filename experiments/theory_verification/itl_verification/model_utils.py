

import numpy as np
import pandas as pd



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
        acc = float(y[mask].mean())
        pmean_list.append(pmean)
        acc_list.append(acc)
        n_list.append(n)
        left_list.append(edges[k])
        right_list.append(edges[k + 1])

    return (np.array(pmean_list), np.array(acc_list), np.array(n_list),
            np.array(left_list), np.array(right_list))


def p_out_from_scales(U_model_scalar, U_icl, Ritr_raw, R0_raw, x_global, eps=1e-12):
    """
    共享全局参数 x_global = [logb, logc, logd, logs, bias]
    每模型参数: U_model_scalar (>0), 用 exp(logU_m) 保证正值

    方案A：固定 a=1，避免 a 与 U_model 的尺度不确定性
    """
    logb, logc, logd, logs, bias = x_global
    b, c, d, s = np.exp([logb, logc, logd, logs])

    E_model = U_model_scalar
    E_itl = b * U_icl
    Ritr = c * Ritr_raw
    R0 = d * R0_raw

    denom = (Ritr + R0) ** 2 + eps
    P_raw = ((E_model + E_itl) ** 2) * R0 / denom
    # P_prob = sigmoid(s * np.log(P_raw + eps) + bias)
    P_prob = P_raw.copy()
    return P_prob, P_raw

def model(U_model_m, U_icl, Ritr_raw, R0_raw, x_global, y01, bin_step, min_count):
    p_prob, _ = p_out_from_scales(U_model_m, U_icl, Ritr_raw, R0_raw, x_global)

    pmean, acc, n, left_list, right_list = uniform_bin_stats(p_prob, y01, step=bin_step, min_count=min_count)
    return pmean, acc, n

def rand_model(U_model_m, U_icl, Ritr_raw, R0_raw, x_global, y01, bin_step, min_count):
    p_prob, _ = p_out_from_scales(U_model_m, U_icl, Ritr_raw, R0_raw, x_global)

    pmean, acc, n, _, _ = uniform_bin_stats(p_prob, y01, step=bin_step, min_count=min_count)
    pmean = np.random.uniform(0, 1, size=len(pmean))
    return pmean, acc, n