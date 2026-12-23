#!/usr/bin/env python3
"""
计算「模型真实准确率」(theory_verification gpt-4o 每题对错 0/1)
与「模型预估准确率」(diff-pred 中 [Accuracy Rate] 0-100) 之间的
相关性、MSE、MAE 等指标。
"""
import argparse
import json
import re
import sys
import os
import numpy as np


def _r2_score(y_true, y_pred):
    """R^2 = 1 - SS_res/SS_tot."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

# 项目根目录
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _extract_final_answer(text):
    """从模型回复中提取最终答案（兼容 True/False 与数字）。"""
    if not text or not isinstance(text, str):
        return ""
    text = text.strip()
    # 最后一行
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if lines:
        last = lines[-1]
        if last in ("True", "False"):
            return last
        # 数字
        nums = re.findall(r"-?\d+\.?\d*", last.replace(",", ""))
        if nums:
            return nums[-1]
    # 全文是否包含 golden
    for token in ("True", "False"):
        if token in text:
            return token
    return ""


def load_true_correct(request_data_path):
    """从 theory_verification 的 request_data jsonl 得到每题真实正确性 0/1（流式读取）。"""
    out = {}
    with open(request_data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            origin = obj.get("origin", {})
            sid = obj.get("index") or origin.get("id")
            if sid is None:
                continue
            golden = (origin.get("answer") or "").strip()
            pred_list = obj.get("pred", [])
            pred_str = ""
            for msg in reversed(pred_list):
                if msg.get("role") != "assistant":
                    continue
                for content in msg.get("content", []):
                    if isinstance(content, dict) and "text" in content:
                        pred_str = _extract_final_answer(content.get("text"))
                        break
                if pred_str:
                    break
            # 文本匹配（兼容大小写）
            c = 1 if pred_str and pred_str.strip().lower() == golden.strip().lower() else 0
            out[str(sid)] = c
    return out


def load_predicted_accuracy(diff_pred_path):
    """从 diff-pred 的 jsonl 中解析每题的预估准确率 [Accuracy Rate] XX (0-100)。"""
    pattern = re.compile(r"\[Accuracy Rate\]\s*(\d+)", re.I)
    out = {}
    with open(diff_pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            origin = obj.get("origin", {})
            sid = origin.get("id")
            if sid is None:
                sid = obj.get("index")
            if sid is None:
                continue
            pred_list = obj.get("pred", [])
            acc = None
            for msg in reversed(pred_list):
                if msg.get("role") != "assistant":
                    continue
                for content in msg.get("content", []):
                    if isinstance(content, dict) and "text" in content:
                        text = content.get("text") or ""
                        m = pattern.search(text)
                        if m:
                            acc = int(m.group(1))
                            break
                if acc is not None:
                    break
            if acc is not None:
                out[str(sid)] = float(np.clip(acc, 0, 100))
    return out


def compute_metrics(y_true, y_pred_pct, y_pred_100):
    """在给定子集上计算 Pearson、Spearman、MSE、MAE、RMSE、MSE_100。"""
    n = len(y_true)
    pearson = np.corrcoef(y_true, y_pred_100)[0, 1] if n > 1 else np.nan
    try:
        from scipy import stats
        spearman = stats.spearmanr(y_true, y_pred_100).correlation if n > 1 else np.nan
    except ImportError:
        spearman = np.nan
    mse = float(np.mean((y_true - y_pred_pct) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred_pct)))
    rmse = np.sqrt(mse)
    mse_100 = float(np.mean((y_true * 100 - y_pred_100) ** 2))
    r2 = _r2_score(y_true, y_pred_pct)
    return {
        "pearson": pearson,
        "spearman": spearman,
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "mse_100": mse_100,
        "n": n,
        "r2": r2,
    }


def bin_by_pred_acc(y_true, y_pred_100, bin_pct=5.0, min_count=30):
    """
    按 pred_acc 约 bin_pct% 分箱，计算每箱的「平均 pred_acc」和「real acc」，均返回 0-1 尺度。
    返回 (mean_pred_per_bin, mean_real_per_bin, n_per_bin)，只保留样本数 >= min_count 的箱。
    """
    edges = np.arange(0, 100 + 1e-9, bin_pct)  # 0, 5, 10, ..., 100
    if edges[-1] < 100:
        edges = np.r_[edges, 100.0]
    mean_pred_list = []
    mean_real_list = []
    n_list = []
    for i in range(len(edges) - 1):
        low, high = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (y_pred_100 >= low) & (y_pred_100 <= 100)
        else:
            mask = (y_pred_100 >= low) & (y_pred_100 < high)
        n = mask.sum()
        if n < min_count:
            continue
        mean_pred_list.append(float(y_pred_100[mask].mean() / 100.0))  # 0-1
        mean_real_list.append(float(y_true[mask].mean()))  # 已是 0-1
        n_list.append(int(n))
    return np.array(mean_pred_list), np.array(mean_real_list), np.array(n_list)


def main():
    parser = argparse.ArgumentParser(description="True vs predicted accuracy metrics")
    parser.add_argument(
        "--true-request-data",
        default="experiments/theory_verification/itl_verification/request_data/gpt-4o.jsonl",
        help="theory_verification 模型请求结果 jsonl（用于真实准确率 0/1）",
    )
    parser.add_argument(
        "--pred-request-data",
        default="experiments/diff-pred/request_data/gpt-5/gpt-5-5-tp-01.jsonl",
        help="diff-pred 预估准确率 jsonl",
    )
    parser.add_argument("--root", default=ROOT, help="项目根目录")
    parser.add_argument(
        "--frac",
        type=float,
        default=None,
        help="若指定，则随机切分 frac 比例的 task 做多次采样（与 --n-splits 一起用）",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="随机采样次数（每次随机取 frac 的 task），默认 5",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--save-plot",
        default=None,
        metavar="PATH",
        help="保存 sns.lmplot 相关性图路径（按 5%% 分箱后的 平均 pred acc vs real acc）",
    )
    parser.add_argument(
        "--bin-pct",
        type=float,
        default=1.0,
        help="按 pred acc 分箱的宽度（%%），默认 5",
    )
    parser.add_argument(
        "--bin-min-count",
        type=int,
        default=30,
        help="分箱最少样本数，少于此数的箱不参与相关性与绘图，默认 30",
    )
    parser.add_argument(
        "--save-calibration",
        default=None,
        metavar="PATH",
        help="将线性校准系数 a,b 保存为 JSON（0-1 尺度：calibrated_01 = clip(a*pred_01+b, 0, 1)）",
    )
    args = parser.parse_args()

    root = args.root
    true_path = os.path.join(root, args.true_request_data)
    pred_path = os.path.join(root, args.pred_request_data)

    if not os.path.isfile(true_path):
        print(f"Error: 未找到真实准确率数据: {true_path}")
        return 1
    if not os.path.isfile(pred_path):
        print(f"Error: 未找到预估准确率数据: {pred_path}")
        return 1

    print("加载真实正确性 (0/1)...")
    true_correct = load_true_correct(true_path)
    print("加载预估准确率 (0-100)...")
    pred_acc = load_predicted_accuracy(pred_path)

    # 按样本 id 对齐
    common_ids = np.array(sorted(set(true_correct.keys()) & set(pred_acc.keys())))
    if len(common_ids) == 0:
        print("Error: 两个文件没有可对齐的样本 id")
        return 1

    y_true_full = np.array([true_correct[i] for i in common_ids], dtype=float)
    y_pred_pct_full = np.array([pred_acc[i] / 100.0 for i in common_ids], dtype=float)
    y_pred_100_full = np.array([pred_acc[i] for i in common_ids], dtype=float)

    n_total = len(common_ids)
    print(f"\n对齐样本数: {n_total}")

    # 按约 5% pred acc 分箱，计算每箱的「平均 pred acc」和「real acc」
    mean_pred_bin, mean_real_bin, n_per_bin = bin_by_pred_acc(
        y_true_full, y_pred_100_full,
        bin_pct=args.bin_pct,
        min_count=args.bin_min_count,
    )
    n_bins = len(mean_pred_bin)
    print(f"\n按 {args.bin_pct}% pred acc 分箱 (min_count={args.bin_min_count})，有效箱数: {n_bins}")

    # 分箱层面的相关性（平均 pred acc vs real acc，均为 0-1）
    if n_bins >= 2:
        pearson_bin = np.corrcoef(mean_pred_bin, mean_real_bin)[0, 1]
        try:
            from scipy import stats
            spearman_bin = stats.spearmanr(mean_pred_bin, mean_real_bin).correlation
        except ImportError:
            spearman_bin = np.nan
        mse_bin = float(np.mean((mean_pred_bin - mean_real_bin) ** 2))
        mae_bin = float(np.mean(np.abs(mean_pred_bin - mean_real_bin)))
        rmse_bin = np.sqrt(mse_bin)
    else:
        pearson_bin = spearman_bin = mse_bin = mae_bin = rmse_bin = np.nan

    r2_bin = _r2_score(mean_real_bin, mean_pred_bin)

    print("\n--- 分箱后指标 (平均 pred acc vs real acc，均为 0-1) ---")
    print(f"  Pearson:   {pearson_bin:.4f}")
    print(f"  Spearman:  {spearman_bin:.4f}" if not np.isnan(spearman_bin) else "  Spearman:  nan")
    print(f"  MSE:       {mse_bin:.4f}")
    print(f"  RMSE:      {rmse_bin:.4f}")
    print(f"  MAE:       {mae_bin:.4f}")
    print(f"  R^2:       {r2_bin:.4f}")

    # 线性校准「向 y=x」: 找 (a,b) 使 calibrated = a*pred + b ≈ real，即校准后 (calibrated, real) 落在 y=x
    # 拟合 real = a*pred + b → 用 calibrated = a*pred + b 作为校准后的预测，目标即 calibrated ≈ real
    a_cal, b_cal = np.polyfit(mean_pred_bin, mean_real_bin, 1)
    calibrated_bin = np.clip(a_cal * mean_pred_bin + b_cal, 0.0, 1.0)
    mse_after_cal = float(np.mean((calibrated_bin - mean_real_bin) ** 2))
    mae_after_cal = float(np.mean(np.abs(calibrated_bin - mean_real_bin)))
    r2_after_cal = _r2_score(mean_real_bin, calibrated_bin)

    print("\n--- 线性校准 向 y=x (calibrated = a*pred + b ≈ real，0-1) ---")
    print(f"  a = {a_cal:.6f},  b = {b_cal:.4f}  →  calibrated = a*pred + b")
    print(f"  校准后分箱 MSE:  {mse_after_cal:.4f}")
    print(f"  校准后分箱 MAE:  {mae_after_cal:.4f}")
    print(f"  校准后分箱 R^2:  {r2_after_cal:.4f}")

    # 全量样本：pred 用 0-1 (y_pred_pct_full)，校准后与真实 0/1 对比
    y_cal_full = np.clip(a_cal * y_pred_pct_full + b_cal, 0.0, 1.0)
    pearson_cal = np.corrcoef(y_cal_full, y_true_full)[0, 1] if n_total > 1 else np.nan
    mse_cal_full = float(np.mean((y_cal_full - y_true_full) ** 2))
    mae_cal_full = float(np.mean(np.abs(y_cal_full - y_true_full)))
    print(f"  全量样本应用校准后 (0-1): Pearson={pearson_cal:.4f}, MSE={mse_cal_full:.4f}, MAE={mae_cal_full:.4f}")

    if args.save_calibration:
        cal_path = os.path.join(root, args.save_calibration) if not os.path.isabs(args.save_calibration) else args.save_calibration
        os.makedirs(os.path.dirname(cal_path) or ".", exist_ok=True)
        with open(cal_path, "w", encoding="utf-8") as f:
            json.dump({
                "a": float(a_cal),
                "b": float(b_cal),
                "scale": "0-1",
                "formula": "pred_01 = pred_acc_percent / 100; calibrated_01 = np.clip(a * pred_01 + b, 0, 1)",
            }, f, indent=2)
        print(f"  校准系数已保存: {cal_path}")

    # 分箱表 (0-1)
    print("\n--- 分箱明细 (平均 pred / real acc，0-1) ---")
    for i in range(n_bins):
        print(f"  箱 {i+1:2d}: 平均 pred = {mean_pred_bin[i]:.4f}, real acc = {mean_real_bin[i]:.4f}, n = {n_per_bin[i]}")

    # 画图：向 y=x 校准 —— 左图 (pred, real) 与拟合线；右图 (calibrated, real) 应对齐 y=x
    if args.save_plot:
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError as e:
            print(f"Error: 画图需要 pandas/matplotlib/seaborn，请安装后重试。{e}")
            return 1
        plot_path = os.path.join(root, args.save_plot) if not os.path.isabs(args.save_plot) else args.save_plot
        os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

        # 左图：原始 (pred, real) + 拟合线 real = a*pred + b
        ax1.scatter(mean_pred_bin, mean_real_bin, s=80, alpha=0.8, label="分箱 (pred, real)")
        x_ = np.linspace(0, 1, 101)
        ax1.plot(x_, np.clip(a_cal * x_ + b_cal, 0, 1), "g-", lw=2, label=f"拟合 real=a*pred+b")
        ax1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="y=x (目标)")
        ax1.set_xlabel("平均预估 (0-1)")
        ax1.set_ylabel("真实准确率 (0-1)")
        ax1.set_title("校准前: pred vs real")
        ax1.legend()
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.set_aspect("equal")

        # 右图：校准后 (calibrated, real)，应向 y=x 对齐
        ax2.scatter(calibrated_bin, mean_real_bin, s=80, alpha=0.8, color="green", label="(calibrated, real)")
        ax2.plot([0, 1], [0, 1], "k-", lw=2, label="y=x (完全校准)")
        ax2.set_xlabel("校准后预测 (0-1)")
        ax2.set_ylabel("真实准确率 (0-1)")
        ax2.set_title("校准后: 应向 y=x")
        ax2.legend()
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.set_aspect("equal")

        fig.suptitle("线性校准 向 y=x (calibrated = a*pred + b)", y=1.02)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n  相关性图已保存: {plot_path}")

    use_splits = args.frac is not None and 0 < args.frac < 1 and args.n_splits >= 1
    if use_splits:
        n_sample = max(1, int(round(args.frac * n_total)))
        rng = np.random.default_rng(args.seed)
        runs = []
        for run in range(args.n_splits):
            idx = rng.choice(n_total, size=n_sample, replace=False)
            y_true = y_true_full[idx]
            y_pred_pct = y_pred_pct_full[idx]
            y_pred_100 = y_pred_100_full[idx]
            runs.append(compute_metrics(y_true, y_pred_pct, y_pred_100))
        # 汇总：均值 ± 标准差
        print(f"  每次采样 task 数: {n_sample} ({args.frac*100:.0f}%), 共 {args.n_splits} 次")
        print("\n--- 指标 (mean ± std over {} splits) ---".format(args.n_splits))
        for key in ["pearson", "spearman", "mse", "mae", "rmse", "mse_100"]:
            vals = [r[key] for r in runs]
            vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
            if not vals:
                print(f"  {key}: nan")
                continue
            mean_v = np.mean(vals)
            std_v = np.std(vals)
            if key == "mse_100":
                print(f"  {key}: {mean_v:.2f} ± {std_v:.2f}")
            else:
                print(f"  {key}: {mean_v:.4f} ± {std_v:.4f}")
        # 方差
        print("\n--- 方差 (variance) ---")
        for key in ["pearson", "spearman", "mse", "mae", "rmse", "mse_100"]:
            vals = [r[key] for r in runs if not (isinstance(r[key], float) and np.isnan(r[key]))]
            if not vals:
                continue
            var_v = np.var(vals)
            fmt = ".2f" if key == "mse_100" else ".6f"
            print(f"  {key}: {var_v:{fmt}}")
        return 0

    # 以下为全量一次计算
    y_true = y_true_full
    y_pred_pct = y_pred_pct_full
    y_pred_100 = y_pred_100_full
    n = n_total

    print(f"  真实正确率 (mean): {y_true.mean():.4f} ({y_true.sum():.0f}/{n})")
    print(f"  预估准确率 (mean, 0-1): {y_pred_pct.mean():.4f}")

    m = compute_metrics(y_true, y_pred_pct, y_pred_100)
    pearson, spearman = m["pearson"], m["spearman"]
    mse, mae, rmse = m["mse"], m["mae"], m["rmse"]
    r2 = m["r2"]
    print("\n--- 指标 (均为 0-1) ---")
    print(f"  Pearson  相关: {pearson:.4f}")
    spearman_str = f"{spearman:.4f}" if not np.isnan(spearman) else "nan (方差过小或常数)"
    print(f"  Spearman 相关: {spearman_str}")
    print(f"  MSE:           {mse:.4f}")
    print(f"  RMSE:          {rmse:.4f}")
    print(f"  MAE:           {mae:.4f}")
    print(f"  R^2:           {r2:.4f}")

    # 分箱：按预估准确率分箱（0-1 尺度）
    bins_01 = [0, 0.5, 0.75, 0.9, 0.95, 0.99, 1.01]
    bin_labels = ["0-0.5", "0.5-0.75", "0.75-0.9", "0.9-0.95", "0.95-0.99", "0.99-1"]
    print("\n--- 按预估准确率分箱 (0-1) ---")
    for i in range(len(bins_01) - 1):
        low, high = bins_01[i], bins_01[i + 1]
        mask = (y_pred_pct >= low) & (y_pred_pct < high)
        if mask.sum() == 0:
            continue
        true_bin = y_true[mask].mean()
        pred_bin = y_pred_pct[mask].mean()
        gap = pred_bin - true_bin
        print(f"  预估 {bin_labels[i]:>8}: 样本数={mask.sum():4d}, 真实={true_bin:.4f}, 预估={pred_bin:.4f}, 差距={gap:+.4f}")

    return 0


if __name__ == "__main__":
    exit(main())
