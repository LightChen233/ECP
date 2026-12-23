import os
import glob
import pandas as pd
import numpy as np

def main():
    fit_out_dir = "."
    files = glob.glob(os.path.join(fit_out_dir, "binned_curve_*_C.csv"))

    # 过滤出 ECP 模型，排除 baseline
    ecp_files = [f for f in files if 'mlp' not in f and 'random' not in f and 'overall' not in f]

    all_data = []
    for f in ecp_files:
        df = pd.read_csv(f)
        all_data.append(df)

    combined = pd.concat(all_data)

    # 根据区间计算加权平均
    def weighted_avg(group, col, weight_col='n'):
        return np.average(group[col], weights=group[weight_col])

    agg_df = []
    for (left, right), group in combined.groupby(['bin_left', 'bin_right']):
        n_total = group['n'].sum()
        pmean = weighted_avg(group, 'pmean_bin')
        acc = weighted_avg(group, 'acc_bin')
        agg_df.append({
            'bin_left': left,
            'bin_right': right,
            'n': n_total,
            'pmean_bin': pmean,
            'acc_bin': acc,
            'gap': pmean - acc
        })

    agg_df = pd.DataFrame(agg_df).sort_values('bin_left')
    out_path = os.path.join(fit_out_dir, "binned_curve_ecp_overall_C.csv")
    agg_df.to_csv(out_path, index=False)
    print(f"Aggregated {len(ecp_files)} ECP models into {out_path}")

if __name__ == "__main__":
    main()
