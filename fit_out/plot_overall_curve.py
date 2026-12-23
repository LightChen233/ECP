import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

fit_out_dir = "."
csv_files = glob.glob(os.path.join(fit_out_dir, "binned_curve_*_C.csv"))

plt.figure(figsize=(10, 8))

# Define an ideal curve for x=y
plt.plot([0, 1], [0, 1], 'r--', label='Ideal (y=x)', linewidth=2, zorder=10)

# 定义曲线样式
styles = {
    'ecp_overall': {'color': 'blue', 'label': 'ECP (Overall)', 'linestyle': '-', 'marker': 'o', 'alpha': 0.8},
    'bert_mlp': {'color': 'orange', 'label': 'BERT + MLP', 'linestyle': '-.', 'marker': 'x', 'alpha': 0.6},
    'length_mlp': {'color': 'purple', 'label': 'Length + MLP', 'linestyle': ':', 'marker': 's', 'alpha': 0.6},
    'random': {'color': 'grey', 'label': 'Random Baseline', 'linestyle': '--', 'marker': 'v', 'alpha': 0.5},
}

for csv_file in csv_files:
    basename = os.path.basename(csv_file)

    # 我们现在只需要包含 overall 和 baseline 的，忽略其他零散模型
    model_key = None
    if 'ecp_overall' in basename:
        model_key = 'ecp_overall'
    elif 'bert_mlp' in basename:
        model_key = 'bert_mlp'
    elif 'length_mlp' in basename:
        model_key = 'length_mlp'
    elif 'random' in basename:
        model_key = 'random'

    if model_key:
        df = pd.read_csv(csv_file)
        if 'acc_bin' in df.columns and 'pmean_bin' in df.columns:
            df = df.sort_values(by='pmean_bin')
            # 缩放点的尺寸
            sizes = df['n'] / df['n'].max() * 200 + 30 if 'n' in df.columns else 60
            style = styles[model_key]

            plt.scatter(df['pmean_bin'], df['acc_bin'], s=sizes, alpha=style['alpha'], color=style['color'], marker=style['marker'])
            plt.plot(df['pmean_bin'], df['acc_bin'], label=style['label'],
                     color=style['color'], linestyle=style['linestyle'], linewidth=2.5 if model_key == 'ecp_overall' else 2.0,
                     marker=style['marker'], markersize=5)


plt.xlim([0, 1.05])
plt.ylim([0, 1.05])
plt.xlabel("Predicted Accuracy", fontsize=14)
plt.ylabel("True Accuracy", fontsize=14)
plt.title("Prediction vs True Accuracy", fontsize=16)
plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0., fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

save_path = "overall_curve.svg"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
save_path_png = "overall_curve.png"
plt.savefig(save_path_png, dpi=300, bbox_inches='tight')
print(f"Saved aggregated curve plots to {save_path} and {save_path_png}")
