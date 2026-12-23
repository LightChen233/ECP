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

# 挑选出特定的模型以及 baselines
# 定义需要单独用特别颜色和线型的
baseline_styles = {
    'bert_mlp': {'color': 'orange', 'label': 'BERT + MLP', 'linestyle': '-.', 'marker': 'x'},
    'length_mlp': {'color': 'purple', 'label': 'Length + MLP', 'linestyle': ':', 'marker': 's'},
    'random': {'color': 'grey', 'label': 'Random Baseline', 'linestyle': '-', 'marker': 'v'},
}

# 过滤出真正的 ECP 预测的模型
ecp_models = []
for f in csv_files:
    basename = os.path.basename(f)
    if 'bert_mlp' not in basename and 'length_mlp' not in basename and 'random' not in basename:
        ecp_models.append(f)

colors = plt.cm.tab10(np.linspace(0, 1, len(ecp_models)))

# Plot ECP Models
for idx, csv_file in enumerate(ecp_models):
    model_name = os.path.basename(csv_file).replace("binned_curve_", "").replace("_param.jsonl_C.csv", "").replace("-zero-cot", "")
    df = pd.read_csv(csv_file)

    if 'acc_bin' in df.columns and 'pmean_bin' in df.columns:
        df = df.sort_values(by='pmean_bin')
        sizes = df['n'] / df['n'].max() * 200 + 20 if 'n' in df.columns else 50
        plt.scatter(df['pmean_bin'], df['acc_bin'], s=sizes, alpha=0.3, color=colors[idx], edgecolors='none')
        plt.plot(df['pmean_bin'], df['acc_bin'], label=f"ECP: {model_name}", color=colors[idx], linewidth=1.5, marker='o', markersize=3)

# Plot Baselines
for csv_file in csv_files:
    basename = os.path.basename(csv_file)
    model_key = None
    for k in baseline_styles.keys():
        if k in basename:
            model_key = k
            break

    if model_key:
        df = pd.read_csv(csv_file)
        if 'acc_bin' in df.columns and 'pmean_bin' in df.columns:
            df = df.sort_values(by='pmean_bin')
            sizes = df['n'] / df['n'].max() * 200 + 20 if 'n' in df.columns else 50
            style = baseline_styles[model_key]

            plt.scatter(df['pmean_bin'], df['acc_bin'], s=sizes, alpha=0.4, color=style['color'], marker=style['marker'])
            plt.plot(df['pmean_bin'], df['acc_bin'], label=style['label'],
                     color=style['color'], linestyle=style['linestyle'], linewidth=2.0, marker=style['marker'], markersize=5)


plt.xlim([0, 1.05])
plt.ylim([0, 1.05])
plt.xlabel("Predicted Accuracy", fontsize=12)
plt.ylabel("True Accuracy", fontsize=12)
plt.title("Prediction vs True Accuracy (Including Baselines)", fontsize=14)
plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

save_path = "all_curve.svg"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
save_path_png = "all_curve.png"
plt.savefig(save_path_png, dpi=300, bbox_inches='tight')
print(f"Saved all curve plots to {save_path} and {save_path_png}")