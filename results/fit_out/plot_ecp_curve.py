import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

fit_out_dir = "fit_out/"
csv_files = glob.glob(os.path.join(fit_out_dir, "binned_curve_*_C.csv"))

plt.figure(figsize=(10, 8))

# Define an ideal curve for x=y
plt.plot([0, 1], [0, 1], 'r--', label='Ideal (y=x)', linewidth=2)

# Select a colormap
colors = plt.cm.tab10(np.linspace(0, 1, len(csv_files)))

for idx, csv_file in enumerate(csv_files):
    # Extract model name from the file path
    model_name = os.path.basename(csv_file).replace("binned_curve_", "").replace("_param.jsonl_C.csv", "").replace("-zero-cot", "")
    df = pd.read_csv(csv_file)

    # Check if df has required columns
    if 'acc_bin' in df.columns and 'pmean_bin' in df.columns:
        # pmean_bin: 预测值, acc_bin: 真实准确率
        # 为了画曲线，先按照预测值排序
        df = df.sort_values(by='pmean_bin')

        # 散点图，散点大小正比于 n
        sizes = df['n'] / df['n'].max() * 200 + 20 if 'n' in df.columns else 50
        plt.scatter(df['pmean_bin'], df['acc_bin'], s=sizes, alpha=0.3, color=colors[idx])

        # 连线
        plt.plot(df['pmean_bin'], df['acc_bin'], label=model_name, color=colors[idx], linewidth=1.5, marker='o', markersize=3)

plt.xlim([0, 1.05])
plt.ylim([0, 1.05])
plt.xlabel("Predicted Accuracy (ECP)", fontsize=12)
plt.ylabel("True Accuracy", fontsize=12)
plt.title("ECP Prediction vs True Accuracy (Binned Curve)", fontsize=14)
plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

save_path = "fit_out/ecp_curve.svg"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
save_path_png = "fit_out/ecp_curve.png"
plt.savefig(save_path_png, dpi=300, bbox_inches='tight')
print(f"Saved ECP curve plots to {save_path} and {save_path_png}")
