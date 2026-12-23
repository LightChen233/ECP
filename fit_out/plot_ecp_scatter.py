import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

fit_out_dir = "fit_out/"
csv_files = glob.glob(os.path.join(fit_out_dir, "binned_curve_*_C.csv"))

plt.figure(figsize=(8, 8))

# Define an ideal curve for x=y
plt.plot([0, 1], [0, 1], 'r--', label='Ideal (y=x)')

for csv_file in csv_files:
    # Extract model name from the file path
    model_name = os.path.basename(csv_file).replace("binned_curve_", "").replace("_param.jsonl_C.csv", "")
    df = pd.read_csv(csv_file)

    # Check if df has required columns
    if 'acc_bin' in df.columns and 'pmean_bin' in df.columns:
        # Pmean_bin represents the predicted value, acc_bin represents the true accuracy
        # Calculate size based on 'n' column if available for scatter
        sizes = df['n'] if 'n' in df.columns else 20
        plt.scatter(df['pmean_bin'], df['acc_bin'], s=sizes, alpha=0.5, label=model_name)

plt.xlim([0, 1])
plt.ylim([0, 1])
plt.xlabel("Predicted Accuracy (ECP)")
plt.ylabel("True Accuracy")
plt.title("ECP Prediction vs True Accuracy")
plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

save_path = "fit_out/ecp_scatter.png"
plt.savefig(save_path, dpi=300)
print(f"Saved ECP scatter plot to {save_path}")
