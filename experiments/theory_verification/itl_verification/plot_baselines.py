import json
import matplotlib.pyplot as plt
import numpy as np

with open("experiments/theory_verification/itl_verification/baseline_out/baseline_summary.json", "r") as f:
    data = json.load(f)

# Extract testing set metrics
metrics = ['mse', 'mae', 'r2']
models = ['len_mlp_test', 'len_xgb_test', 'bert_mlp_test']
model_names = ['Length + MLP', 'Length + XGBoost', 'BERT + MLP']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, metric in enumerate(metrics):
    means = [data[model][f"{metric}_mean"] for model in models]
    stds = [data[model][f"{metric}_std"] for model in models]

    axes[i].bar(model_names, means, yerr=stds, capsize=5, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.7)
    axes[i].set_title(f"Test {metric.upper()}")
    axes[i].set_ylabel(metric.upper())

plt.tight_layout()
plt.savefig("experiments/theory_verification/itl_verification/baseline_out/baseline_bar_chart.png")
print("Saved baseline_bar_chart.png")
