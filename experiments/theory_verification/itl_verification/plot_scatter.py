import argparse
import os
import random
import json
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from experiments.theory_verification.itl_verification.model_utils import uniform_bin_stats
from experiments.theory_verification.itl_verification.baseline_regression import (
    load_question_texts, find_acc_cols, build_flat_dataset, split_by_source,
    build_bert_features, load_bert_embeddings, train_mlp, predict_mlp
)

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def plot_scatter(y_pred, y_true, title, save_path, bin_step=0.02, min_count=5):
    y_pred = np.clip(y_pred, 0.0, 1.0)
    pmean, acc, n, _, _ = uniform_bin_stats(y_pred, y_true, step=bin_step, min_count=min_count)

    if len(n) == 0:
        print(f"Skipping plot for {title} (no valid bins)")
        return

    plt.figure(figsize=(6, 6))

    # Scatter points with sizes proportional to number of samples in bin
    scatter = plt.scatter(pmean, acc, s=n, alpha=0.6, edgecolors='none', color='blue')

    # Ideal line (x=y)
    plt.plot([0, 1], [0, 1], 'r--', label='Ideal (y=x)')

    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.xlabel("Predicted Accuracy (BERT + MLP)")
    plt.ylabel("True Accuracy")
    plt.title(title)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved scatter plot to {save_path}")

def main():
    # Only run one seed to generate the plot
    seed = 42

    csv_path = os.path.join(ROOT, "experiments/theory_verification/itl_verification/merged_output.csv")
    jsonl_path = os.path.join(ROOT, "data/cleaned_all_data.jsonl")

    df = pd.read_csv(csv_path)
    id2text = load_question_texts(jsonl_path)
    acc_cols = find_acc_cols(df.columns, suffix="_C")
    model_dict = {col: i for i, col in enumerate(sorted(acc_cols))}
    n_models = len(acc_cols)

    flat_df = build_flat_dataset(df, id2text, acc_cols, model_dict, text_len_mode="word", group_size=2)

    emb_cache = os.path.join(ROOT, "experiments/theory_verification/itl_verification/cache/bert_embeddings.jsonl")
    id2emb = load_bert_embeddings(emb_cache)

    train_df, val_df, test_df = split_by_source(flat_df, 0.8, 0.1, seed)

    y_train = train_df["C"].values
    y_test = test_df["C"].values

    X_train_bert = build_bert_features(train_df, id2emb, n_models)
    X_test_bert = build_bert_features(test_df, id2emb, n_models)

    print("Training BERT + MLP...")
    bert_mlp, bert_scaler = train_mlp(
        X_train_bert, y_train,
        hidden=(512, 256, 128),
        max_iter=500,
        seed=seed,
    )

    print("Predicting on Test set...")
    pred_test = predict_mlp(bert_mlp, bert_scaler, X_test_bert)

    outdir = os.path.join(ROOT, "experiments/theory_verification/itl_verification/baseline_out")
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, "bert_mlp_scatter.png")

    plot_scatter(pred_test, y_test, "BERT + MLP Prediction vs True Accuracy", out_path)

if __name__ == "__main__":
    main()
