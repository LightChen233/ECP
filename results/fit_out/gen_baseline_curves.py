import os
import sys
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
PAPER_ROOT = os.path.dirname(os.path.dirname(ROOT))
# 确保能够导入上层模块
sys.path.append(PAPER_ROOT)

from experiments.theory_verification.itl_verification.model_utils import uniform_bin_stats
from experiments.theory_verification.itl_verification.baseline_regression import (
    load_question_texts, find_acc_cols, build_flat_dataset, split_by_source,
    build_bert_features, build_length_features, load_bert_embeddings, train_mlp, predict_mlp
)

def save_binned_curve(y_pred, y_true, save_path, bin_step=0.02, min_count=5):
    y_pred = np.clip(y_pred, 0.0, 1.0)
    pmean, acc, n, left, right = uniform_bin_stats(y_pred, y_true, step=bin_step, min_count=min_count)

    if len(n) == 0:
        print(f"Skipping {save_path} (no valid bins)")
        return

    df = pd.DataFrame({
        'bin_left': left,
        'bin_right': right,
        'n': n,
        'acc_bin': acc,
        'pmean_bin': pmean,
        'gap': pmean - acc
    })
    df.to_csv(save_path, index=False)
    print(f"Saved {save_path}")

def main():
    seed = 42
    print("Loading data...")
    csv_path = os.path.join(PAPER_ROOT, "experiments/theory_verification/itl_verification/merged_output.csv")
    jsonl_path = os.path.join(PAPER_ROOT, "data/cleaned_all_data.jsonl")

    df = pd.read_csv(csv_path)
    id2text = load_question_texts(jsonl_path)
    acc_cols = find_acc_cols(df.columns, suffix="_C")
    model_dict = {col: i for i, col in enumerate(sorted(acc_cols))}
    n_models = len(acc_cols)

    flat_df = build_flat_dataset(df, id2text, acc_cols, model_dict, text_len_mode="word", group_size=2)

    emb_cache = os.path.join(PAPER_ROOT, "experiments/theory_verification/itl_verification/cache/bert_embeddings.jsonl")
    id2emb = load_bert_embeddings(emb_cache)

    train_df, val_df, test_df = split_by_source(flat_df, 0.8, 0.1, seed)

    y_train = train_df["C"].values
    y_test = test_df["C"].values

    # 1. Length + MLP
    print("Training Length + MLP...")
    X_train_len = build_length_features(train_df, n_models)
    X_test_len = build_length_features(test_df, n_models)
    len_mlp, len_scaler = train_mlp(X_train_len, y_train, seed=seed)
    pred_test_len = predict_mlp(len_mlp, len_scaler, X_test_len)
    save_binned_curve(pred_test_len, y_test, os.path.join(ROOT, "binned_curve_length_mlp_C.csv"))

    # 2. BERT + MLP
    print("Training BERT + MLP...")
    X_train_bert = build_bert_features(train_df, id2emb, n_models)
    X_test_bert = build_bert_features(test_df, id2emb, n_models)
    bert_mlp, bert_scaler = train_mlp(
        X_train_bert, y_train,
        hidden=(512, 256, 128),
        max_iter=500,
        seed=seed,
    )
    pred_test_bert = predict_mlp(bert_mlp, bert_scaler, X_test_bert)
    save_binned_curve(pred_test_bert, y_test, os.path.join(ROOT, "binned_curve_bert_mlp_C.csv"))

    # 3. Random Baseline
    print("Generating Random Baseline...")
    # Generate random predictions uniformly distributed between 0 and 1
    np.random.seed(seed)
    pred_test_random = np.random.rand(len(y_test))
    save_binned_curve(pred_test_random, y_test, os.path.join(ROOT, "binned_curve_random_C.csv"))

if __name__ == "__main__":
    main()
