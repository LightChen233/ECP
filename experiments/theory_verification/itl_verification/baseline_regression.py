"""
Regression baselines for predicting LLM correctness:
  1. Input-length  + MLP
  2. Input-length  + XGBoost
  3. BERT-embedding + MLP

Uses the same source-level train/valid/test split and binning-based
evaluation (weighted MSE, MAE, R²) as the theory-verification pipeline.
"""

import argparse
import json
import os
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from experiments.theory_verification.itl_verification.model_utils import uniform_bin_stats

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


# ──────────────────────────────────────────────
# Data helpers
# ──────────────────────────────────────────────
def load_question_texts(jsonl_path):
    """Load {id: question_text} from the raw data JSONL."""
    id2text = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qid = obj.get("id")
            text = obj.get("question", "")
            if qid is not None:
                id2text[str(qid)] = str(text)
    return id2text


def find_acc_cols(columns, suffix="_C"):
    return [c for c in columns if isinstance(c, str) and c.endswith(suffix)]


def build_flat_dataset(df, id2text, acc_cols, model_dict, text_len_mode="word", group_size=10):
    """
    Expand the wide CSV into (task, model) rows with columns:
        index, source, model, C, text_len, question_text
    """
    rows = []
    for _, row in df.iterrows():
        idx = str(row["index"])
        source = row["source"]
        text = id2text.get(idx, "")
        if text_len_mode == "word":
            text_len = len(text.split())
        elif text_len_mode == "char":
            text_len = len(text)
        else:
            raise ValueError(f"Invalid text_len_mode: {text_len_mode}")
        
        p_val = row["P"]
        for col in acc_cols:
            c_val = row[col]
            if pd.isna(c_val):
                continue
            rows.append({
                "index": idx,
                "source": source,
                "model": model_dict[col],
                "C": float(c_val),
                "text_len": int(text_len // group_size) * group_size,
                "P": float(p_val),
                "question_text": text,
            })
    # 按照text_len group by and calculate the mean of C with same source and model
    output_rows = {}
    for row in rows:
        if str(row["text_len"])+"_"+str(row["model"])+"_"+str(row["source"]) not in output_rows:

            output_rows[str(row["text_len"])+"_"+str(row["model"])+"_"+str(row["source"])] = {
                "source": row["source"],
                "model": row["model"],
                "P": row["P"],
                "question_text": row["question_text"],
                "index": row["index"],
                "C": [row["C"]],
                "text_len": row["text_len"],
            }
        else:
            output_rows[str(row["text_len"])+"_"+str(row["model"])+"_"+str(row["source"])]["C"].append(row["C"])
    final_rows = []
    for key, row in output_rows.items():
        if len(row["C"]) > 10:
            row["C"] = np.mean(row["C"])
            final_rows.append(row)
    final_rows = pd.DataFrame(final_rows)
    return final_rows

def split_by_source(flat_df, train_frac, val_frac, seed):
    """Split data by source (task category)."""
    rng = random.Random(seed)
    sources = sorted(flat_df["source"].unique())
    rng.shuffle(sources)
    n = len(sources)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_src = set(sources[:n_train])
    val_src = set(sources[n_train : n_train + n_val])
    test_src = set(sources[n_train + n_val :])

    train_df = flat_df[flat_df["source"].isin(train_src)].reset_index(drop=True)
    val_df = flat_df[flat_df["source"].isin(val_src)].reset_index(drop=True)
    test_df = flat_df[flat_df["source"].isin(test_src)].reset_index(drop=True)
    return train_df, val_df, test_df


# ──────────────────────────────────────────────
# Evaluation (same binning logic as theory model)
# ──────────────────────────────────────────────
def evaluate_binned(y_pred, y_true, bin_step=0.02, min_count=5):
    """Compute weighted MSE, MAE, R² on binned predictions."""
    y_pred = np.clip(y_pred, 0.0, 1.0)
    pmean, acc, n, _, _ = uniform_bin_stats(y_pred, y_true, step=bin_step, min_count=min_count)
    if len(n) == 0:
        return {"mse": np.nan, "mae": np.nan, "r2": np.nan, "n_bins": 0}
    w = n.astype(float)
    gap = pmean - acc
    se = float(np.sum(w * gap ** 2))
    total_w = float(np.sum(w))
    mse = se / total_w if total_w > 0 else np.nan
    mae = float(np.sum(w * np.abs(gap))) / total_w if total_w > 0 else np.nan
    ss_tot = float(np.sum(w * (acc - np.average(acc, weights=w)) ** 2))
    r2 = 1.0 - se / ss_tot if ss_tot > 0 else np.nan
    return {"mse": mse, "mae": mae, "r2": r2, "n_bins": int(len(n))}


# ──────────────────────────────────────────────
# Feature builders
# ──────────────────────────────────────────────
def build_length_features(df, n_models):
    """Features: [text_len, P, model_one_hot]."""
    text_len = df["text_len"].values.reshape(-1, 1)
    model_ids = df["model"].values.astype(int)
    one_hot = np.zeros((len(df), n_models), dtype=float)
    one_hot[np.arange(len(df)), model_ids] = 1.0
    return np.hstack([text_len, one_hot])


def build_bert_features(df, id2emb, n_models):
    """Features: [bert_embedding, model_one_hot]."""
    emb_dim = None
    for v in id2emb.values():
        emb_dim = len(v)
        break
    if emb_dim is None:
        raise ValueError("No BERT embeddings available")

    embeddings = np.zeros((len(df), emb_dim), dtype=float)
    for i, idx in enumerate(df["index"].values):
        emb = id2emb.get(str(idx))
        if emb is not None:
            embeddings[i] = emb

    model_ids = df["model"].values.astype(int)
    one_hot = np.zeros((len(df), n_models), dtype=float)
    one_hot[np.arange(len(df)), model_ids] = 1.0
    return np.hstack([embeddings, one_hot])


# ──────────────────────────────────────────────
# Encode BERT embeddings  (JSONL streaming I/O)
# ──────────────────────────────────────────────
def load_bert_embeddings(path):
    """Read JSONL cache: one {"id":..,"emb":[...]} per line."""
    id2emb = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            id2emb[obj["id"]] = np.array(obj["emb"], dtype=np.float32)
    return id2emb


def compute_bert_embeddings(id2text, cache_path, model_name="bert-base-uncased",
                            batch_size=128, device=None):
    """
    Compute BERT [CLS] embeddings, streaming to JSONL.
    Supports resume: already-cached ids are skipped.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)

    # Load existing progress
    done_ids = set()
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                done_ids.add(json.loads(line)["id"])
        print(f"Resuming: {len(done_ids)} embeddings already cached")

    todo = [(k, v) for k, v in id2text.items() if k not in done_ids]
    if not todo:
        print("All embeddings already cached, nothing to compute")
        return load_bert_embeddings(cache_path)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading BERT model: {model_name} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    bert_model = AutoModel.from_pretrained(model_name).to(device).eval()

    print(f"Computing {len(todo)} embeddings (batch_size={batch_size}) ...")
    with open(cache_path, "a", encoding="utf-8") as fout:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            batch_ids = [b[0] for b in batch]
            batch_texts = [b[1] for b in batch]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                output = bert_model(**encoded)
            cls_embs = output.last_hidden_state[:, 0, :].cpu().numpy()

            for bid, emb in zip(batch_ids, cls_embs):
                fout.write(json.dumps({"id": bid, "emb": emb.tolist()}) + "\n")

            if (start // batch_size) % 20 == 0:
                fout.flush()
                done = start + len(batch)
                print(f"  {done}/{len(todo)} done")

    print(f"BERT embeddings saved to {cache_path}")
    return load_bert_embeddings(cache_path)


# ──────────────────────────────────────────────
# Training helpers
# ──────────────────────────────────────────────
def train_mlp(X_train, y_train, hidden=(256, 128), max_iter=500, seed=42):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    mlp = MLPRegressor(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
        batch_size=min(256, len(X_train)),
    )
    mlp.fit(X_train_s, y_train)
    return mlp, scaler


def train_xgboost(X_train, y_train, seed=42):
    try:
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
        )
    except (ImportError, Exception):
        from sklearn.ensemble import HistGradientBoostingRegressor
        print("      (XGBoost unavailable, falling back to HistGradientBoostingRegressor)")
        model = HistGradientBoostingRegressor(
            max_iter=300,
            max_depth=6,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=seed,
        )
    model.fit(X_train, y_train)
    return model


def predict_mlp(mlp, scaler, X):
    X_s = scaler.transform(X)
    return np.clip(mlp.predict(X_s), 0.0, 1.0)


def predict_xgb(xgb_model, X):
    return np.clip(xgb_model.predict(X), 0.0, 1.0)


# ──────────────────────────────────────────────
# Run experiment with multiple seeds
# ──────────────────────────────────────────────
def run_experiment(args):
    # Load data
    csv_path = os.path.join(ROOT, args.csv)
    jsonl_path = os.path.join(ROOT, args.data_jsonl)

    df = pd.read_csv(csv_path)
    id2text = load_question_texts(jsonl_path)
    acc_cols = find_acc_cols(df.columns, suffix=args.acc_suffix)
    model_dict = {col: i for i, col in enumerate(sorted(acc_cols))}
    n_models = len(acc_cols)

    print(f"Loaded CSV: {df.shape[0]} tasks, {n_models} LLMs")
    print(f"Loaded {len(id2text)} question texts")

    # Build flat dataset
    flat_df = build_flat_dataset(df, id2text, acc_cols, model_dict, text_len_mode="word", group_size=2)
    print(f"Flat dataset: {len(flat_df)} (task, model) pairs\n")

    # BERT embeddings (streaming JSONL, supports resume)
    id2emb = None
    if args.run_bert:
        emb_cache = os.path.join(ROOT, args.bert_cache)
        id2emb = compute_bert_embeddings(
            id2text,
            cache_path=emb_cache,
            model_name=args.bert_model,
            batch_size=args.bert_batch_size,
        )

    results_collector = defaultdict(list)

    for seed in range(args.seed, args.seed + args.n_runs):
        print(f"\n{'='*60}")
        print(f"Run seed={seed}")
        print(f"{'='*60}")

        train_df, val_df, test_df = split_by_source(flat_df, args.train_frac, args.val_frac, seed)
        print(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

        y_train = train_df["C"].values
        y_val = val_df["C"].values
        y_test = test_df["C"].values

        # ── Baseline 1: Input-Length + MLP ──
        print("\n  [1] Input-Length + MLP")
        X_train_len = build_length_features(train_df, n_models)
        X_val_len = build_length_features(val_df, n_models)
        X_test_len = build_length_features(test_df, n_models)

        mlp_model, mlp_scaler = train_mlp(X_train_len, y_train, seed=seed)
        pred_val = predict_mlp(mlp_model, mlp_scaler, X_val_len)
        pred_test = predict_mlp(mlp_model, mlp_scaler, X_test_len)

        val_m = evaluate_binned(pred_val, y_val, bin_step=args.bin_step, min_count=args.min_count)
        test_m = evaluate_binned(pred_test, y_test, bin_step=args.bin_step, min_count=args.min_count)
        print(f"      Val  => MSE={val_m['mse']:.6f}  MAE={val_m['mae']:.6f}  R²={val_m['r2']:.6f}")
        print(f"      Test => MSE={test_m['mse']:.6f}  MAE={test_m['mae']:.6f}  R²={test_m['r2']:.6f}")
        results_collector["len_mlp_val"].append(val_m)
        results_collector["len_mlp_test"].append(test_m)

        # ── Baseline 2: Input-Length + XGBoost ──
        print("\n  [2] Input-Length + XGBoost")
        xgb_model = train_xgboost(X_train_len, y_train, seed=seed)
        pred_val = predict_xgb(xgb_model, X_val_len)
        pred_test = predict_xgb(xgb_model, X_test_len)

        val_m = evaluate_binned(pred_val, y_val, bin_step=args.bin_step, min_count=args.min_count)
        test_m = evaluate_binned(pred_test, y_test, bin_step=args.bin_step, min_count=args.min_count)
        print(f"      Val  => MSE={val_m['mse']:.6f}  MAE={val_m['mae']:.6f}  R²={val_m['r2']:.6f}")
        print(f"      Test => MSE={test_m['mse']:.6f}  MAE={test_m['mae']:.6f}  R²={test_m['r2']:.6f}")
        results_collector["len_xgb_val"].append(val_m)
        results_collector["len_xgb_test"].append(test_m)

        # ── Baseline 3: BERT-Embedding + MLP ──
        if id2emb is not None:
            print("\n  [3] BERT-Embedding + MLP")
            X_train_bert = build_bert_features(train_df, id2emb, n_models)
            X_val_bert = build_bert_features(val_df, id2emb, n_models)
            X_test_bert = build_bert_features(test_df, id2emb, n_models)

            bert_mlp, bert_scaler = train_mlp(
                X_train_bert, y_train,
                hidden=(512, 256, 128),
                max_iter=500,
                seed=seed,
            )
            pred_val = predict_mlp(bert_mlp, bert_scaler, X_val_bert)
            pred_test = predict_mlp(bert_mlp, bert_scaler, X_test_bert)

            val_m = evaluate_binned(pred_val, y_val, bin_step=args.bin_step, min_count=args.min_count)
            test_m = evaluate_binned(pred_test, y_test, bin_step=args.bin_step, min_count=args.min_count)
            print(f"      Val  => MSE={val_m['mse']:.6f}  MAE={val_m['mae']:.6f}  R²={val_m['r2']:.6f}")
            print(f"      Test => MSE={test_m['mse']:.6f}  MAE={test_m['mae']:.6f}  R²={test_m['r2']:.6f}")
            results_collector["bert_mlp_val"].append(val_m)
            results_collector["bert_mlp_test"].append(test_m)

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"Summary over {args.n_runs} runs")
    print(f"{'='*60}")

    summary = {}
    for key, metric_list in results_collector.items():
        mse_vals = [m["mse"] for m in metric_list if np.isfinite(m["mse"])]
        mae_vals = [m["mae"] for m in metric_list if np.isfinite(m["mae"])]
        r2_vals = [m["r2"] for m in metric_list if np.isfinite(m["r2"])]
        entry = {
            "mse_mean": float(np.mean(mse_vals)) if mse_vals else None,
            "mse_std": float(np.std(mse_vals)) if mse_vals else None,
            "mae_mean": float(np.mean(mae_vals)) if mae_vals else None,
            "mae_std": float(np.std(mae_vals)) if mae_vals else None,
            "r2_mean": float(np.mean(r2_vals)) if r2_vals else None,
            "r2_std": float(np.std(r2_vals)) if r2_vals else None,
            "n_runs": len(metric_list),
        }
        summary[key] = entry
        print(f"\n  {key}:")
        print(f"    MSE = {entry['mse_mean']:.6f} ± {entry['mse_std']:.6f}")
        print(f"    MAE = {entry['mae_mean']:.6f} ± {entry['mae_std']:.6f}")
        print(f"    R²  = {entry['r2_mean']:.6f} ± {entry['r2_std']:.6f}")

    # Save
    outdir = os.path.join(ROOT, args.outdir)
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, "baseline_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Regression baselines for LLM correctness prediction")

    parser.add_argument("--csv", default="experiments/theory_verification/itl_verification/merged_output.csv")
    parser.add_argument("--data_jsonl", default="data/cleaned_all_data.jsonl",
                        help="Raw data JSONL with question text")
    parser.add_argument("--acc_suffix", default="_C")

    # Split
    parser.add_argument("--train_frac", type=float, default=0.8)
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_runs", type=int, default=8, help="Number of runs with different seeds")

    # Evaluation
    parser.add_argument("--bin_step", type=float, default=0.02)
    parser.add_argument("--min_count", type=int, default=5)

    # BERT
    parser.add_argument("--run_bert", action="store_true", help="Run BERT embedding + MLP baseline")
    parser.add_argument("--bert_model", default="bert-base-uncased")
    parser.add_argument("--bert_cache", default="experiments/theory_verification/itl_verification/cache/bert_embeddings.jsonl",
                        help="Path to cache BERT embeddings (JSONL, supports resume)")
    parser.add_argument("--bert_batch_size", type=int, default=32)

    # Output
    parser.add_argument("--outdir", default="experiments/theory_verification/itl_verification/baseline_out")

    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
