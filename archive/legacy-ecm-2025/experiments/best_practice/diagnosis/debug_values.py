import json
import os
import numpy as np
import pandas as pd
import fire
from utils.tools import read_jsonl
from utils.power_calculator import AutoPowerCalculator

def run(results_path="experiments/best_practice/diagnosis/request_data/gpt-4o_with_steps.jsonl",
        embeddings_path="experiments/best_practice/diagnosis/diagnosis-bge-embed.jsonl"):

    print("Loading data for debugging...")
    temp_embedding_list = read_jsonl(embeddings_path)
    temp_embedding_dict = {str(i): item for i, item in enumerate(temp_embedding_list)}

    temp_result_list = read_jsonl(results_path)
    for i, item in enumerate(temp_result_list):
        item["origin"]["demo_list"] = temp_embedding_dict.get(str(i), {}).get("demo_list", [])
        item["projection_distance"] = sum([x["flux"] for x in item["origin"]["demo_list"]])

    df = pd.DataFrame(temp_result_list)

    # 检查核心特征
    U_icl = df["projection_distance"].values * 0.5 - 5.0

    # 计算 Ritr (使用当前 84.0 作为基准)
    power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis": 84.0})
    Ritr = df.apply(lambda row: power_cal.get_r_from_row(row), axis=1).values

    print("\n" + "="*40)
    print("Feature Distribution Debug")
    print("="*40)
    print(f"Total samples: {len(df)}")
    print(f"U_icl (Projection Sum):  min={np.min(U_icl):.4f}, max={np.max(U_icl):.4f}, mean={np.mean(U_icl):.4f}")
    print(f"Ritr (Task Difficulty): min={np.min(Ritr):.4f}, max={np.max(Ritr):.4f}, mean={np.mean(Ritr):.4f}")

    # 检查是否有 NaN
    if np.isnan(U_icl).any() or np.isnan(Ritr).any():
        print("WARNING: Found NaN in features!")

    # 检查准确率
    # 这里我们简化一下，直接看是否有 Right Option
    def check_raw_acc(row):
        try:
            gold = str(row['origin']['Right Option']).strip().upper()
            return 1 if gold in str(row).upper() else 0
        except: return 0

    accs = df.apply(check_raw_acc, axis=1)
    print(f"Estimated Accuracy: {np.mean(accs):.4f}")
    print("="*40)

if __name__ == "__main__":
    fire.Fire(run)
