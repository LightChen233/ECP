import json
import os
import re
import numpy as np
import pandas as pd
import fire
from scipy.optimize import minimize_scalar
from sklearn.metrics import mean_squared_error, r2_score
from experiments.theory_verification.itl_verification.model_utils import model
from utils.power_calculator import AutoPowerCalculator
from utils.tools import read_jsonl

# 复用 analyze.py 中的提取逻辑
def __extract_choice__(data):
    ALPHA_MAP = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"]
    choices = [data["origin"]["Options"][key] for key in data["origin"]["Options"]]

    # 兼容不同的字段路径
    text = ""
    if 'pred' in data and len(data['pred']) > 0:
        text = data["pred"][-1]["content"][0]["text"]
    elif 'response' in data:
        text = data['response']

    if "[Answer]" in text:
        text = text.split("[Answer]")[-1].split("[Rationale]")[0].split("[Context]")[0]

    pattern = re.compile(r'\(([A-Za-z])\)')
    res = pattern.findall(text)
    if len(res) >= 1:
        pred = res[-1].upper()
    else:
        res = []
        for i, choice in enumerate(choices):
            if choice.lower() in text.lower():
                res.append(ALPHA_MAP[i])
        if len(res) >= 1:
            pred = res[-1]
        else:
            pred = "FAILED"
    return pred

def run(results_path="experiments/best_practice/diagnosis/request_data/gpt-4o_with_steps.jsonl",
        embeddings_path="experiments/best_practice/diagnosis/diagnosis-bge-embed.jsonl",
        summary_path="train_fit_out/run_summary.json"):

    if not os.path.exists(summary_path):
        print(f"Error: {summary_path} not found.")
        return

    # 1. 加载全局参数
    with open(summary_path, "r") as f:
        summary = json.load(f)

    final_fit = summary["final_fit"]
    x_global = np.array([
        final_fit["logb"], final_fit["logc"], final_fit["logd"],
        final_fit["logs"], final_fit["bias"]
    ])

    bin_step = summary["best_cfg"]["bin_step"]
    min_count = summary["best_cfg"]["min_count"]

    # 2. 加载数据并对齐
    temp_embedding_list = read_jsonl(embeddings_path)
    temp_embedding_dict = {str(i): item for i, item in enumerate(temp_embedding_list)}

    temp_result_list = read_jsonl(results_path)
    for i, item in enumerate(temp_result_list):
        item["origin"]["demo_list"] = temp_embedding_dict.get(str(i), {}).get("demo_list", [])
        item["projection_distance"] = sum([x["flux"] for x in item["origin"]["demo_list"]])

    df = pd.DataFrame(temp_result_list)

    # 计算实际准确率
    def get_accuracy(row):
        gold = str(row['origin']['Right Option']).strip().upper()
        pred = __extract_choice__(row).strip().upper()
        return 1.0 if gold in pred else 0.0

    df['acc'] = df.apply(get_accuracy, axis=1)
    y_true = df['acc'].values
    U_icl = df["projection_distance"].values * 0.5 - 5.0

    # 3. 获取模型相关的 U_model 和 R0
    model_dict = {x["model_acc_col"]: x for x in pd.read_csv("fit_out_global/fit_params_by_model.csv").to_dict(orient="records")}
    model_params = model_dict.get("gpt-4o-zero-cot_param.jsonl_C", {"U_model": 50, "d_scale_R0": 50})

    U_model = np.full_like(U_icl, model_params["U_model"])
    R0 = np.full_like(U_icl, model_params["d_scale_R0"])

    # 4. 定义优化目标函数
    def objective(task_val):
        # 初始化计算器，传入当前的参数
        power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis": task_val})

        # 计算 Ritr
        current_Ritr = df.apply(lambda row: power_cal.get_r_from_row(row), axis=1).values

        # 运行模型预测
        p_pred_binned, y_true_binned, _ = model(
            U_model, U_icl, current_Ritr, R0, x_global, y_true, bin_step, min_count
        )

        if len(p_pred_binned) < 2:
            return 1e6 # 惩罚项

        mse = mean_squared_error(y_true_binned, p_pred_binned)
        return mse

    print("Optimizing task constant for 'diagnosis'...")
    # 在 0 到 200 之间搜索最佳值
    res = minimize_scalar(objective, bounds=(0, 200), method='bounded')

    best_val = res.x
    min_mse = res.fun

    # 计算最终的 R2
    power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis": best_val})
    final_Ritr = df.apply(lambda row: power_cal.get_r_from_row(row), axis=1).values
    p_pred_binned, y_true_binned, _ = model(
        U_model, U_icl, final_Ritr, R0, x_global, y_true, bin_step, min_count
    )
    final_r2 = r2_score(y_true_binned, p_pred_binned)

    print("\n" + "="*40)
    print("Optimization Result")
    print("="*40)
    print(f"Best Task Constant: {best_val:.4f}")
    print(f"Minimum MSE:        {min_mse:.6f}")
    print(f"Final R2:           {final_r2:.6f}")
    print("="*40)
    print(f"Average Actual Acc: {np.mean(y_true):.4f}")
    print("="*40)

if __name__ == "__main__":
    fire.Fire(run)
