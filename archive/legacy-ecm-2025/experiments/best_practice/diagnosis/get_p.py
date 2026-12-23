import json
import os
import re
import numpy as np
import pandas as pd
import fire
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from experiments.theory_verification.itl_verification.model_utils import model, p_out_from_scales
from utils.power_calculator import AutoPowerCalculator, PowerCalculator
from utils.tools import read_jsonl


def __extract_choice__(data):
        ALPHA_MAP = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"]
        
        choices = [data["origin"]["Options"][key] for key in data["origin"]["Options"]]
        text = data["pred"][-1]["content"][0]["text"]
        if "[Answer]" in text:
            text = text.split("[Answer]")[-1].split("[Rationale]")[0].split("[Context]")[0]
        pattern = re.compile(r'\(([A-Za-z])\)')
        res = pattern.findall(text)
        if len(res) >= 1:
            pred = res[-1].upper()  # 'A', 'B', ...
        else:
            res = []
            for i, choice in enumerate(choices):
                if choice.lower() in text.lower():
                    res.append(ALPHA_MAP[i])
            if len(res) >= 1:
                pred = res[-1]
            else:
                for i, choice in enumerate(choices):
                    text = re.sub(r'[\n.,!?]', ' ', text)
                    if ALPHA_MAP[i] in text.split(" "):
                        res.append(ALPHA_MAP[i])
                if len(res) >= 1:
                    pred = res[-1]
                else:
                    for i, choice in enumerate(choices):
                        text = re.sub(r'[\n.,!?]', ' ', text)
                        if ALPHA_MAP[i].lower() in text.split(" "):
                            res.append(ALPHA_MAP[i])
                    if len(res) >= 1:
                        pred = res[-1]
                    else:
                        pred = "FAILED"
        return pred

def run(
        results_path="experiments/best_practice/diagnosis/request_data/gpt-4o_with_steps_2.jsonl",
        # results_path="experiments/best_practice/diagnosis/request_data/gpt-4o-4.jsonl",
        embeddings_path="experiments/best_practice/diagnosis/diagnosis-bge-embed.jsonl",
        summary_path="train_fit_out/run_summary.json",):
    """
    Calculate MSE, R2, MAE using ECP theory fitted parameters.
    """
    if not os.path.exists(summary_path):
        print(f"Error: Pre-fitted summary not found at {summary_path}")
        return

    print(f"Loading parameters from {summary_path}...")
    with open(summary_path, "r") as f:
        summary = json.load(f)

    final_fit = summary["final_fit"]
    x_global = np.array([
        final_fit["logb"],
        final_fit["logc"],
        final_fit["logd"],
        final_fit["logs"],
        final_fit["bias"]
    ])

    best_cfg = summary["best_cfg"]
    bin_step = best_cfg["bin_step"]
    min_count = best_cfg["min_count"]

    print("Loading model results and BGE embeddings...")
    
    temp_embedding_list = read_jsonl(embeddings_path)
    temp_embedding_dict = {str(i): item for i, item in enumerate(temp_embedding_list)}
    embeddings = temp_embedding_list

    # Calculate accuracy from LLM response

    def get_accuracy(row):
        try:
            gold = str(row['origin']['Right Option']).strip().upper()
            # Simple substring match for accuracy calculation
            pred = __extract_choice__(row).strip().upper()
            ans = 1.0 if gold in pred else 0.0
            return ans
        except:
            return 0.0
    def get_answer(row):
        try:
            gold = str(row['origin']['Right Option']).strip().upper()
            return gold
        except:
            return "FAILED"
    def get_golden(row):
        try:
            gold = str(row['origin']['Right Option']).strip().upper()
            return gold
        except:
            return "FAILED"
    temp_result_list = read_jsonl(results_path)
    for i, item in enumerate(temp_result_list):
        temp_result_list[i]["origin"]["demo_list"] = temp_embedding_dict.get(str(i), {}).get("demo_list", [])
        temp_result_list[i]["projection_distance"] = sum([x["flux"] for x in temp_result_list[i]["origin"]["demo_list"]])
    
    results = pd.DataFrame(temp_result_list)
    data = results
    
    results['acc'] = results.apply(get_accuracy, axis=1)
    results['pred_answer'] = results.apply(get_answer, axis=1)
    results['golden'] = results.apply(get_golden, axis=1)
    # power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis": 23.45})
    power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis": 30})
    Ritr = results.apply(lambda row: power_cal.get_r_from_row(row), axis=1)
    # Prepare features for the ECP model
    U_icl = data["projection_distance"].values * 0.5 - 5.0
    # Note: These values (U_model, Ritr, R0) usually vary by model and task complexity.
    # Here they are provided as constants for the simplified evaluation.
    model_dict = {x["model_acc_col"]: x for x in pd.read_csv("fit_out_global/fit_params_by_model.csv").to_dict(orient="records")}
    u_model_val = model_dict.get("gpt-4o-zero-cot_param.jsonl_C", 50)["U_model"]
    U_model = np.full_like(U_icl, u_model_val)
    r0_val = model_dict.get("gpt-4o-zero-cot_param.jsonl_C", 50)["d_scale_R0"]
    R0 = np.full_like(U_icl, r0_val)

    y_true = data["acc"].values

    # Use the theory model to predict performance
    # model() handles binning and returns (pmean, acc_binned, count)
    
    p_prob, _ = p_out_from_scales(U_model, U_icl, Ritr, R0, x_global)
    pred_list = results["pred_answer"]
    # save to csv
    save_path = "experiments/best_practice/diagnosis/theory_predictions-1.csv"
    # if os.path.exists(save_path):
    #     output_df = pd.read_csv(save_path)
    #     for i in range(len(output_df.columns)):
    #         if f"pred_{i}" not in output_df.columns:
    #             output_df[f"pred_{i}"] = pred_list
    #             break
    #     output_df.to_csv(save_path, index=False)
    # else:
    #     output_df = pd.DataFrame({
    #         "index": results["index"],
    #         "pred_prob": p_prob,
    #         "golden": results["golden"],
    #         "pred_0": pred_list,
    #     })
        
    #     output_df.to_csv(save_path, index=False)
    output_df = pd.DataFrame({
        "index": results["index"],
        "pred_prob": p_prob,
        "golden": results["golden"],
        "pred_0": pred_list,
    })
    
    output_df.to_csv(save_path, index=False)

if __name__ == "__main__":
    fire.Fire(run)
