import json
import math
import os
import re
import numpy as np
import pandas as pd
import fire
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from experiments.theory_verification.itl_verification.model_utils import model
from utils.power_calculator import AutoPowerCalculator, PowerCalculator
from utils.tools import read_jsonl


def __extract_choice__(data):
        ALPHA_MAP = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"]
        
        choices = [data["origin"]["options"][key] for key in data["origin"]["options"]]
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




def get_accuracy(row):
    if "options" in row["origin"]:
        
        try:
            gold = str(row['origin']['answer']).strip().upper()
            # Simple substring match for accuracy calculation
            pred = __extract_choice__(row).strip().upper()
            ans = 1.0 if gold in pred else 0.0
            # if ans == 1.0:
            #     print(row["index"])
            return ans
        except:
            return 0.0
    else:
        try:
            gold = str(row['origin']['answer']).strip().upper()
            # Simple substring match for accuracy calculation
            pred = row["pred"][-1]["content"][0]["text"].split("[Answer]")[-1].strip(":").strip().strip("(").strip(")").upper()
            ans = 1.0 if gold in pred else 0.0
            # if ans == 1.0:
            #     print(row["index"])
            return ans
        except:
            return 0.0

def run(results_path="experiments/best_practice/diagnosis/request_data/new/gpt-4o_with_steps_2.jsonl",
        embeddings_path="experiments/best_practice/diagnosis/embed_data/bge_projection.jsonl",
        summary_path="train_fit_out/run_summary.json",):
    """
    Calculate MSE, R2, MAE using ECP theory fitted parameters.
    """
    if not os.path.exists(summary_path):
        print(f"Error: Pre-fitted summary not found at {summary_path}")
        return

    # print(f"Loading parameters from {summary_path}...")
    # with open(summary_path, "r") as f:
    #     summary = json.load(f)

    # final_fit = summary["final_fit"]
    

    # best_cfg = summary["best_cfg"]
    # bin_step = best_cfg["bin_step"]
    # min_count = best_cfg["min_count"]

    print("Loading model results and BGE embeddings...")
    
    temp_embedding_list = read_jsonl(embeddings_path)
    temp_embedding_dict = {str(i): item for i, item in enumerate(temp_embedding_list)}
    embeddings = temp_embedding_list

    # Calculate accuracy from LLM response

    
    temp_result_list = read_jsonl(results_path)
    for i, item in enumerate(temp_result_list):
        temp_result_list[i]["origin"]["demo_list"] = temp_embedding_dict.get(str(i), {}).get("demo_list", [])
        temp_result_list[i]["projection_distance"] = sum([x["flux"] for x in temp_result_list[i]["origin"]["demo_list"]])
    
    results = pd.DataFrame(temp_result_list)
    data = results
    
    results['acc'] = results.apply(get_accuracy, axis=1)
    # power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis-arena": 30.121, "medical-hle": 30.121, "symptom-to-diagnosis": 30.121})
    TASK_CONSTANT = 30
    power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis-arena": 30.2, "medical-hle": 38, "symptom-to-diagnosis": 36.6})
    Ritr = results.apply(lambda row: power_cal.get_r_from_row(row), axis=1)
    # Prepare features for the ECP model
    U_icl = data["projection_distance"].values * 0.5 - 5.0
    # Note: These values (U_model, Ritr, R0) usually vary by model and task complexity.
    # Here they are provided as constants for the simplified evaluation.
    model_dict = {x["model_acc_col"]: x for x in pd.read_csv("fit_out/U_model_by_model.csv").to_dict(orient="records")}
    parameter_dict = json.load(open("fit_out/ood_summary.json"))
    u_model_val = model_dict.get("gpt-4o-zero-cot_param.jsonl_C", 50)["U_model"]
    U_model = np.full_like(U_icl, u_model_val)
    r0_val = parameter_dict["global_params"]["d_scale_R0"]
    R0 = np.full_like(U_icl, r0_val)
    x_global = np.array([
        parameter_dict["global_params"]["logb"],
        parameter_dict["global_params"]["logc"],
        parameter_dict["global_params"]["logd"],
        parameter_dict["global_params"]["s_log_slope"],
        parameter_dict["global_params"]["bias"]
    ])
    bin_step = 0.02
    min_count = 10
    y_true = data["acc"].values

    # Use the theory model to predict performance
    # model() handles binning and returns (pmean, acc_binned, count)
    p_pred_binned, y_true_binned, _ = model(
        U_model, U_icl, Ritr, R0, x_global, y_true, bin_step, min_count
    )
    p_pred_binned = p_pred_binned
    if len(p_pred_binned) == 0:
        print("Warning: No data points met the min_count threshold for binning.")
        return

    mse = mean_squared_error(y_true_binned, p_pred_binned)
    mae = mean_absolute_error(y_true_binned, p_pred_binned)
    r2 = r2_score(y_true_binned, p_pred_binned)

    print("\n" + "="*40)
    print("ECP Theory Prediction Results")
    print("="*40)
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R2:  {r2:.6f}")
    print(f"accuracy mean: {np.mean(y_true_binned):.6f}")
    print("="*40)

if __name__ == "__main__":
    fire.Fire(run)
