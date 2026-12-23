import json
import math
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


def get_answer(row):
    if "options" in row["origin"]:
        gold = str(row['origin']['answer']).strip().upper()
        try:
            
            # Simple substring match for accuracy calculation
            pred = __extract_choice__(row).strip().upper()
            
            return gold, pred
        except:
            return gold, None
    else:
        gold = str(row['origin']['answer']).strip().lower()
        try:
            
            # Simple substring match for accuracy calculation
            pred = row["pred"][-1]["content"][0]["text"].split("[Answer]")[-1].strip(":").strip().strip("(").strip(")").lower()
            
            return gold, pred
        except:
            return gold, None
def run(
        # results_path="experiments/best_practice/diagnosis/request_data/new/gemini-2.5-flash.jsonl",
        results_path="experiments/best_practice/diagnosis/request_data/new/gemini-3-pro-preview.jsonl",
        # results_path="experiments/best_practice/diagnosis/request_data/new/gpt-4o_with_steps_v2.jsonl",
        save_path = "experiments/best_practice/diagnosis/request_data/new/theory_predictions-v2.csv",
        embeddings_path="experiments/best_practice/diagnosis/embed_data/bge_projection.jsonl",
        summary_path="train_fit_out/run_summary.json",):
    """
    Calculate MSE, R2, MAE using ECP theory fitted parameters.
    """
    if "gpt-4o_with_steps_v2" in results_path:
        if os.path.exists(save_path):
            os.remove(save_path)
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
    results['pred_answer'] = results.apply(lambda x: get_answer(x)[1], axis=1)
    results['golden'] = results.apply(lambda x: get_answer(x)[0], axis=1)

    # power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis-arena": 30.121, "medical-hle": 30.121, "symptom-to-diagnosis": 30.121})
    # power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis-arena": 30.2, "medical-hle": 38, "symptom-to-diagnosis": 36.6})
    power_cal = AutoPowerCalculator("gpt-4o", "bge", None, task_config={"diagnosis-arena": 20.2, "medical-hle": 20, "symptom-to-diagnosis": 20.6})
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
    p_prob, _ = p_out_from_scales(U_model, U_icl, Ritr, R0, x_global)
    pred_list = results["pred_answer"]
    
    # output_df = pd.DataFrame({
    #     "index": results["index"],
    #     "pred_prob": p_prob,
    #     "golden": results["golden"],
    #     "pred_0": pred_list,
    # })
    if os.path.exists(save_path):
        output_df = pd.read_csv(save_path)
        temp_pred_list = []
        for idx in output_df["index"]:
            for x, p in zip(results["index"], pred_list):
                if idx == x:
                    temp_pred_list.append(p)
                    break
        for i in range(len(output_df.columns)):
            if f"pred_{i}" not in output_df.columns:
                output_df[f"pred_{i}"] = temp_pred_list
                break
        
        output_df.to_csv(save_path, index=False)
    else:
        output_df = pd.DataFrame({
            "index": results["index"],
            "pred_prob": p_prob,
            "golden": results["golden"],
            "pred_0": pred_list,
        })
        output_df.to_csv(save_path, index=False)
    

if __name__ == "__main__":
    fire.Fire(run)
