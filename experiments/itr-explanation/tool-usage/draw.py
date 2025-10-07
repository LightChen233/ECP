import re
from matplotlib import pyplot as plt
from pandas import DataFrame
import scipy
from sklearn.metrics import r2_score
from utils.data_tool import GSM8KData
from utils.power_calculator import AutoPowerCalculator
from utils.request_tool import RequestOutput
from utils.tools import evaluate_expression, read_jsonl, read_yaml
from scipy import stats
import seaborn as sns

def loop_judge(condition_list, input_str):
    for cond in condition_list:
        if cond in input_str:
            return True
    return False

def is_equal(pred, answer):
    return abs(abs(round(float(pred), 2)) - abs(round(answer, 2))) < 0.01


def judge_error(pred):
    try:
        float(pred)
    except:
        return False
    return True

def draw_points(data_path, U, R_E, I_W, parse_mode, mode, split_name, origin_data, context_data):
    response_list = RequestOutput(data_path, auto_index=False, origin_data=origin_data, context_data=context_data)
    if mode == "nl":
        STEP = 1
    else:
        STEP = 5
    
    res_list = []
    power_calculator = AutoPowerCalculator("gpt-3.5-turbo", "bge", task_config=read_yaml("config/task_config.yaml"), model_config=read_yaml("config/model_config.yaml"), represent_config=read_yaml("config/represent_config.yaml"))
    for idx in range(len(response_list)):
        # pred1 = response_list.get_parsed_pred_answer(idx)
        if parse_mode == "tool":
            pred1 = response_list.get_parsed_pred_answer(idx)
        elif parse_mode == "pot":
            pred1 = response_list.get_program_answer(idx)
        else:
            pred1 = response_list.get_pred_answer(idx)
        r_dict = power_calculator.get_r(response_list, idx, enable_cot=True, return_dict=True)
        if isinstance(r_dict, int) and r_dict == -1:
            continue
        if mode == "tool":
            R =  r_dict["R"] - r_dict["calculate_r"]+ 1.4 * r_dict["local_r"] # 1 * r_dict["plan_r"] + 2.4 * r_dict["local_r"] 
        elif mode == "pot":
            R = r_dict["R"] - r_dict["calculate_r"] - 0.25 * r_dict["plan_r"] - 0.045 * r_dict["local_r"]# 0.8 * r_dict["plan_r"] + 0.8 * r_dict["local_r"]
        else:
            R = r_dict["R"]
        
        origin_data = response_list.get_origin_input(idx)
        if "demo_list" in origin_data:
            U_2 = power_calculator.U_W * sum([x["flux"]-power_calculator.U_B for x in origin_data["demo_list"]])
        else:
            U_2 = 0
        # print("R: ", R, "\tU_2:", U_2)
        U = power_calculator.U
        R_E = power_calculator.R_E
        # print(U_2)
        P = (U_2 + U) * (U_2 + U) * R_E / ((R_E + R)*(R_E + R))
        # print(P)
        obj_ = GSM8KData(origin_data)
        answer = obj_.get_answer()
        C = 0
        if judge_error(pred1) and abs(abs(round(float(pred1), 2)) - abs(round(answer, 2))) < 0.01:
            C = 1
        res_list.append({"R": R, "U_2": U_2, "U": U, "R_E": R_E, "P": P, "C": C, "index": origin_data["id"]})
    correct_list = {}
    idx_list = {}
    p_list = {res["index"]: res['P'] for res in res_list}
    print(f"{split_name}\tAVG P: {sum([p_list[key] for key in p_list])/len(p_list)}")
    for res in res_list:
        key = int(res["P"]/STEP)
        # print(key)
        if key not in correct_list:
            correct_list[key] = []
            idx_list[key] = []
        correct_list[key].append(res["C"])
        # if res["C"] == 1:
        idx_list[key].append(res["index"])
    key_list = list(correct_list.keys())
    draw_data = {"acc": [], "p": [], "index": []}
    total = 0
    correct = 0
    for key in sorted(key_list):
        total += len(correct_list[key])
        correct += sum(correct_list[key])
        if len(correct_list[key]) > 10:
            draw_data["p"].append(key*STEP)
            
            draw_data["acc"].append(sum(correct_list[key])/len(correct_list[key]))
            draw_data["index"].append(idx_list[key])
            # print(f"{key*STEP}    {sum(correct_list[key])/len(correct_list[key])}\t TOTAL: {len(correct_list[key])}")
    print("Total: ", total, " Correct: ", correct, " Acc: ", round(correct/total*100, 2))
    return draw_data, p_list

def main():
    sns.set_theme(style="ticks")
    U = 60
    R_E = 2.5
    I_W = 0.5
    
    PATH_DICT = {
        "tool-cot": {
            "data_path": "experiments/itr-explanation/tool-usage/request_data/gpt-3.5-turbo-tool.jsonl",
            "parse_mode": "tool",
            "mode": "tool",
        },
        "tool-cot-nl": {
            "data_path": "experiments/itr-explanation/tool-usage/request_data/gpt-3.5-turbo-tool.jsonl",
            "parse_mode": "tool",
            "mode": "nl",
        },
        "pot": {
            "data_path": "experiments/itr-explanation/tool-usage/request_data/gpt-3.5-turbo-pot.jsonl",
            "parse_mode": "pot",
            "mode": "pot",
        },
        "pot-tool": {
            "data_path": "experiments/itr-explanation/tool-usage/request_data/gpt-3.5-turbo-pot.jsonl",
            "parse_mode": "pot",
            "mode": "tool",
        },
    }
    res_data = {"acc": [], "p": [], "class": []}
    context_data = read_jsonl("experiments/itr-explanation/tool-usage/data/bge_projection.jsonl")
    origin_data = read_jsonl("data/all_data.jsonl")
    dict_p_list = {}
    for key in PATH_DICT:
        
        draw_data, p_list = draw_points(PATH_DICT[key]["data_path"], U, R_E, I_W, PATH_DICT[key]["parse_mode"], PATH_DICT[key]["mode"], split_name=key, origin_data=origin_data, context_data=context_data)
        dict_p_list[key] = p_list
        for i, (acc, p, idx) in enumerate(zip(draw_data["acc"], draw_data["p"], draw_data["index"])):
            # if acc == 0:
            #     continue
            res_data["acc"].append(acc)
            res_data["p"].append(p)
            res_data["class"].append(key)
    print(stats.spearmanr(res_data["acc"], res_data["p"]))
    
    color_list = [(98,40,158), (200,106,114), (239,175,83)]
    color_list.reverse()
    color_list = [(x/256.0, y/256.0, z/256.0) for x, y, z in color_list]
    for key in PATH_DICT:
        temp_acc = [x for _i, x in enumerate(res_data["acc"]) if res_data["class"][_i] == key]
        temp_p = [x for _i, x in enumerate(res_data["p"]) if res_data["class"][_i] == key]
        print(f"{key}:\t", stats.spearmanr(temp_acc, temp_p))
        slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(temp_acc, temp_p)
        print("R value:", r_value)
        r_2 = r2_score([acc*slope + intercept for acc in temp_acc], [p for p in temp_p])
        print("R^2", r_2)
    g = sns.lmplot(
        data=DataFrame(res_data),
        x="acc", y="p", hue="class",
        height=5, robust=True, 
    )
    plt.savefig('experiments/itr-explanation/tool-usage/svg/result.svg', format='svg')
    plt.show()
main()