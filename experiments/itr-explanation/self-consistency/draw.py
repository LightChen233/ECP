import math
import os
import re
from matplotlib import pyplot as plt
from pandas import DataFrame
from tqdm import tqdm
from utils.data_tool import GSM8KData
from utils.power_calculator import AutoPowerCalculator
from utils.request_tool import RequestOutput
from utils.tools import read_jsonl, read_yaml, write_jsonl
import seaborn as sns

def judge_error(pred):
    try:
        float(pred)
    except:
        return False
    return True

def draw_points(response_list, R_E, enable_cot, consistency_size):
    res_list = []
    power_calculator = AutoPowerCalculator(
        "gpt-3.5-turbo",
        "bge",
        task_config=read_yaml("config/task_config.yaml"),
        model_config=read_yaml("config/model_config.yaml"),
        represent_config=read_yaml("config/represent_config.yaml")
    )
    for idx in range(len(response_list)):
        oringin_R = power_calculator.get_r(response_list, idx, enable_cot=enable_cot)
        if oringin_R <= 0:
            continue
        R = oringin_R/(math.log(consistency_size+math.e)-1) + 0.99 + 5.0
        target_R = oringin_R/(math.log(consistency_size+math.e)-1) + 0.99
        
        origin_data = response_list.get_origin_input(idx)
        if "demo_list" in origin_data:
            U_2 = power_calculator.U_W * sum([x["flux"]-power_calculator.U_B for x in origin_data["demo_list"]])
        else:
            U_2 = 0
            
        U = power_calculator.U
        P = (U_2 + U) * (U_2 + U) * R_E / ((R_E + R)*(R_E + R))
        target_P = (U_2 + U) * (U_2 + U) * R_E / ((R_E + target_R)*(R_E + target_R))
        
        if P > 70000:
            continue
        obj_ = GSM8KData(origin_data)
        answer = obj_.get_answer()
        prediction_dict = {}
        for content in response_list.data[idx]["pred"][1]['content'][:consistency_size]:
            pred_list = [s for s in re.findall(r'-?\d+\.?\,?\d*', content["text"].replace(",", "").strip(".").split("=")[-1])]
            if len(pred_list) == 0:
                pred1 = -1
            else:
                pred1 = pred_list[-1]
            pred_str = str(round(float(pred1), 2))
            if pred_str not in prediction_dict:
                prediction_dict[pred_str] = 0
            prediction_dict[pred_str] += 1
        max_key = "-1"
        max_value = -1
        pass_value = 0
        for pred_key in prediction_dict:
            if prediction_dict[pred_key] > max_value:
                max_value = prediction_dict[pred_key]
                max_key = pred_key
            if judge_error(pred1) and abs(abs(round(float(pred_key), 2)) - abs(round(answer, 2))) < 0.01:
                pass_value = 1
        C = 0
        
        if judge_error(pred1) and abs(abs(round(float(max_key), 2)) - abs(round(answer, 2))) < 0.01:
            C = 1
        res_list.append({"R": R, "U_2": U_2, "U": U, "R_E": R_E, "P": P, "C": C, "pass": pass_value, "pass_p": target_P, "index": origin_data["id"]})
    correct_list = []
    idx_list = []
    p_list = []
    pass_list = []
    target_p_list = []
    for res in res_list:
        p_list.append(res["P"])
        correct_list.append(res["C"])
        pass_list.append(res["pass"])
        target_p_list.append(res["pass_p"])
        if res["C"] == 1:
            idx_list.append(res["index"])
    draw_data = {"acc": [], "p": [], "pass": [], "pass@k": [], "pass_p": [], "index": []}
    draw_data["p"].append(sum(p_list)/len(p_list))
    draw_data["acc"].append(sum(correct_list)/len(correct_list))
    draw_data["pass@k"].append(sum(pass_list)/len(pass_list))
    draw_data["pass_p"].append(sum(target_p_list)/len(target_p_list))
    draw_data["index"].append(idx_list)
    print("SELF-CONSISTENCY", draw_data["p"], draw_data["acc"])
    print("COVERAGE", draw_data["pass@k"], draw_data["pass_p"])
    return draw_data

def dict2list(dict_obj):
    key_list = list(dict_obj.keys())
    size = len(dict_obj[key_list[0]])
    res_data = []
    for i in range(size):
        temp_obj = {}
        for key in dict_obj:
            temp_obj[key] = dict_obj[key][i]
        res_data.append(temp_obj)
    return res_data

def list2dict(list_obj):
    key_list = list(list_obj[0].keys())
    res_data = {key: [] for key in key_list}
    for d in list_obj:
        for key in key_list:
            res_data[key].append(d[key])
    return res_data

def main():
    sns.set_theme()
    R_E = 2.5
    PATH_DICT = {
        "tp05": {
            "data_path": "experiments/itr-explanation/self-consistency/request_data/gpt35-self-consist-tp-05.jsonl",
            "enable_cot": True,
        },
        "tp08": {
            "data_path": "experiments/itr-explanation/self-consistency/request_data/gpt35-self-consist-tp-08.jsonl",
            "enable_cot": True,
        },
        "tp01": {
            "data_path": "experiments/itr-explanation/self-consistency/request_data/gpt35-self-consist-tp-01.jsonl",
            "enable_cot": True,
        },
    }
    save_path = "experiments/itr-explanation/self-consistency/request_data/res_data-log.jsonl"
    if os.path.exists(save_path):
        res_data = list2dict(read_jsonl(save_path))
    else:
        res_data = {"value": [], "class": [], "size": []}
        
        
        for key in PATH_DICT:
            response_list = RequestOutput(PATH_DICT[key]["data_path"], auto_index=False)
            for size in tqdm(range(1, len(response_list.data[0]["pred"][1]['content'])+1)): # 
                draw_data = draw_points(response_list, R_E, PATH_DICT[key]["enable_cot"], consistency_size=size)
                for i, (acc, p, pass_acc, pass_p, idx) in enumerate(zip(draw_data["acc"], draw_data["p"], draw_data["pass@k"], draw_data["pass_p"], draw_data["index"])):
                    
                    res_data["value"].append(acc)
                    
                    res_data["size"].append(size)
                    res_data["class"].append("acc")
                    res_data["value"].append(p)
                    res_data["size"].append(size)
                    res_data["class"].append("p")
                    res_data["value"].append(pass_acc)
                    res_data["size"].append(size)
                    res_data["class"].append("pass_acc")
                    res_data["value"].append(pass_p)
                    res_data["size"].append(size)
                    res_data["class"].append("pass_p")
    if not os.path.exists(save_path):
        write_jsonl(save_path, dict2list(res_data), "w")
    fig, ax1 = plt.subplots()
    ax1.set_ylim(0.5, 0.8)
    acc_res_data = list2dict([x for x in dict2list(res_data) if x["class"] in ["acc", "pass_acc"]])
    p_res_data = list2dict([x for x in dict2list(res_data) if x["class"] in ["p", "pass_p"]])
    sns.lineplot(x="size", y="value",
             hue="class", 
             ax=ax1,
             data=DataFrame(acc_res_data))
    ax2 = ax1.twinx()
    
    ax2.set_ylim(0, 145)
    sns.lineplot(x="size", y="value",
             hue="class", 
             ax=ax2,
             data=DataFrame(p_res_data))
    plt.savefig('experiments/itr-explanation/self-consistency/svg/result.svg', format='svg')
    plt.show()
    
main()