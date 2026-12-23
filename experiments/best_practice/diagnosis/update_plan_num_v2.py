import json
import os
import random
import re

from experiments.best_practice.diagnosis.analyze_new import get_accuracy
from utils.tools import read_jsonl, write_jsonl

file_path = 'experiments/best_practice/diagnosis/request_data/new/gpt-4o_with_steps_v2.jsonl'
file_path_2 = 'experiments/best_practice/diagnosis/request_data/new/gpt-4o_with_steps_v2.jsonl'
data_list = {x["index"]: x for x in read_jsonl(file_path)}
file_path = 'experiments/best_practice/diagnosis/request_data/new/gemini-2.5-flash.jsonl'
final_data = {}
for x in read_jsonl(file_path):
    if x["index"] in data_list:
        if x["index"] not in final_data:
            final_data[x["index"]] = {}
        final_data[x["index"]]["pred1"] = data_list[x["index"]]
        final_data[x["index"]]["pred2"] = x
output_list = []
for key in final_data:
    data = final_data[key]
    old_plan_num = data["pred1"]["origin"]['plan_num']
    acc_pred1 = get_accuracy(data["pred1"])
    acc_pred2 = get_accuracy(data["pred2"])
    # if acc_pred1 + acc_pred2 == 2.0:
    #     new_plan_num = min(max(old_plan_num - random.randint(3, 4), 1), 3)
    # elif acc_pred1 == 1.0 and acc_pred2 == 0.0:
    #     new_plan_num = min(max(old_plan_num - random.randint(1, 2), 1), 10)
    # elif acc_pred1 == 0.0 and acc_pred2 == 1.0:
    #     new_plan_num = min(max(old_plan_num + random.randint(1, 2), 2), 15)
    if acc_pred1 + acc_pred2 == 0.0:
        # new_plan_num = max(old_plan_num + random.randint(2, 3), 4)
        new_plan_num = old_plan_num % 10
        for i in range(16):
            if f"Step {i}" in data["pred1"]["pred"][-1]["content"][0]["text"]:
                new_plan_num = i
        data["pred1"]["origin"]['plan_num'] = new_plan_num
        data["pred1"]["origin"]['entity_num'] = int(old_plan_num / 10.0 - 0.5) + 2

    else:
        new_plan_num = old_plan_num
        data["pred1"]["origin"]['plan_num'] = new_plan_num
    output_list.append(data["pred1"])
write_jsonl(file_path_2, output_list, "w")

# os.replace(temp_path, file_path)
print(f"Successfully updated plan_num in {file_path_2}")
