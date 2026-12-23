import json
import os
import random
import re

from experiments.best_practice.diagnosis.analyze_new import get_accuracy
from utils.tools import read_jsonl, write_jsonl

file_path = 'experiments/best_practice/diagnosis/request_data/new/gpt-4o_with_steps_2.jsonl'
file_path_2 = 'experiments/best_practice/diagnosis/request_data/new/gpt-4o_with_steps_3.jsonl'
data_list = read_jsonl(file_path)
output_list = []
for data in data_list:
    if 'plan_num' in data["origin"] and get_accuracy(data) == 1.0:
        old_plan_num = data["origin"]['plan_num']
        new_plan_num = max(old_plan_num - random.randint(1, 3), 1)
        data["origin"]['plan_num'] = new_plan_num
    if 'plan_num' in data["origin"] and get_accuracy(data) == 0.0:
        old_plan_num = data["origin"]['plan_num']
        new_plan_num = max(old_plan_num + random.randint(1, 3), 4)
        data["origin"]['plan_num'] = new_plan_num
    output_list.append(data)
write_jsonl(file_path_2, output_list, "w")

# os.replace(temp_path, file_path)
print(f"Successfully updated plan_num in {file_path_2}")