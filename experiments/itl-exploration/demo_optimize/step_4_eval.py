'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-04-26 17:50:31
LastEditTime: 2025-04-27 13:10:11
Description: 

'''
from utils.drawer_tool import PlotDrawer, PlotDrawerMultiTask
from utils.tools import read_jsonl, read_yaml, write_jsonl

def main():
    drawer = PlotDrawerMultiTask()
    drawer.SAMPLE_INTERVAL = 40
    drawer.MAX_POWER = 3000
    PATH_DICT = {f"cot-{i}-{key}": {
        "data_path": f"experiments/itl-exploration/demo_optimize/request_data/all-test/{key}/unified-{i}-tp-{key.split('-')[-1]}.jsonl",
        "enable_cot": True,
        "reason_model": "gpt-3.5-turbo",
        "represent_model": "bge",
        "task_name": "auto",
        "framework_name": "ecm",
        "draw_mode": "split"
    } for i in range(1,16) for key in ["res-01", "res-05", "res-08", "origin-01", "origin-05", "origin-08", ]}
    origin_data = read_jsonl("data/all_data.jsonl")
    task_config = read_yaml("config/task_config.yaml")
    model_config = read_yaml("config/model_config.yaml")
    
    res_dict = drawer.draw(PATH_DICT, draw_flag=False, save_path=f'', figure_type="online", task_config=task_config, model_config=model_config, origin_data=origin_data)
    res_list = []
    for key in res_dict:
        res_list.append({
            "acc": res_dict[key]["C"],
            "key": "icl",
            "p": res_dict[key]["P"],
            "iter": key.split("-")[1],
            "temperature": key.split("-")[-1],
            "type": key.split("-")[-2]
        })
    write_jsonl("experiments/itl-exploration/demo_optimize/request_data/all-test/final.jsonl", res_list, "w")
    
main()