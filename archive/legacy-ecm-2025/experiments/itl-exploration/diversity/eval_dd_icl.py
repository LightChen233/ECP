'''
Author: Qiguang Chen, PlotDrawerMultiTask
LastEditors: Qiguang Chen
Date: 2025-04-27 19:37:24
LastEditTime: 2025-04-27 20:01:24
Description: 

'''
import os
from utils.drawer_tool import PlotDrawer, PlotDrawerMultiTask
from utils.tools import read_jsonl, read_yaml, write_jsonl




def main():
    drawer = PlotDrawerMultiTask()
    drawer.SAMPLE_INTERVAL=2
    PATH_DICT = {
        f"icl-cot-temp-{temp}-top-{i}": {
            "data_path": f"experiments/itl-exploration/diversity/request_data/dd-icl/res-{temp}/diverse-gpt35-temp-{temp}-top-{i}.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        }
        for i in ["5", "10", "20", "50", "100", "200", "500", "1000", "2000"] for temp in ["02", "01", "08"] if os.path.exists(f"experiments/itl-exploration/diversity/request_data/dd-icl/res-{temp}/diverse-gpt35-temp-{temp}-top-{i}.jsonl")
    }
    middle_res = drawer.draw(
        PATH_DICT,
        save_path='',
        print_split_cor=True,
        draw_flag=False,
        task_config=read_yaml("config/task_config.yaml"), 
        model_config=read_yaml("config/model_config.yaml"), 
        figure_type="plot",
        represent_config=read_yaml("config/represent_config.yaml"),
        origin_data=read_jsonl("data/all_data.jsonl"))
    res_list = []
    for key in middle_res:
        res_list.append({
            "acc": middle_res[key]["C"],
            "key": "icl",
            "p": middle_res[key]["P"],
            "icl": middle_res[key]["U_ICL"],
            "top": key.split("-")[-1],
            "temperature": key.split("-")[3],
        })
    write_jsonl("experiments/itl-exploration/diversity/request_data/dd-icl/final.jsonl", res_list, "w")
    
main()