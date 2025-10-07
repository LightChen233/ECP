'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-01-16 15:09:52
LastEditTime: 2025-04-29 12:49:26
Description: 

'''
from utils.drawer_tool import PlotDrawer, PlotDrawerMultiTask
from utils.tools import read_jsonl, read_yaml




def main():
    drawer = PlotDrawerMultiTask()
    drawer.SAMPLE_INTERVAL = 1.5
    origin_data = read_jsonl("data/all_data.jsonl")
    
    PATH_DICT = {
        "icl-cot": {
            "data_path": "experiments/itl-explanation/synthetic-cot/request_data/pos_demo.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "roberta",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "weak-cot": {
            "data_path": "experiments/itl-explanation/synthetic-cot/request_data/neg_demo.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "roberta",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "zero-cot": {
            "data_path": "experiments/itl-explanation/synthetic-cot/request_data/zero_cot.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "roberta",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
    }
    drawer.draw(PATH_DICT, save_path='experiments/itl-explanation/synthetic-cot/svg/result.svg', print_split_cor=True, draw_group=True,             
                task_config=read_yaml("config/task_config.yaml"), 
                model_config=read_yaml("config/model_config.yaml"), 
                figure_type="plot",
                represent_config=read_yaml("config/represent_config.yaml"),
                origin_data=origin_data)
    
main()