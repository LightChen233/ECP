'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-01-16 21:14:05
LastEditTime: 2025-04-29 17:20:18
Description: 

'''
from utils.drawer_tool import PlotDrawer, PlotDrawerMultiTask
from utils.tools import read_jsonl, read_yaml




def main():
    drawer = PlotDrawerMultiTask()
    drawer.MIN_SAMPLE_SIZE = 0.1
    PATH_DICT = {
        "pos-itl": {
            "data_path": "experiments/itl-exploration/few-shot/request_data/random-itl-bge.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "bge",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "reverse-itl": {
            "data_path": "experiments/itl-exploration/few-shot/request_data/reverse-itl-bge.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "bge",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "zero-itr": {
            "data_path": "experiments/itl-exploration/few-shot/request_data/zero_cot.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "bge",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "neg-itl": {
            "data_path": "experiments/itl-exploration/few-shot/request_data/negtive-itl-bge.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "bge",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
    }
    drawer.draw(PATH_DICT, save_path='experiments/itl-exploration/few-shot/svg/result.svg', print_split_cor=True, draw_group=True, task_config=read_yaml("config/task_config.yaml"), 
        model_config=read_yaml("config/model_config.yaml"), 
        figure_type="plot",
        represent_config=read_yaml("config/represent_config.yaml"),
        origin_data=read_jsonl("data/all_data.jsonl"),
        skip_zero=True)
    
main()