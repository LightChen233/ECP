'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-04-27 14:10:06
LastEditTime: 2025-04-27 20:05:08
Description: 

'''
from utils.drawer_tool import PlotDrawer, PlotDrawerMultiTask
from utils.tools import read_jsonl, read_yaml




def main():
    drawer = PlotDrawerMultiTask()
    PATH_DICT = {
        "random-icl-1": {
            "data_path": "experiments/itl-exploration/diversity/request_data/random-icl/gpt35-tp-01.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "random-icl-2": {
            "data_path": "experiments/itl-exploration/diversity/request_data/random-icl/gpt35-tp-02.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "random-icl-3": {
            "data_path": "experiments/itl-exploration/diversity/request_data/random-icl/gpt35-tp-08.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "static-icl-1": {
            "data_path": "experiments/itl-exploration/diversity/request_data/ds-icl/gpt35-tp-01.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "static-icl-2": {
            "data_path": "experiments/itl-exploration/diversity/request_data/ds-icl/gpt35-tp-02.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "static-icl-3": {
            "data_path": "experiments/itl-exploration/diversity/request_data/ds-icl/gpt35-tp-08.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "dynamic-icl-1": {
            "data_path": "experiments/itl-exploration/diversity/request_data/sd-icl/gpt35-tp-01.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "dynamic-icl-2": {
            "data_path": "experiments/itl-exploration/diversity/request_data/sd-icl/gpt35-tp-02.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "dynamic-icl-3": {
            "data_path": "experiments/itl-exploration/diversity/request_data/sd-icl/gpt35-tp-08.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
    }
    origin_data = read_jsonl("data/all_data.jsonl")
    task_config = read_yaml("config/task_config.yaml")
    model_config = read_yaml("config/model_config.yaml")
    represent_config = read_yaml("config/represent_config.yaml")
    drawer.draw(PATH_DICT, save_path='', print_split_cor=True, draw_flag=True,
                origin_data=origin_data,
                task_config=task_config,
                model_config=model_config,
                figure_type="plot",
                represent_config=represent_config,)
    
main()