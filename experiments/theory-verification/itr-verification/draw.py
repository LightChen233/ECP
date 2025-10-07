'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-04-16 14:33:00
LastEditTime: 2025-04-29 10:23:31
Description: 

'''
import fire
from utils.drawer_tool import PlotDrawerMultiTask
from utils.tools import read_jsonl, read_yaml


def main(model = "gpt-3.5-turbo"):
    origin_data = read_jsonl("data/all_data.jsonl")
    drawer = PlotDrawerMultiTask()
    
    PATH_DICT = {
        f"{model}-zero-cot": {
            "data_path": f"experiments/theory-verification/itr-verification/request_data/{model}.jsonl",
            "enable_cot": True,
            "reason_model": f"{model}",
            "represent_model": "bge",
            "print_mode": "task",
            "task_name": "auto",
            # "framework_name": "scaling",
            "draw_mode": "unified",
            "framework_name": "ecm",
        },
    }
    task_config = read_yaml("config/task_config.yaml")
    model_config = read_yaml("config/model_config.yaml")
    drawer.draw(
        PATH_DICT,
        save_path=f'experiments/theory-verification/itr-verification/svg/{model}.svg',
        figure_type="plot",
        task_config=task_config,
        model_config=model_config,
        origin_data=origin_data
    )
    
fire.Fire(main)