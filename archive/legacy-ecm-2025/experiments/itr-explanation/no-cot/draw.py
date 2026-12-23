'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-04-16 14:33:00
LastEditTime: 2025-04-26 13:03:05
Description: 

'''
from utils.drawer_tool import PlotDrawerMultiTask
from utils.tools import read_jsonl, read_yaml


def main():
    origin_data = read_jsonl("data/all_data.jsonl")
    drawer = PlotDrawerMultiTask()
    model = "gpt-3.5-turbo"
    
    PATH_DICT = {
        
        "zero-cot": {
            "data_path": f"experiments/theory-verification/itr-verification/request_data/{model}.jsonl",
            "enable_cot": True,
            "reason_model": f"{model}",
            "represent_model": "bge",
            "print_mode": "task",
            "task_name": "auto",
            # "framework_name": "scaling",
            "draw_mode": "split",
            "framework_name": "ecm",
        },
        "no-cot": {
            "data_path": f"experiments/itr-explanation/no-cot/request_data/{model}.jsonl",
            "enable_cot": False,
            "reason_model": f"{model}",
            "represent_model": "bge",
            "print_mode": "task",
            "task_name": "auto",
            "draw_mode": "split",
            # "framework_name": "scaling",
            "framework_name": "ecm",
        },
    }
    task_config = read_yaml("config/task_config.yaml")
    model_config = read_yaml("config/model_config.yaml")
    drawer.draw(PATH_DICT,
                save_path='experiments/itr-explanation/no-cot/svg/result.svg',
                figure_type="histplot",
                # draw_flag=False,
                print_split_cor=True,
                task_config=task_config,
                model_config=model_config,
                origin_data=origin_data)
    
main()