'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-04-16 14:33:00
LastEditTime: 2025-04-29 12:55:11
Description: 

'''
import fire
from utils.drawer_tool import PlotDrawerMultiTask
from utils.tools import read_jsonl, read_yaml


def main(model = "gpt-3.5-turbo",
         represent_model = "bge",
         distance_model = "projection"):
    
    drawer = PlotDrawerMultiTask()
    drawer.SAMPLE_INTERVAL = 8
    origin_data = read_jsonl("data/all_data.jsonl")
    distance_data = read_jsonl(f"experiments/theory-verification/itl-verification/map/{represent_model}_{distance_model}.jsonl")
    PATH_DICT = {
        f"{model}-{represent_model}-{distance_model}-few-cot": {
            "data_path": f"experiments/theory-verification/itl-verification/request_data/{model}.jsonl",
            "enable_cot": True,
            "reason_model": f"{model}",
            "represent_model": represent_model,
            "print_mode": "task",
            "task_name": "auto",
            # "framework_name": "scaling",
            "framework_name": "ecm",
            "draw_mode": "unified"
        },
    }
    task_config = read_yaml("config/task_config.yaml")
    model_config = read_yaml("config/model_config.yaml")
    represent_config = read_yaml("config/represent_config.yaml")
    drawer.draw(PATH_DICT,
                save_path=f'experiments/theory-verification/itl-verification/svg/{model}-{represent_model}-{distance_model}.svg',
                task_config=task_config,
                model_config=model_config,
                figure_type="plot",
                represent_config=represent_config,
                origin_data=origin_data,
                context_data=distance_data)

if __name__ == "__main__":
    fire.Fire(main)