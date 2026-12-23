'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-04-23 13:55:50
LastEditTime: 2025-04-28 14:50:12
Description: 

'''
from utils.drawer_tool import PlotDrawer, PlotDrawerMultiTask
from utils.tools import read_jsonl, read_yaml




def main():
    drawer = PlotDrawerMultiTask()
    # drawer.SAMPLE_INTERVAL = 2.5
    PATH_DICT = {
        "skill-icl-cot": {
            "data_path": "experiments/itl-explanation/meta-recognition/request_data/skill-icl-cot.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "skill",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        "roberta-icl-cot": {
            "data_path": "experiments/itl-explanation/meta-recognition/request_data/random-icl-cot.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "bge",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
        
        "zero-cot": {
            "data_path": "experiments/itl-explanation/meta-recognition/request_data/zero_demo.jsonl",
            "enable_cot": True,
            "reason_model": "gpt-3.5-turbo",
            "represent_model": "bge",
            "task_name": "auto",
            "framework_name": "ecm",
            "draw_mode": "split"
        },
    }
    drawer.draw(
        PATH_DICT,
        save_path='experiments/itl-explanation/meta-recognition/svg/result.svg',
        print_split_cor=True,
        task_config=read_yaml("config/task_config.yaml"), 
        model_config=read_yaml("config/model_config.yaml"), 
        figure_type="lmplot",
        represent_config=read_yaml("config/represent_config.yaml"),
        origin_data=read_jsonl("data/all_data.jsonl"))
    
main()