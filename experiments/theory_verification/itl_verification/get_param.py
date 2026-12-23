'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-04-16 14:33:00
LastEditTime: 2025-04-29 10:23:31
Description: 

'''
import fire
from tqdm import tqdm
from utils.acc_calculator import AutoCorrectCalculator
from utils.drawer_tool import PlotDrawerMultiTask
from utils.power_calculator import AutoPowerCalculator
from utils.request_tool import RequestOutput
from utils.tools import read_jsonl, read_yaml, write_jsonl
import os

def main(model = "deepseek-r1-250120"):
    origin_data = read_jsonl("data/all_data.jsonl")
    drawer = PlotDrawerMultiTask()
    
    PATH_DICT = {
        f"{model}-zero-cot": {
            # "data_path": f"experiments/theory-verification/itl-verification/request_data/{model}.jsonl",
            "data_path": f"/Volumes/Mac DS/Users/mac/Documents/Data/private_code/ECM-PRIVATE/experiments/theory-verification/few-cot/request_data/all-test/{model}-5-tp-01.jsonl",
            "enable_cot": True,
            "reason_model": f"{model}",
            "represent_model": "bge",
            "print_mode": "task",
            "task_name": "auto",
            # "framework_name": "scaling",
            "draw_mode": "unified",
            "framework_name": "ecm",
        }
        # for model in ["gemini-1.5-flash", "gemini-2.0-flash", "gpt-3.5-turbo", "deepseek-r1-250120", "gpt-4o-mini", "gpt-4o"]
        for model in ["qwen3-32b", "qwen2.5-32b-instruct", "deepseek-v3.1", "claude-sonnet-4-20250514"]
    }
    task_config = read_yaml("config/task_config.yaml")
    model_config = read_yaml("config/model_config.yaml")
    distance_data = read_jsonl(f"experiments/theory_verification/itl_verification/map/bge_projection.jsonl")
    # drawer.draw(
    #     PATH_DICT,
    #     save_path=f'experiments/theory-verification/itr-verification/svg/{model}.svg',
    #     figure_type="plot",
    #     task_config=task_config,
    #     model_config=model_config,
    #     origin_data=origin_data
    # )
    for key in tqdm(PATH_DICT):
        
        correct_calculator = AutoCorrectCalculator()
        power_calculator = AutoPowerCalculator(
                            reason_model=PATH_DICT[key]["reason_model"],
                            represent_model=PATH_DICT[key]["represent_model"],
                            distance_model=PATH_DICT[key].get("distance_model", "projection"),
                            task_config=task_config,
                            model_config=model_config
                        )
        response_list = RequestOutput(
                    PATH_DICT[key]["data_path"],
                    auto_index=False,
                    origin_data=origin_data,
                    context_data=distance_data
                )
        
        
        res_list = drawer.calculate_p_acc(
            response_list,
            power_calculator,
            PATH_DICT[key]["enable_cot"],
            correct_calculator
        )
        for k in res_list:
            for item in res_list[k]:
                item["source"] = k
                write_jsonl(
                    f"experiments/theory_verification/itl_verification/param/{key}_param.jsonl",
                    [item],
                    "a",
                    enable_tqdm=False
                )
fire.Fire(main)