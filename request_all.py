import asyncio
from functools import partial
import os
import random
import re
import fire

from utils.request_tool import request_LLM
from utils.tools import read_jsonl

random.seed(42)


def create_prompt(data, prompt_config):
    instruction = f""""""
    instruction += f"""=====EXAMPLE=====\n\n[QUESTION]\nRon is part of a book club that allows each member to take a turn picking a new book every week. The club is made up of three couples and five single people along with Ron and his wife. How many times a year does Ron get to pick a new book?\n[ANSWER]\nThere are 3 couples in the club, so there are 3 * 2 = <<3*2=6>>6 people in couples in the club.\nAlong with the singles and Ron and his wife, there are 6 + 5 + 2 = <<6+5+2=13>>13 people in the book club.\nThere are 52 weeks in a year, so Ron gets to pick a new book 52 / 13 = <<52/13=4>>4 times a year.\n#### 4\n\n[QUESTION]\nThe government donated tons of sand to four Cities. City A received 16 1/2 tons of sand, City B received 26 tons of sand, and City C received 24 1/2 tons of sand. The supplier lost the data for City D; however, they know the total for all four cities was 95 tons. How many tons of sand did City D receive?\n[ANSWER]\nThe total tons of sand donated to City A and City C is 16 1/2 + 24 1/2 = 41.\nThe total tons of sand donated to City A, City B, and City C is 41 + 26 = <<41+26=67>>67.\nTherefore, City D received 95 - 67 = <<95-67=28>>28 tons of sand.\n#### 28\n\n[QUESTION]\nKat gets a 95% on her first math test and an 80% on her second math test. If she wants an average grade of at least 90% in her math class, what does she need to get on her third final math test?\n[ANSWER]\nLet x = the percent needed on her third math test\n(95 + 80 + x)/3 = 90\n(95 + 80 + x) = 270\nx = 270 - 95 - 80\nx = <<95=95>>95\n#### 95\n\n=====QUERY=====\n\n[QUESTION]
{data['question']}"""
    return instruction


class DataLoader:
    def __init__(self, test_data_path, train_data, shot) -> None:
        input_data = []
        for i, data in enumerate(read_jsonl(test_data_path)):
            if "index" not in data:
                data["index"] = str(i)
            del data["embed"]
            data["request_list"] = []
            for d in data["demo_list"][:shot]:
                data["request_list"].append(train_data[int(d["index"])])
            data["demo_list"] = data["demo_list"][:shot]
            input_data.append(data)
        
        self.data = input_data


def run(total=1,
        split=0,
        data_name="biggsm",
        model_type="gpt",
        model_name="gpt-3.5-turbo",
        api_key="sk-xxx",
        request_proxy=True,
        max_tokens=1200,
        temperature=0.1,
        shot=5):
    test_data_path = f"semantic/bert_embed/{data_name}_test.jsonl"
    save_dir = f"experiments/itl-explanation/different_embedder/request_data/{data_name}-bert"
    if data_name == "biggsm":
        train_data = read_jsonl(f"data/gsm8k/train.jsonl")
    else:
        train_data = read_jsonl(f"data/{data_name}/train.jsonl")
    model_config = {
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if not os.path.exists(save_dir):
        os.makedirs(save_dir,exist_ok=True)
    asyncio.run(request_LLM(
        total=total,
        split=split,
        dataset=DataLoader(test_data_path=test_data_path, train_data=train_data, shot=shot),
        save_path=fr"{save_dir}/{model_name}-{shot}-tp-08.jsonl",
        consumer_size=25,
        create_prompt_fn=partial(create_prompt, prompt_config=None),
        model_type=model_type,
        model_name=model_name,
        api_key=api_key,
        enable_multi_turn = False,
        request_proxy=request_proxy,
        return_origin=True,
        model_config=model_config
        ))

if __name__ == "__main__":
    fire.Fire(run)
