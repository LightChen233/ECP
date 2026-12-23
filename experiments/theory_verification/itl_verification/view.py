from utils.tools import read_jsonl, write_jsonl


data_list = read_jsonl("experiments/theory_verification/itl_verification/request_data/gpt-3.5-turbo.jsonl")
for i, data in enumerate(data_list):
    if i > 10:
        break
    write_jsonl("experiments/theory_verification/itl_verification/request_data/gpt-3.5-turbo-sample.jsonl", [data], mode="a")