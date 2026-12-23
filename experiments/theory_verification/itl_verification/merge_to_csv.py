# merge "experiments/theory_verification/itl_verification/request_data/deepseek-r1-250120.jsonl experiments/theory_verification/itl_verification/request_data/gemini-1.5-flash.jsonl experiments/theory_verification/itl_verification/request_data/gemini-2.0-flash.jsonl experiments/theory_verification/itl_verification/request_data/gpt-3.5-turbo copy.jsonl experiments/theory_verification/itl_verification/request_data/gpt-3.5-turbo.jsonl experiments/theory_verification/itl_verification/request_data/gpt-4o-mini.jsonl experiments/theory_verification/itl_verification/request_data/gpt-4o.jsonl" into a csv file
import json
import pandas as pd
import os

from tqdm import tqdm
from utils.tools import read_jsonl

def merge_to_csv(input_files, output_file):
    # merge same index data
    merged_data = {}
    for file in tqdm(input_files):
        data = read_jsonl(file)
        model_name = os.path.basename(file).split("_zero-cot_param.jsonl")[0]
        for entry in data:
            index = entry['index']
            if index not in merged_data:
                merged_data[index] = {}
            # Merge all key-value pairs from the entry into the merged_data
            for key, value in entry.items():
                if key == "C":
                    key = f"{model_name}_C"
                if key != 'index':  # Avoid duplicating the index
                    merged_data[index][key] = value
    # save to csv
    df = pd.DataFrame.from_dict(merged_data, orient='index')
    df.to_csv(output_file, index_label='index')

if __name__ == "__main__":
    input_files = [
        "experiments/theory_verification/itl_verification/param/deepseek-r1-250120-zero-cot_param.jsonl",
        "experiments/theory_verification/itl_verification/param/gemini-1.5-flash-zero-cot_param.jsonl",
        "experiments/theory_verification/itl_verification/param/gemini-2.0-flash-zero-cot_param.jsonl",
        "experiments/theory_verification/itl_verification/param/gpt-3.5-turbo-zero-cot_param.jsonl",
        "experiments/theory_verification/itl_verification/param/gpt-4o-mini-zero-cot_param.jsonl",
        "experiments/theory_verification/itl_verification/param/gpt-4o-zero-cot_param.jsonl",
        "experiments/theory_verification/itl_verification/param/qwen2.5-32b-instruct-zero-cot_param.jsonl",
        "experiments/theory_verification/itl_verification/param/qwen3-32b-zero-cot_param.jsonl",
        "experiments/theory_verification/itl_verification/param/deepseek-v3.1-zero-cot_param.jsonl",
        "experiments/theory_verification/itl_verification/param/claude-sonnet-4-20250514-zero-cot_param.jsonl"
    ]
    output_file = "experiments/theory_verification/itl_verification/merged_output.csv"
    merge_to_csv(input_files, output_file)