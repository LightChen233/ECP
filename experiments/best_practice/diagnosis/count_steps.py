import json
import os
import re
import fire
from tqdm import tqdm
from utils.tools import read_jsonl, write_jsonl

def count_steps(text):
    """
    Heuristic to count steps in a text.
    Matches patterns like '1. ', 'Step 1:', '- ', etc.
    """
    if not text or not isinstance(text, str):
        return 0

    # Pattern 1: Numbered lists like "1. ", "2) ", "(3) " at the start of a line
    numbered_steps = re.findall(r'^\s*[\(\[]?\d+[\.\)\s\]]', text, re.MULTILINE)

    # Pattern 2: "Step X:" or "Phase X:"
    keyword_steps = re.findall(r'^\s*(?:Step|Phase|步骤|第)\s*\d+[:：\s]', text, re.MULTILINE | re.IGNORECASE)

    # Take the maximum or combine. Usually numbered lists are the most reliable indicator.
    max_step = max(len(numbered_steps), len(keyword_steps))
    if max_step < 2:
        if "\n\n" in text:
            max_step = len(text.split("\n\n"))
        elif "\n" in text:
            max_step = len(text.split("\n"))
        elif ". " in text:
            max_step = len(text.split(". "))
        else:
            max_step = 1
    return max_step

def run(input_path="experiments/best_practice/diagnosis/request_data/new/gpt-4o.jsonl",
        output_path="experiments/best_practice/diagnosis/request_data/new/gpt-4o_with_steps.jsonl"):

    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        return

    print(f"Reading {input_path}...")
    data = read_jsonl(input_path)

    print("Counting steps for each response...")
    for item in tqdm(data):
        try:
            # According to analyze.py, the text is in item['pred'][-1]["content"][0]["text"]
            # or it might be in item['response'] depending on the tool version.
            # We'll check both common locations.
            text = ""
            if 'response' in item:
                text = item['response']
            elif 'pred' in item and len(item['pred']) > 0:
                text = item['pred'][-1]["content"][0]["text"]

            item["origin"]['plan_num'] = count_steps(text)
            item["origin"]['operation_num'] = 1
            # item["origin"]['answer'] = item["origin"].get('Right Option', '')
            # item["origin"]["id"] = "diagnosis-arena-" + item.get("id", "")
        except Exception as e:
            item["origin"]['plan_num'] = 0
            # print(f"Error processing item: {e}")

    write_jsonl(output_path, data, "w")
    print(f"Annotated file saved to {output_path}")

    # Optional: print summary
    counts = [item["origin"]['plan_num'] for item in data]
    if counts:
        print(f"Summary: Avg steps: {sum(counts)/len(counts):.2f}, Max steps: {max(counts)}")

if __name__ == "__main__":
    fire.Fire(run)
