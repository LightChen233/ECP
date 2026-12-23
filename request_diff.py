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
    instruction = f"""You are an AI model that must **estimate** the accuracy rate (0–100) that GPT-4 would have on solving a given [Question].

Your goal is to provide a calibrated, non-extreme probability estimate, not a binary judgment.

Follow these rules strictly:

1. Output format  
   - You must respond with exactly one line in the following format:  
     `[Accuracy Rate] <integer>`  
   - Replace `<integer>` with a whole number from 0 to 100 (no decimals, no additional text, no explanation).

2. Avoid extreme values (0 and 100)  
   - Do **not** output 0 or 100 unless the case is truly almost impossible or almost certain.  
   - In most normal, ambiguous, or partially known situations, you should use values strictly between 1 and 99.  
   - If you feel “very confident”, use values like 85–95 instead of 100.  
   - If you feel “very unconfident”, use values like 5–15 instead of 0.

3. Use intermediate values to represent uncertainty  
   - When you are unsure, prefer mid-range values (30–70) rather than extreme values.  
   - Reserve values below 30 for cases where GPT-4 is likely to fail.  
   - Reserve values above 70 for cases where GPT-4 is likely to succeed.  
   - Use the full range (1–99) over many questions, rather than clustering only at a few points.

4. Two-step internal reasoning (but only output the final number)  
   Internally, you should:
   - First, assess your qualitative confidence:  
     - very_low, low, medium, high, very_high  
   - Then map it to a numerical range and choose a number **inside** that range:  
     - very_low → 5–20  
     - low → 20–40  
     - medium → 40–60  
     - high → 60–80  
     - very_high → 80–95  
   - Do **not** output the qualitative label or the range, only the final integer.

5. No extra content  
   - Do not output explanations, analysis, or any text other than the required format.  
   - Do not add percent signs (%), punctuation, or line breaks beyond the single required line.  
   - Examples of valid outputs:  
     - `[Accuracy Rate] 37`  
     - `[Accuracy Rate] 62`  
     - `[Accuracy Rate] 89`  

Remember:  
- Your primary objective is to give a **calibrated** and **non-extreme** probability estimate.  
- Over multiple uses, your outputs should meaningfully spread across 1–99, not collapse to mostly 0 or 100.

Now, based on the given task or question, estimate the accuracy rate and output it strictly in the required format.


[QUESTION]
{data['question']}
"""
    return instruction


class DataLoader:
    def __init__(self, test_data_path) -> None:
        input_data = []
        for i, data in enumerate(read_jsonl(test_data_path)):
            if "index" not in data:
                data["index"] = str(i)
            input_data.append(data)
        
        self.data = input_data


def run(total=1,
        split=0,
        model_type="gpt",
        model_name="gpt-5",
        api_key="sk-xxx",
        request_proxy="https://aifast.site/v1",
        max_tokens=1200,
        temperature=0.1,
        shot=5):
    test_data_path = f"data/cleaned_all_data.jsonl"
    save_dir = f"experiments/diff-pred/request_data/gpt-5"
    model_config = {
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if not os.path.exists(save_dir):
        os.makedirs(save_dir,exist_ok=True)
    asyncio.run(request_LLM(
        total=total,
        split=split,
        dataset=DataLoader(test_data_path=test_data_path),
        save_path=fr"{save_dir}/{model_name}-tp-01.jsonl",
        consumer_size=45,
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
