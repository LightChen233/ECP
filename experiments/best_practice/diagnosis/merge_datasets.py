import json
from datasets import load_dataset
import os

def merge_datasets():
    output_file = "experiments/best_practice/diagnosis/input_data/dataset.jsonl"
    local_file = "experiments/best_practice/diagnosis/request_data/gpt-4o_with_steps_2.jsonl"

    with open(output_file, 'w', encoding='utf-8') as f_out:
        # 1. Process local file - extract "origin" field
        print(f"Processing local file: {local_file}")
        if os.path.exists(local_file):
            with open(local_file, 'r', encoding='utf-8') as f_in:
                for line in f_in:
                    try:
                        data = json.loads(line)
                        if "origin" in data:
                            data["origin"]["id"] = "diagnosis-arena-" + data.get("index", "")
                            f_out.write(json.dumps(data["origin"], ensure_ascii=False) + '\n')
                    except Exception as e:
                        print(f"Error processing line in local file: {e}")
        else:
            print(f"Warning: Local file not found at {local_file}")

        # 2. Process meoconxinhxan/Medical-Eval-HumanityLastExam
        print("Processing meoconxinhxan/Medical-Eval-HumanityLastExam")
        try:
            ds1 = load_dataset('meoconxinhxan/Medical-Eval-HumanityLastExam', split='train')
            for i, item in enumerate(ds1):
                # Assuming the user wants the raw dictionary as the "origin" data
                item["id"] = "medical-hle-" + str(i)
                f_out.write(json.dumps(dict(item), ensure_ascii=False) + '\n')
        except Exception as e:
            print(f"Error loading Medical-Eval-HumanityLastExam: {e}")

        # 3. Process gretelai/symptom_to_diagnosis
        print("Processing gretelai/symptom_to_diagnosis")
        try:
            ds2 = load_dataset('gretelai/symptom_to_diagnosis', split='train')
            for i, item in enumerate(ds2):
                # Assuming the user wants the raw dictionary as the "origin" data
                item["id"] = "symptom-to-diagnosis-" + str(i)
                f_out.write(json.dumps(dict(item), ensure_ascii=False) + '\n')
        except Exception as e:
            print(f"Error loading symptom_to_diagnosis: {e}")

    print(f"Successfully created {output_file}")

if __name__ == "__main__":
    merge_datasets()
