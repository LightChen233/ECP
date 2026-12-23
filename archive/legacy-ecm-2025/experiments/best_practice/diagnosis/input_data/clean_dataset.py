from utils.tools import read_jsonl
from tqdm import tqdm
data_list = read_jsonl("experiments/best_practice/diagnosis/input_data/dataset.jsonl")
output_data_list = []
for data in tqdm(data_list):
    temp_data = {
        "id": data["id"],
        "question": "",
    }
    
    if "Case Information" in data:
        option_str = '\n'.join([f"({key}) {data['options'][key]}" for key in data['options']])
        prompt = "===== QUERY =====\n"
        prompt += f"[Case Information]: {data['Case Information']}\n"
        prompt += f"[Physical Examination]: {data['Physical Examination']}\n"
        prompt += f"[Diagnostic Tests]: {data['Diagnostic Tests']}\n"
        prompt += f"[Options]: \n{option_str}\n"
        temp_data["question"] = prompt
        temp_data["options"] = data["options"]
        temp_data["answer"] = data["answer"]
        temp_data["plan_num"] = data["plan_num"]
        temp_data["operation_num"] = data["operation_num"]
        temp_data["task"] = "diagnosis-arena"
    elif "medical-hle" in data["id"]:
        
        option_dict = {key: data["options"][key] for key in data["options"] if data["options"][key] is not None}
        option_str = '\n'.join([f"({key}) {option_dict[key]}" for key in option_dict])
        prompt = "===== QUERY =====\n"
        prompt += f"[Question]: {data['question']}\n"
        prompt += f"[Options]: \n{option_str}\n"
        temp_data["question"] = prompt
        temp_data["options"] = option_dict
        temp_data["answer"] = data["answer_idx"]
        temp_data["task"] = "medical-hle"
    elif "symptom-to-diagnosis" in data["id"]:
        temp_data["question"] = data["question"]
        temp_data["answer"] = data["answer"]
        temp_data["task"] = "symptom-to-diagnosis"
    output_data_list.append(temp_data)
from utils.tools import write_jsonl
write_jsonl("experiments/best_practice/diagnosis/input_data/clean_dataset.jsonl", output_data_list, "w")