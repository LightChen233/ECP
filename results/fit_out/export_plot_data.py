import pandas as pd
import json
import os

files = {
    "ECP_Overall": "binned_curve_ecp_overall_C.csv",
    "BERT_MLP": "binned_curve_bert_mlp_C.csv",
    "Length_MLP": "binned_curve_length_mlp_C.csv",
    "Random": "binned_curve_random_C.csv"
}

all_df = []
json_data = {}

for model_name, file_name in files.items():
    if not os.path.exists(file_name):
        print(f"Warning: {file_name} not found.")
        continue
        
    df = pd.read_csv(file_name)
    df = df.sort_values(by="pmean_bin")
    
    # 增加模型标识列给 CSV 使用
    df_csv = df.copy()
    df_csv.insert(0, 'Model', model_name)
    all_df.append(df_csv)
    
    # 提取画图真正用到的核心数据存为 JSON
    json_data[model_name] = {
        "bin_left": df["bin_left"].tolist() if "bin_left" in df else [],
        "bin_right": df["bin_right"].tolist() if "bin_right" in df else [],
        "predicted_accuracy": df["pmean_bin"].tolist(),
        "true_accuracy": df["acc_bin"].tolist(),
        "sample_size": df["n"].tolist()
    }

# 保存合并后的 CSV
combined_df = pd.concat(all_df, ignore_index=True)
combined_csv_path = "plot_data_combined.csv"
combined_df.to_csv(combined_csv_path, index=False)
print(f"Saved combined CSV to {combined_csv_path}")

# 保存 JSON
json_path = "plot_data_combined.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(json_data, f, indent=4)
print(f"Saved combined JSON to {json_path}")
