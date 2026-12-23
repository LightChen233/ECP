import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import os

# 设置绘图风格
sns.set_theme(style="ticks", palette="pastel")

def draw_combined_boxplot(data_dict, title="Comparison", ylabel="Value", save_path=None):
    """
    输入多个 list 的字典，绘制合并后的 boxplot
    """
    plt.figure(figsize=(10, 6))

    # 准备数据并转换为长格式
    df_list = []
    for label, data in data_dict.items():
        df_list.append(pd.DataFrame({'Group': label, 'Value': data}))
    df_melted = pd.concat(df_list, ignore_index=True)

    # 绘制箱线图
    ax = sns.boxplot(x='Group', y='Value', data=df_melted, palette="Set3", width=0.5)
    # 添加散点以查看数据具体分布
    sns.stripplot(x='Group', y='Value', data=df_melted, color=".3", size=5, alpha=0.6)

    plt.title(title, fontsize=14, pad=20)
    plt.ylabel(ylabel, fontsize=12)
    plt.xlabel("") # 移除 x 轴标题
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Successfully saved to: {save_path}")

    plt.show()

if __name__ == "__main__":
    # --- Data Definition ---
    ood_tasks_mse = [0.001067477, 0.00297152, 0.001838778, 0.003274962, 0.001116042, 0.002559846, 0.002138104, 0.00332583]
    ood_tasks_mae = [0.023460766, 0.0413297, 0.032780559, 0.05070362, 0.026248819, 0.0416368, 0.036026711, 0.050574662]
    ood_tasks_r2 = [0.943471963, 0.849338334, 0.903851805, 0.87126, 0.978961254, 0.9331184, 0.913333626, 0.89970073]

    ood_llms_mse = [0.003109, 0.002807, 0.001957, 0.00074, 0.00162, 0.001239, 0.001615, 0.0007]
    ood_llms_mae = [0.047716, 0.04815, 0.032225, 0.020267, 0.033278, 0.030199, 0.033252, 0.019917]
    ood_llms_r2 = [0.928261, 0.941053, 0.908702, 0.978812, 0.963558, 0.976495, 0.963643, 0.979942]

    in_domain_mse = [0.000113, 0.000342, 0.000113, 0.000166, 0.000105, 0.000077, 0.000077, 0.000532]
    in_domain_mae = [0.007981, 0.015322, 0.006924, 0.008319, 0.007803, 0.005927, 0.005927, 0.017423]
    in_domain_r2 = [0.995196, 0.990067, 0.994475, 0.992722, 0.995356, 0.996699, 0.996699, 0.975361]

    # --- Combined Plots ---
    output_dir = "experiments/theory_verification/itl_verification/svg-combined"

    # MSE Combined
    mse_data = {
        "In-domain": in_domain_mse,
        "OOD-Tasks": ood_tasks_mse,
        "OOD-LLMs": ood_llms_mse
    }
    draw_combined_boxplot(mse_data, title="MSE Comparison", ylabel="MSE Value",
                         save_path=os.path.join(output_dir, "mse_combined.svg"))

    # MAE Combined
    mae_data = {
        "In-domain": in_domain_mae,
        "OOD-Tasks": ood_tasks_mae,
        "OOD-LLMs": ood_llms_mae
    }
    draw_combined_boxplot(mae_data, title="MAE Comparison", ylabel="MAE Value",
                         save_path=os.path.join(output_dir, "mae_combined.svg"))

    # R2 Combined
    r2_data = {
        "In-domain": in_domain_r2,
        "OOD-Tasks": ood_tasks_r2,
        "OOD-LLMs": ood_llms_r2
    }
    draw_combined_boxplot(r2_data, title="R2 Comparison", ylabel="R2 Score",
                         save_path=os.path.join(output_dir, "r2_combined.svg"))
