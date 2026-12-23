import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
import os

# 设置绘图风格
sns.set_theme(style="ticks", palette="pastel")

def add_significance(ax, x1, x2, p_value, y_max):
    """
    在绘图区域添加显著性条形和星号
    """
    if p_value < 0.001:
        sig_text = "***"
    elif p_value < 0.01:
        sig_text = "**"
    elif p_value < 0.05:
        sig_text = "*"
    else:
        sig_text = "ns"

    # 标注线的高度：在最大值上方 5% 处
    h = y_max * 0.05
    y = y_max + h

    # 绘制显著性标注线
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], lw=1.5, c='black')
    # 绘制显著性文字
    ax.text((x1 + x2) * 0.5, y, sig_text, ha='center', va='bottom', color='black', fontsize=12)

def draw_comparison_boxplot(data1, data2, labels=["Group A", "Group B"], title="Comparison", ylabel="Value", save_path=None):
    """
    输入两个 list，绘制 boxplot 并标注显著性
    """
    plt.figure(figsize=(8, 6))

    # 准备数据并转换为长格式
    df = pd.DataFrame({labels[0]: data1, labels[1]: data2})
    df_melted = df.melt(var_name='Group', value_name='Value')

    # 绘制箱线图
    ax = sns.boxplot(x='Group', y='Value', data=df_melted, palette="Set3", width=0.5)
    # 添加散点以查看数据具体分布（小样本推荐）
    sns.stripplot(x='Group', y='Value', data=df_melted, color=".3", size=5, alpha=0.6)

    # 执行独立样本 t 检验 (Welch's t-test)
    t_stat, p_value = stats.ttest_ind(data1, data2, equal_var=False)
    print(f"[{title}] t-stat: {t_stat:.4f}, p-value: {p_value:.4e}")

    # 自动计算标注位置
    all_values = np.concatenate([data1, data2])
    y_max = all_values.max()
    add_significance(ax, 0, 1, p_value, y_max)

    plt.title(title, fontsize=14, pad=20)
    plt.ylabel(ylabel, fontsize=12)
    plt.xlabel("") # 移除 x 轴标题
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # 留出顶部空间显示星号
    plt.ylim(None, y_max * 1.25)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Successfully saved to: {save_path}")

    plt.show()

def generate_random_baseline(metric_type, size, dim=120):
    """
    生成对应指标的随机基准数据
    """
    r1 = np.random.rand(size, dim)
    r2 = np.random.rand(size, dim)

    if metric_type == "MSE":
        return np.square(r1 - r2).mean(axis=1)
    elif metric_type == "MAE":
        return np.abs(r1 - r2).mean(axis=1)
    elif metric_type == "R2":
        ss_res = np.square(r1 - r2).sum(axis=1)
        ss_tot = np.square(r1 - r1.mean(axis=1, keepdims=True)).sum(axis=1)
        return 1 - ss_res / ss_tot
    return np.random.rand(size)

def draw_comparison_with_random(test_mse, test_mae, test_r2, output_dir):
    """
    与随机基准对比并绘图
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    # 2. Test-MSE 对比
    random_mse_t = [0.112848, 0.089516, 0.127948, 0.115471, 0.204649, 0.149948, 0.091742, 0.094002]
    draw_comparison_boxplot(test_mse, random_mse_t,
                            labels=["Test-MSE", "Random-Baseline"],
                            title="Test-MSE vs Random Baseline",
                            ylabel="MSE Value",
                            save_path=os.path.join(output_dir, "test_mse_comparison.svg"))

    # 3. Test-MAE 对比
    random_mae = [0.281321, 0.23439, 0.311055, 0.282733, 0.394884, 0.359921, 0.262724, 0.23172]
    draw_comparison_boxplot(test_mae, random_mae,
                            labels=["Test-MAE", "Random-Baseline"],
                            title="Test-MAE vs Random Baseline",
                            ylabel="MAE Value",
                            save_path=os.path.join(output_dir, "test_mae_comparison.svg"))

    # 4. Test-R2 对比
    random_r2 = [-1.711337, -1.042225, -4.930627, -2.68866, -5.947849, -1.675671, -0.462372, -1.224852]
    draw_comparison_boxplot(test_r2, random_r2,
                            labels=["Test-R2", "Random-Baseline"],
                            title="Test-R2 vs Random Baseline",
                            ylabel="R2 Score",
                            save_path=os.path.join(output_dir, "test_r2_comparison.svg"))
if __name__ == "__main__":
    # --- 原始数据 ---
    # valid_mse = [0.00105167, 0.00148461, 0.002894177, 0.004020918, 0.004461241, 0.001678808, 0.002598571, 0.002979872]
    test_mse = [0.001067477, 0.00297152, 0.001838778, 0.003274962, 0.001116042, 0.002559846, 0.002138104, 0.00332583]
    test_mae = [0.023460766, 0.0413297, 0.032780559, 0.05070362, 0.026248819, 0.0416368, 0.036026711, 0.050574662]
    test_r2 = [0.943471963, 0.849338334, 0.903851805, 0.87126, 0.978961254, 0.9331184, 0.913333626, 0.89970073]
			
    # 输出路径
    output_dir = "experiments/theory_verification/itl_verification/svg-comparison-ood-tasks"
    draw_comparison_with_random(test_mse, test_mae, test_r2, output_dir)
    test_mse = [0.003109, 0.002807, 0.001957, 0.00074, 0.00162, 0.001239, 0.001615, 0.0007]
    test_mae = [0.047716, 0.04815, 0.032225, 0.020267, 0.033278, 0.030199, 0.033252, 0.019917]
    test_r2 = [0.928261, 0.941053, 0.908702, 0.978812, 0.963558, 0.976495, 0.963643, 0.979942]
    output_dir = "experiments/theory_verification/itl_verification/svg-comparison-ood-llms"
    draw_comparison_with_random(test_mse, test_mae, test_r2, output_dir)
    test_mse = [0.000113, 0.000342, 0.000113, 0.000166, 0.000105, 0.000077, 0.000077, 0.000532]
    test_mae = [0.007981, 0.015322, 0.006924, 0.008319, 0.007803, 0.005927, 0.005927, 0.017423]
    test_r2 = [0.995196, 0.990067, 0.994475, 0.992722, 0.995356, 0.996699, 0.996699, 0.975361]
    output_dir = "experiments/theory_verification/itl_verification/svg-comparison-in-domain"
    draw_comparison_with_random(test_mse, test_mae, test_r2, output_dir)