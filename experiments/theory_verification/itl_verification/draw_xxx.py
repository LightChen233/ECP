import numpy as np
import seaborn as sns
sns.set_theme(style="ticks", palette="pastel")
valid_mse = [0.00105167, 0.00148461, 0.002894177,
0.004020918,
0.004461241,
0.001678808]
mse = [0.001067477,
0.00297152,
0.001838778,
0.003274962,
0.001116042,
0.002559846]
mae = [0.023460766,
0.0413297,
0.032780559,
0.05070362,
0.026248819,
0.0416368]
r2 = [0.943471963,
0.849338334,
0.903851805,
0.87126,
0.978961254,
0.9331184]
# draw boxplot
import matplotlib.pyplot as plt
import pandas as pd
data = {
    "Valid-MSE": valid_mse,
    "Test-MSE": mse,
    "Test-MAE": mae,
    "Test-R2": r2
}
df = pd.DataFrame(data)

def draw_box(data, key="Valid-MSE"):
    # 与随机MSE对比，要求画出显著性标记，计算P值
    plt.figure(figsize=(10, 6))
    if "MSE" in key:
        random_data_1 = np.random.rand(len(data[key]),120)
        random_data_2 = np.random.rand(len(data[key]),120)
        random_mse = np.square(random_data_1 - random_data_2).sum(axis=1) / 120.0
        data["Random-MSE"] = random_mse
    
        data = [data[key], data["Random-MSE"]]
    elif "MAE" in key:
        random_data_1 = np.random.rand(len(data[key]),120)
        random_data_2 = np.random.rand(len(data[key]),120)
        random_mae = np.abs(random_data_1 - random_data_2).sum(axis=1) / 120.0
        data["Random-MAE"] = random_mae
    
        data = [data[key], data["Random-MAE"]]
    elif "R2" in key:
        random_data_1 = np.random.rand(len(data[key]),120)
        random_data_2 = np.random.rand(len(data[key]),120)
        ss_res = np.square(random_data_1 - random_data_2).sum(axis=1)
        ss_tot = np.square(random_data_1 - random_data_1.mean(axis=1, keepdims=True)).sum(axis=1)
        random_r2 = 1 - ss_res / ss_tot
        data["Random-R2"] = random_r2
    
        data = [data[key], data["Random-R2"]]
    from scipy import stats
    t_stat, p_value = stats.ttest_ind(data[0], data[1], equal_var=False)
    print(f"t: {t_stat}; P-value: {p_value}")
    boxplot = sns.boxplot(data=data, palette="Set3")
    boxplot.set_title("MSE Comparison with Significance")
    boxplot.set_ylabel("MSE Value")
    # 添加显著性标记
    # from statannot import add_stat_annotation
    # add_stat_annotation(boxplot, data=data, box_pairs=[("Valid-MSE", "Random-MSE")],
                        # test='t-test_ind', text_format='star', loc='inside', verbose=2)
    plt.grid(axis='y')
    plt.savefig(f"experiments/theory_verification/itl_verification/svg/{key}_mse_comparison_significance.svg")
    plt.show()
    return data

draw_box(df, key="Valid-MSE")
draw_box(df, key="Test-MSE")
draw_box(df, key="Test-MAE")
draw_box(df, key="Test-R2")
# plt.figure(figsize=(10, 6))
# boxplot = sns.boxplot(data=df[["Valid-MSE", "Test-MSE"]], palette="Set2")
# boxplot.set_title("MSE Comparison")
# boxplot.set_ylabel("MSE Value")
# plt.grid(axis='y')
# plt.savefig("experiments/theory_verification/itl_verification/svg/mse_comparison.svg")
# plt.show()
# plt.figure(figsize=(10, 6))
# boxplot = sns.boxplot(data=df[["Test-MAE"]], palette="Set3")
# boxplot.set_title("MAE Comparison")
# boxplot.set_ylabel("Value")
# plt.grid(axis='y')
# plt.savefig("experiments/theory_verification/itl_verification/svg/mae_comparison.svg")
# plt.show()
# plt.figure(figsize=(10, 6))
# boxplot = sns.boxplot(data=df[["Test-R2"]], palette="Set1")
# boxplot.set_title("R2 Comparison")
# boxplot.set_ylabel("R2 Value")
# plt.grid(axis='y')
# plt.savefig("experiments/theory_verification/itl_verification/svg/r2_comparison.svg")
# plt.show()