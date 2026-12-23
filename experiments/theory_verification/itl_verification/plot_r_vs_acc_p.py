import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# 读取CSV文件
csv_path = '/Volumes/Mac DS/Users/mac/Documents/Data/paper/ECP/experiments/theory_verification/itl_verification/merged_output.csv'
df = pd.read_csv(csv_path)

# 筛选BigGSM数据
biggsm_df = df[df['index'].str.contains('BigGSM', case=False, na=False)].copy()

print(f"找到 {len(biggsm_df)} 条BigGSM数据")

# 获取模型列（以_C结尾的列）
model_columns = [col for col in biggsm_df.columns if col.endswith('_C')]

# 创建图表
fig, ax = plt.subplots(figsize=(10, 6))

# 为每个模型绘制曲线
colors = plt.cm.tab10(np.linspace(0, 1, len(model_columns)))

for idx, model_col in enumerate(model_columns):
    # 提取模型名称
    model_name = model_col.replace('_param.jsonl_C', '').replace('-zero-cot', '')

    # 准备数据
    model_data = biggsm_df[['R', 'P', model_col]].dropna()

    if len(model_data) > 0:
        R = model_data['R'].values
        Acc = model_data[model_col].values
        P = model_data['P'].values

        # 按R排序
        sort_idx = np.argsort(R)
        R_sorted = R[sort_idx]
        P_sorted = P[sort_idx] * 0.2
        Acc_sorted = Acc[sort_idx] * 100  # 转换为百分比
        # Acc 从0-1分布在R+-1之间做Group
        temp_grouped_Acc = {}
        for i in range(len(Acc_sorted)):
            key = str(int(R_sorted[i]/0.5))
            if key not in temp_grouped_Acc:
                temp_grouped_Acc[key] = []
            temp_grouped_Acc[key].append(Acc_sorted[i])
        Grouped_Acc = np.array([np.mean(v) for k, v in temp_grouped_Acc.items() if len(v) > 5])
        Grouped_R = np.array([int(k)*0.5 for k, v in temp_grouped_Acc.items() if len(v) > 5])

        

        # 绘制Acc vs R曲线（实线）
        ax.plot(Grouped_R, Grouped_Acc, '-o', color=colors[idx],
                label=f'{model_name} (Acc)', linewidth=2, markersize=4, alpha=0.8)

        # 绘制P vs R曲线（虚线）
        ax.plot(R_sorted, P_sorted, '--s', color=colors[idx],
                label=f'{model_name} (P)', linewidth=1.5, markersize=3, alpha=0.6)

ax.set_xlabel('R (Reasoning Capability)', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy / Problem Difficulty', fontsize=12, fontweight='bold')
ax.set_title('BigGSM: R vs Acc and P', fontsize=14, fontweight='bold')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('/Volumes/Mac DS/Users/mac/Documents/Data/paper/ECP/experiments/theory_verification/itl_verification/r_vs_acc_p.svg',
            format='svg', dpi=300, bbox_inches='tight')
print(f"\n图表已保存到: r_vs_acc_p.svg")

# 计算整体的R²值
all_R = []
all_Acc = []
all_P = []

for model_col in model_columns:
    model_data = biggsm_df[['R', 'P', model_col]].dropna()
    if len(model_data) > 0:
        all_R.extend(model_data['R'].values)
        all_Acc.extend(model_data[model_col].values)
        all_P.extend(model_data['P'].values)

if len(all_R) > 0:
    # Acc vs R 的R²
    all_R_array = np.array(all_R).reshape(-1, 1)
    all_Acc_array = np.array(all_Acc)
    all_P_array = np.array(all_P)

    reg_acc = LinearRegression().fit(1/all_R_array**2, all_Acc_array)
    acc_pred = reg_acc.predict(1/all_R_array**2)
    r2_acc = r2_score(all_Acc_array, acc_pred)

    # P vs R 的R²
    reg_p = LinearRegression().fit(1/all_R_array**2, all_P_array)
    p_pred = reg_p.predict(1/all_R_array**2)
    r2_p = r2_score(all_P_array, p_pred)

    print("\n" + "="*60)
    print("拟合程度分析")
    print("="*60)
    print(f"R vs Acc 的 R² = {r2_acc:.4f}")
    print(f"R vs P 的 R² = {r2_p:.4f}")
    print(f"\nAcc线性回归方程: Acc = {reg_acc.coef_[0]:.4f} * R + {reg_acc.intercept_:.4f}")
    print(f"P线性回归方程: P = {reg_p.coef_[0]:.4f} * R + {reg_p.intercept_:.4f}")

plt.show()
