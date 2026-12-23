import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score
from scipy.optimize import curve_fit

# 读取CSV文件
csv_path = '/Volumes/Mac DS/Users/mac/Documents/Data/paper/ECP/experiments/theory_verification/itl_verification/merged_output.csv'
df = pd.read_csv(csv_path)

# 筛选BigGSM数据
biggsm_df = df[df['index'].str.contains('BigGSM', case=False, na=False)].copy()

if biggsm_df.empty:
    print("没有找到BigGSM相关数据！")
    print("数据集中的index值示例：")
    print(df['index'].head(10))
    exit()

print(f"找到 {len(biggsm_df)} 条BigGSM数据")

# 获取所有模型列（以_C结尾的列）
model_columns = [col for col in df.columns if col.endswith('_C')]
print(f"\n找到的模型列: {model_columns}")

# 计算每个数据点的平均准确率(Acc)
biggsm_df['Acc'] = biggsm_df[model_columns].mean(axis=1)

# 提取P值
P_values = biggsm_df['P'].values
Acc_values = biggsm_df['Acc'].values

# 按P值排序
sort_idx = np.argsort(P_values)
P_sorted = P_values[sort_idx]
Acc_sorted = Acc_values[sort_idx]

print(f"\nP值范围: {P_sorted.min():.4f} - {P_sorted.max():.4f}")
print(f"Acc范围: {Acc_sorted.min():.4f} - {Acc_sorted.max():.4f}")

# 定义多种拟合函数
def linear_func(x, a, b):
    return a * x + b

def quadratic_func(x, a, b, c):
    return a * x**2 + b * x + c

def power_func(x, a, b):
    return a * x**b

def exponential_func(x, a, b, c):
    return a * np.exp(b * x) + c

# 尝试不同的拟合
fits = {}

# 1. 线性拟合
try:
    popt_linear, _ = curve_fit(linear_func, P_sorted, Acc_sorted)
    Acc_linear = linear_func(P_sorted, *popt_linear)
    r2_linear = r2_score(Acc_sorted, Acc_linear)
    fits['Linear'] = {'pred': Acc_linear, 'r2': r2_linear, 'params': popt_linear}
    print(f"\n线性拟合 R² = {r2_linear:.4f}")
except:
    print("\n线性拟合失败")

# 2. 二次拟合
try:
    popt_quad, _ = curve_fit(quadratic_func, P_sorted, Acc_sorted)
    Acc_quad = quadratic_func(P_sorted, *popt_quad)
    r2_quad = r2_score(Acc_sorted, Acc_quad)
    fits['Quadratic'] = {'pred': Acc_quad, 'r2': r2_quad, 'params': popt_quad}
    print(f"二次拟合 R² = {r2_quad:.4f}")
except:
    print("二次拟合失败")

# 3. 幂函数拟合
try:
    popt_power, _ = curve_fit(power_func, P_sorted, Acc_sorted, maxfev=10000)
    Acc_power = power_func(P_sorted, *popt_power)
    r2_power = r2_score(Acc_sorted, Acc_power)
    fits['Power'] = {'pred': Acc_power, 'r2': r2_power, 'params': popt_power}
    print(f"幂函数拟合 R² = {r2_power:.4f}")
except:
    print("幂函数拟合失败")

# 4. 指数拟合
try:
    popt_exp, _ = curve_fit(exponential_func, P_sorted, Acc_sorted, maxfev=10000)
    Acc_exp = exponential_func(P_sorted, *popt_exp)
    r2_exp = r2_score(Acc_sorted, Acc_exp)
    fits['Exponential'] = {'pred': Acc_exp, 'r2': r2_exp, 'params': popt_exp}
    print(f"指数拟合 R² = {r2_exp:.4f}")
except:
    print("指数拟合失败")

# 找出最佳拟合
best_fit = max(fits.items(), key=lambda x: x[1]['r2'])
print(f"\n最佳拟合方法: {best_fit[0]}, R² = {best_fit[1]['r2']:.4f}")

# 创建可视化
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Acc vs P 散点图 + 所有拟合曲线
ax1 = axes[0, 0]
ax1.scatter(P_sorted, Acc_sorted, alpha=0.6, s=100, label='实际数据', color='navy')

colors = ['red', 'green', 'orange', 'purple']
for (name, fit_data), color in zip(fits.items(), colors):
    ax1.plot(P_sorted, fit_data['pred'], '--', linewidth=2,
             label=f'{name} (R²={fit_data["r2"]:.4f})', color=color, alpha=0.7)

ax1.set_xlabel('P (Problem Complexity)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Acc (Accuracy)', fontsize=12, fontweight='bold')
ax1.set_title('BigGSM: Accuracy vs Problem Complexity', fontsize=14, fontweight='bold')
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)

# 2. 最佳拟合的残差图
ax2 = axes[0, 1]
residuals = Acc_sorted - best_fit[1]['pred']
ax2.scatter(P_sorted, residuals, alpha=0.6, s=100, color='navy')
ax2.axhline(y=0, color='red', linestyle='--', linewidth=2)
ax2.set_xlabel('P (Problem Complexity)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Residuals', fontsize=12, fontweight='bold')
ax2.set_title(f'Residual Plot - {best_fit[0]} Fit', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

# 3. R²对比柱状图
ax3 = axes[1, 0]
fit_names = list(fits.keys())
r2_values = [fits[name]['r2'] for name in fit_names]
bars = ax3.bar(fit_names, r2_values, color=colors[:len(fit_names)], alpha=0.7, edgecolor='black')
ax3.set_ylabel('R² Score', fontsize=12, fontweight='bold')
ax3.set_title('R² Comparison Across Different Fits', fontsize=14, fontweight='bold')
ax3.set_ylim([0, 1])
ax3.grid(True, alpha=0.3, axis='y')

# 在柱状图上显示数值
for bar, r2 in zip(bars, r2_values):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{r2:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 4. 每个模型的性能分布
ax4 = axes[1, 1]
model_accs = []
model_names_short = []
for col in model_columns:
    model_accs.append(biggsm_df[col].mean())
    # 简化模型名称
    model_name = col.replace('-zero-cot_param.jsonl_C', '').replace('deepseek-r1-250120', 'deepseek-r1')
    model_names_short.append(model_name)

bars = ax4.barh(model_names_short, model_accs, color='steelblue', alpha=0.7, edgecolor='black')
ax4.set_xlabel('Average Accuracy', fontsize=12, fontweight='bold')
ax4.set_title('Model Performance on BigGSM', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='x')

# 在柱状图上显示数值
for bar, acc in zip(bars, model_accs):
    width = bar.get_width()
    ax4.text(width, bar.get_y() + bar.get_height()/2.,
             f'{acc:.3f}', ha='left', va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('/Volumes/Mac DS/Users/mac/Documents/Data/paper/ECP/experiments/theory_verification/itl_verification/biggsm_analysis.svg', format='svg', dpi=300)
print(f"\n图表已保存到: biggsm_analysis.svg")

# 输出详细统计信息
print("\n" + "="*60)
print("BigGSM数据统计摘要")
print("="*60)
print(f"数据点数量: {len(biggsm_df)}")
print(f"P值统计: Mean={P_sorted.mean():.4f}, Std={P_sorted.std():.4f}")
print(f"Acc统计: Mean={Acc_sorted.mean():.4f}, Std={Acc_sorted.std():.4f}")
print(f"\n最佳拟合: {best_fit[0]}")
print(f"R² = {best_fit[1]['r2']:.4f}")
print(f"参数: {best_fit[1]['params']}")

# 保存数据到CSV
output_df = pd.DataFrame({
    'P': P_sorted,
    'Acc': Acc_sorted,
    'Best_Fit': best_fit[1]['pred'],
    'Residuals': residuals
})
output_df.to_csv('/Volumes/Mac DS/Users/mac/Documents/Data/paper/ECP/experiments/theory_verification/itl_verification/biggsm_fit_results.csv',
                 index=False)
print(f"\n拟合结果已保存到: biggsm_fit_results.csv")

plt.show()
