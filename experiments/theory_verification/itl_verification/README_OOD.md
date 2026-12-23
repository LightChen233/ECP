# OOD LLM Fitting

## 概述

这个目录包含两个主要脚本，用于不同的实验设置：

### 1. `train.py` - OOD Task (按任务划分)
- **数据划分**: 按照 `source` (任务来源) 划分 train/valid/test
- **优化目标**: 同时优化全局参数 (b, c, d, s, bias) 和所有模型的 U_model
- **使用场景**: 训练基础模型，获得全局参数

### 2. `fit_ood.py` - OOD LLM (按模型划分)
- **数据划分**: 按照 `model` (不同的LLM) 划分 train/valid/test
- **优化目标**:
  - 加载预训练的全局参数 (从 `train.py` 的结果)
  - 只优化新LLM的 U_model 参数
- **使用场景**: 测试模型在新LLM上的泛化能力

## 工作流程

### Step 1: 训练全局参数 (OOD Task)

```bash
python experiments/theory_verification/itl_verification/train.py \
    --csv experiments/theory_verification/itl_verification/merged_output.csv \
    --outdir results/train_fit_out \
    --train_frac 0.8 \
    --val_frac 0.1 \
    --test_frac 0.1 \
    --seed 42
```

**输出**:
- `results/train_fit_out/run_summary.json` - 包含优化后的全局参数
- `results/train_fit_out/tuning_results.csv` - 超参数调优结果

### Step 2: 评估OOD LLM泛化 (OOD LLM)

```bash
python experiments/theory_verification/itl_verification/fit_ood_llm.py \
    --csv experiments/theory_verification/itl_verification/merged_output.csv \
    --trained_dir results/train_fit_out \
    --outdir results/fit_out_ood_llm \
    --train_frac 0.8 \
    --val_frac 0.1 \
    --test_frac 0.1 \
    --seed 42 \
    --loss linear \
    --f_scale 1.0 \
    --ood_restarts 5
```

**输出**:
- `results/fit_out_ood_llm/ood_summary.json` - 包含:
  - 模型划分信息 (哪些模型用于train/valid/test)
  - 加载的全局参数
  - Valid和Test集的优化结果
  - 性能指标 (MSE, MAE, R²)
- `results/fit_out_ood_llm/U_model_by_model.csv` - 每个OOD模型的优化后的U_model值

## 关键区别

| 特性 | train.py (OOD Task) | fit_ood.py (OOD LLM) |
|------|---------------------|----------------------|
| 数据划分依据 | source (任务) | model (LLM) |
| 优化变量 | 全局参数 + 所有U_model | 仅新LLM的U_model |
| 全局参数 | ✅ 优化 | ❌ 固定 (加载预训练) |
| 适用场景 | 基础训练 | 泛化测试 |
| Train集作用 | 训练全局参数和U | 不使用 (已有全局参数) |
| Valid集作用 | 调优超参数 | 优化新LLM的U_model |
| Test集作用 | 最终评估 | 评估新LLM的泛化性能 |

## 数据集结构

CSV 文件需要包含以下列:
- `source`: 任务来源标识
- `U_ICL`: ICL特征值
- `R_0`: R0特征值
- `R`: R_ITR特征值
- `*_C`: 各个模型的准确率列 (例如: `gpt-4_C`, `claude-3_C`)

## 输出文件说明

### train.py 输出

**run_summary.json**:
```json
{
  "best_cfg": {
    "loss": "linear",
    "f_scale": 1.0,
    "bin_step": 0.02,
    "min_count": 5
  },
  "final_fit": {
    "b_scale_E_itl": 1.234,
    "c_scale_R_itr": 0.567,
    "d_scale_R0": 0.890,
    "s_log_slope": 2.345,
    "bias": 0.123
  },
  "test": {
    "weighted_binned_mse": 0.0123,
    "mae": 0.045,
    "r2": 0.89
  }
}
```

### fit_ood.py 输出

**ood_summary.json**:
```json
{
  "model_split": {
    "train_models": 8,
    "valid_models": 1,
    "test_models": 1,
    "train_model_names": ["gpt-4_C", "claude-3_C", ...],
    "valid_model_names": ["gemini-pro_C"],
    "test_model_names": ["llama-3_C"]
  },
  "global_params": {
    "b_scale_E_itl": 1.234,
    ...
  },
  "validation": {
    "weighted_mse": 0.0145,
    "n_models": 1
  },
  "test": {
    "weighted_mse": 0.0156,
    "n_models": 1
  }
}
```

**U_model_by_model.csv**:
```csv
model_idx,model_acc_col,split,U_model
0,gemini-pro_C,valid,2.345
0,llama-3_C,test,1.987
```

## 参数说明

### 公共参数
- `--csv`: 输入CSV文件路径
- `--train_frac`: 训练集比例 (默认: 0.8)
- `--val_frac`: 验证集比例 (默认: 0.1)
- `--test_frac`: 测试集比例 (默认: 0.1)
- `--seed`: 随机种子
- `--col_u_icl`: U_ICL列名 (默认: "U_ICL")
- `--col_r0`: R_0列名 (默认: "R_0")
- `--ritr_cols`: R_ITR列名 (默认: "R")
- `--acc_suffix`: 准确率列后缀 (默认: "_C")

### fit_ood.py 特有参数
- `--trained_dir`: 预训练参数目录 (默认: "results/train_fit_out")
- `--outdir`: 输出目录 (默认: "results/fit_out")
- `--loss`: 损失函数 (linear/soft_l1/huber)
- `--f_scale`: Robust loss scale
- `--ood_restarts`: 优化重启次数 (默认: 5)
- `--max_nfev`: 最大函数评估次数 (默认: 2000)

## 注意事项

1. **运行顺序**: 必须先运行 `train.py`，再运行 `fit_ood.py`
2. **数据一致性**: 两个脚本应使用相同的CSV文件
3. **随机种子**: 使用不同的seed会得到不同的模型划分
4. **模型数量**: 确保有足够的模型进行有意义的划分 (建议至少5个模型)
