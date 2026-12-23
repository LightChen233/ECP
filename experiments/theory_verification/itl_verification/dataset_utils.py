
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut


def find_acc_cols(input_list, suffix="_C"):
    x = input_list[0]
    return [key for key in x.keys() if key.endswith(suffix)]


def build_model_data(df, split_mask, base_mask, acc_cols, min_samples_per_model):
    """
    为每个模型列准备：
      - mask: 满足 split_mask&base_mask&y有效
      - y01: 0/1 float (全长，便于mask索引)
    """
    model_data = []
    valid_models = []
    for m, col in enumerate(acc_cols):
        y01 = binarize_y_to01(df[col].to_numpy())
        mask = split_mask & base_mask & np.isfinite(y01)
        n = int(mask.sum())
        if n >= min_samples_per_model:
            valid_models.append(m)
            model_data.append({"col": col, "y01": y01, "mask": mask, "n": n})
        else:
            model_data.append({"col": col, "y01": y01, "mask": mask, "n": n})
    return model_data, valid_models

def build_ood_by_source(df, base_mask, acc_cols, min_samples_per_model, source_col="source"):
    groups = df[source_col].to_numpy()
    logo = LeaveOneGroupOut()  # 每次留一个 group 做 test [web:1]
    X_dummy = np.empty((len(df), 1))  # X/y 会被忽略，但 split API 需要长度一致的对象 [web:1]

    # tasks = []
    for train_idx, test_idx in logo.split(X_dummy, groups=groups):
        ood_source = groups[test_idx[0]]

        train_mask = np.zeros(len(df), dtype=bool)
        ood_mask   = np.zeros(len(df), dtype=bool)
        train_mask[train_idx] = True
        ood_mask[test_idx] = True

        train_model_data, valid_models = build_model_data(
            df, split_mask=train_mask, base_mask=base_mask,
            acc_cols=acc_cols, min_samples_per_model=min_samples_per_model
        )
        ood_model_data, _ = build_model_data(
            df, split_mask=ood_mask, base_mask=base_mask,
            acc_cols=acc_cols, min_samples_per_model=min_samples_per_model  # OOD 侧一般不需要“够不够训练”的筛选
        )

        # tasks.append({
        #     "ood_source": ood_source,
        #     "train_model_data": train_model_data,
        #     "ood_model_data": ood_model_data,
        #     "valid_models": valid_models,
        #     "train_mask": train_mask,
        #     "ood_mask": ood_mask,
        # })
    return train_model_data, valid_models, ood_model_data



def compute_Ritr_raw(df, mode, cols):
    if mode == "single":
        return df[cols[0]].astype(float).to_numpy()
    if mode == "sum":
        return df[cols].astype(float).sum(axis=1).to_numpy()
    raise ValueError(f"Unknown R_ITR mode: {mode}")


def binarize_y_to01(arr):
    """Return y01 float with NaN for invalid."""
    y = np.asarray(arr)
    if y.dtype == bool:
        return y.astype(float)

    y_num = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy()
    y01 = (y_num > 0.5).astype(float)
    y01[~np.isfinite(y_num)] = np.nan
    return y01

def get_dataset_in_domain(args):
    random.seed(args.seed)
    all_data = pd.read_csv(args.csv).to_dict(orient="records")
    acc_cols = find_acc_cols(all_data, suffix=args.acc_suffix)
    model_dict = {key: i for i, key in enumerate(acc_cols)}
    if len(acc_cols) == 0:
        raise ValueError(f"No acc columns found with suffix={args.acc_suffix}")
    source_list = sorted(list(set([data["source"] for data in all_data])))
    train_dataset = {}
    valid_dataset = {}
    test_dataset = {}
    random.shuffle(source_list)
    n_total = len(source_list)
    n_train = int(n_total * args.train_frac)
    n_val = int(n_total * args.val_frac)
    
    temp_all_data = []
    for data in all_data:
        for key in data:
            if key.endswith("_C") and data[key] == data[key]:  # not NaN
                temp_data = data.copy()
                temp_data["model"] = model_dict[key]
                temp_data["C"] = data[key]
                del temp_data[key]
                temp_all_data.append(temp_data)
    temp_train_data = temp_all_data[:n_train]
    temp_valid_data = temp_all_data[n_train:n_train + n_val]
    temp_test_data = temp_all_data[n_train + n_val:]
    for dataset in ["train", "valid", "test"]:
        if dataset == "train":
            df = pd.DataFrame(temp_train_data)
            dataset_dict = train_dataset
        elif dataset == "valid":
            df = pd.DataFrame(temp_valid_data)
            dataset_dict = valid_dataset
        else:
            df = pd.DataFrame(temp_test_data)
            dataset_dict = test_dataset



        need_cols = [args.col_u_icl, args.col_r0] + args.ritr_cols.split(",")
        for c in need_cols:
            if c not in df.columns:
                raise ValueError(f"Missing required column: {c}")

        U_icl = df[args.col_u_icl].astype(float).to_numpy()
        R0_raw = df[args.col_r0].astype(float).to_numpy()
        Ritr_raw = compute_Ritr_raw(df, args.ritr_mode, args.ritr_cols.split(","))
        dataset_dict["U_icl"] = U_icl
        dataset_dict["R0_raw"] = R0_raw
        dataset_dict["Ritr_raw"] = Ritr_raw
        dataset_dict["source"] = df["source"].to_numpy()
        dataset_dict["model"] = df["model"].to_numpy()
        dataset_dict["C"] = df["C"].to_numpy()
    # base_mask = np.isfinite(U_icl) & np.isfinite(R0_raw) & np.isfinite(Ritr_raw)

    # split


    if len(train_dataset["U_icl"]) == 0:
        raise ValueError("No models have enough train samples to fit. Lower --min_samples_per_model or check split.")
    return acc_cols, train_dataset, valid_dataset, test_dataset



def get_dataset(args):
    random.seed(args.seed)
    all_data = pd.read_csv(args.csv).to_dict(orient="records")
    acc_cols = find_acc_cols(all_data, suffix=args.acc_suffix)
    model_dict = {key: i for i, key in enumerate(acc_cols)}
    if len(acc_cols) == 0:
        raise ValueError(f"No acc columns found with suffix={args.acc_suffix}")
    source_list = sorted(list(set([data["source"] for data in all_data])))
    train_dataset = {}
    valid_dataset = {}
    test_dataset = {}
    random.shuffle(source_list)
    n_total = len(source_list)
    n_train = int(n_total * args.train_frac)
    n_val = int(n_total * args.val_frac)
    train_sources = set(source_list[:n_train])
    val_sources = set(source_list[n_train:n_train + n_val])
    test_sources = set(source_list[n_train + n_val:])
    temp_train_data = []
    temp_valid_data = []
    temp_test_data = []
    for data in all_data:
        for key in data:
            if key.endswith("_C") and data[key] == data[key]:  # not NaN
                temp_data = data.copy()
                temp_data["model"] = model_dict[key]
                temp_data["C"] = data[key]
                del temp_data[key]
                if data["source"] in train_sources:
                    temp_train_data.append(temp_data)
                elif data["source"] in val_sources:
                    temp_valid_data.append(temp_data)
                elif data["source"] in test_sources:
                    temp_test_data.append(temp_data)
    for dataset in ["train", "valid", "test"]:
        if dataset == "train":
            df = pd.DataFrame(temp_train_data)
            dataset_dict = train_dataset
        elif dataset == "valid":
            df = pd.DataFrame(temp_valid_data)
            dataset_dict = valid_dataset
        else:
            df = pd.DataFrame(temp_test_data)
            dataset_dict = test_dataset



        need_cols = [args.col_u_icl, args.col_r0] + args.ritr_cols.split(",")
        for c in need_cols:
            if c not in df.columns:
                raise ValueError(f"Missing required column: {c}")

        U_icl = df[args.col_u_icl].astype(float).to_numpy()
        R0_raw = df[args.col_r0].astype(float).to_numpy()
        Ritr_raw = compute_Ritr_raw(df, args.ritr_mode, args.ritr_cols.split(","))
        dataset_dict["U_icl"] = U_icl
        dataset_dict["R0_raw"] = R0_raw
        dataset_dict["Ritr_raw"] = Ritr_raw
        dataset_dict["source"] = df["source"].to_numpy()
        dataset_dict["model"] = df["model"].to_numpy()
        dataset_dict["C"] = df["C"].to_numpy()
    # base_mask = np.isfinite(U_icl) & np.isfinite(R0_raw) & np.isfinite(Ritr_raw)

    # split


    if len(train_dataset["U_icl"]) == 0:
        raise ValueError("No models have enough train samples to fit. Lower --min_samples_per_model or check split.")
    return acc_cols, train_dataset, valid_dataset, test_dataset


def get_dataset_ood_llm(args):
    """
    OOD LLM setting: 按照 model (LLM) 来划分数据集
    - train_models: 用于训练全局参数的LLM
    - valid_models: 用于验证/调优的OOD LLM (只优化U_model)
    - test_models: 用于最终测试的OOD LLM (只优化U_model)

    返回:
        all_acc_cols: 所有模型列名
        train_acc_cols: 训练集模型列名
        valid_acc_cols: 验证集模型列名
        test_acc_cols: 测试集模型列名
        train_dataset: 训练数据
        valid_dataset: 验证数据
        test_dataset: 测试数据
    """
    random.seed(args.seed)
    all_data = pd.read_csv(args.csv).to_dict(orient="records")
    all_acc_cols = find_acc_cols(all_data, suffix=args.acc_suffix)

    if len(all_acc_cols) == 0:
        raise ValueError(f"No acc columns found with suffix={args.acc_suffix}")

    # 按照模型列名划分 train/valid/test
    acc_cols_shuffled = all_acc_cols.copy()
    random.shuffle(acc_cols_shuffled)

    n_total_models = len(acc_cols_shuffled)
    n_train_models = int(n_total_models * args.train_frac)
    n_val_models = int(n_total_models * args.val_frac)

    train_acc_cols = set(acc_cols_shuffled[:n_train_models])
    valid_acc_cols = set(acc_cols_shuffled[n_train_models:n_train_models + n_val_models])
    test_acc_cols = set(acc_cols_shuffled[n_train_models + n_val_models:])

    print(f"OOD LLM Split:")
    print(f"  Train models ({len(train_acc_cols)}): {sorted(train_acc_cols)}")
    print(f"  Valid models ({len(valid_acc_cols)}): {sorted(valid_acc_cols)}")
    print(f"  Test models ({len(test_acc_cols)}): {sorted(test_acc_cols)}")

    # 为每个split创建model_dict (重新索引)
    model_dict = {key: i for i, key in enumerate(sorted(all_acc_cols))}

    # 收集数据
    temp_train_data = []
    temp_valid_data = []
    temp_test_data = []

    for data in all_data:
        for key in data:
            if key.endswith("_C") and data[key] == data[key]:  # not NaN
                temp_data = data.copy()
                temp_data["C"] = data[key]
                del temp_data[key]

                if key in train_acc_cols:
                    temp_data["model"] = model_dict[key]
                    temp_train_data.append(temp_data)
                elif key in valid_acc_cols:
                    temp_data["model"] = model_dict[key]
                    temp_valid_data.append(temp_data)
                elif key in test_acc_cols:
                    temp_data["model"] = model_dict[key]
                    temp_test_data.append(temp_data)

    # 构建数据集字典
    train_dataset = {}
    valid_dataset = {}
    test_dataset = {}

    for dataset_name in ["train", "valid", "test"]:
        if dataset_name == "train":
            df = pd.DataFrame(temp_train_data)
            dataset_dict = train_dataset
        elif dataset_name == "valid":
            df = pd.DataFrame(temp_valid_data)
            dataset_dict = valid_dataset
        else:
            df = pd.DataFrame(temp_test_data)
            dataset_dict = test_dataset

        if len(df) == 0:
            # 空数据集，初始化为空数组
            dataset_dict["U_icl"] = np.array([])
            dataset_dict["R0_raw"] = np.array([])
            dataset_dict["Ritr_raw"] = np.array([])
            dataset_dict["source"] = np.array([])
            dataset_dict["model"] = np.array([])
            dataset_dict["C"] = np.array([])
            continue

        need_cols = [args.col_u_icl, args.col_r0] + args.ritr_cols.split(",")
        for c in need_cols:
            if c not in df.columns:
                raise ValueError(f"Missing required column: {c}")

        U_icl = df[args.col_u_icl].astype(float).to_numpy()
        R0_raw = df[args.col_r0].astype(float).to_numpy()
        Ritr_raw = compute_Ritr_raw(df, args.ritr_mode, args.ritr_cols.split(","))

        dataset_dict["U_icl"] = U_icl
        dataset_dict["R0_raw"] = R0_raw
        dataset_dict["Ritr_raw"] = Ritr_raw
        dataset_dict["source"] = df["source"].to_numpy()
        dataset_dict["model"] = df["model"].to_numpy()
        dataset_dict["C"] = df["C"].to_numpy()

    if len(train_dataset["U_icl"]) == 0:
        raise ValueError("No training data available. Check your data split.")

    return (
        all_acc_cols,
        sorted(train_acc_cols),
        sorted(valid_acc_cols),
        sorted(test_acc_cols),
        train_dataset,
        valid_dataset,
        test_dataset
    )