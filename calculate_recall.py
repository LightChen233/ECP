import pandas as pd
import sys

def get_accuracy(filtered_df, key="pred_0"):
    

    # 计算总数
    total = len(filtered_df)

    if total == 0:
        print(f"没有pred_prob > {threshold}的数据")
        return 0.0, 0.0

    # 计算pred_0 == golden的数量
    correct = len(filtered_df[filtered_df[key] == filtered_df['golden']])
    print(filtered_df[filtered_df[key] != filtered_df['golden']])
    return total, correct

ANNOTATE_COST = 2.5  # 每条数据的标注成本，单位：美元
JUDGE_COST = 1  # 每条数据的复核成本，单位：美元

def get_gpt_money(df):
    gpt_no_ecp_money = 0
    total, correct = get_accuracy(df, key="pred_0")
    gpt_no_ecp_money += total * 0.60 / 1e6 * 3e3
    print("gpt call cost:", total * 0.60 / 1e6 * 3e3)
    print("gpt acc:", correct / total if total != 0 else 0)
    print("gpt correct:", correct)
    gpt_no_ecp_money += (total) * JUDGE_COST
    gpt_no_ecp_money += (total - correct) * ANNOTATE_COST
    return gpt_no_ecp_money

def get_gemini_money(df):
    gemini_no_ecp_money = 0
    total_3, correct_3 = get_accuracy(df, key="pred_2")
    gemini_no_ecp_money += total_3 * 12.00 / 1e6 * 2e4
    print("gemini call cost:", total_3 * 12.00 / 1e6 * 2e4)
    print("gemini acc:", correct_3 / total_3 if total_3 != 0 else 0)
    print("gemini correct:", correct_3)
    gemini_no_ecp_money += (total_3) * JUDGE_COST
    gemini_no_ecp_money += (total_3 - correct_3) * ANNOTATE_COST
    return gemini_no_ecp_money

def calculate_recall(csv_file, threshold=0.9, threshold_2=0.7, threshold_3=0.5):
    """
    计算pred_prob > threshold情况下，pred_0 == golden的比例（召回率）

    Args:
        csv_file: CSV文件路径
        threshold: pred_prob的阈值，默认为0.9

    Returns:
        recall: 召回率
    """
    # 读取CSV文件
    money = 0
    
    
    df = pd.read_csv(csv_file)
    gpt_no_ecp_money = get_gpt_money(df)
    gemini_no_ecp_money = get_gemini_money(df)
    # 筛选pred_prob > threshold的数据
    filtered_df = df[df['pred_prob'] >= threshold]
    total, correct = get_accuracy(filtered_df, key="pred_0")
    
    money += total * 0.60 / 1e6 * 3e3
    
    # 计算召回率
    recall = correct / total
    total_correct = df[df["pred_0"] == df['golden']]
    print(f"pred_0正确的样本数: {len(total_correct)}")
    # 打印详细信息
    print(f"pred_prob > {threshold}的总样本数: {total}")
    print(f"pred_0 == golden的样本数: {correct}")
    print(f"召回率: {recall:.4f} ({recall*100:.2f}%)")
    filtered_df = df[(df['pred_prob'] < threshold) & (df['pred_prob'] >= threshold_2)]
    total_1, correct_1 = get_accuracy(filtered_df, key="pred_1")
    # 计算召回率
    money += total_1 * 2.5 / 1e6 * 3e3
    if total_1 != 0:
        
        recall_1 = correct_1 / total_1
        # 打印详细信息
        print(f"pred_prob > {threshold}的总样本数: {total_1}")
        print(f"gemini-flash == golden的样本数: {correct_1}")
        print(f"召回率: {recall_1:.4f} ({recall_1*100:.2f}%)")
    filtered_df = df[(df['pred_prob'] < threshold) & (df['pred_prob'] < threshold_2)& (df['pred_prob'] >= threshold_3)]
    total_2, correct_2 = get_accuracy(filtered_df, key="pred_2")
    # 计算召回率
    money += total_2 * 12.00/ 1e6 * 2e4
    recall_2 = correct_2 / total_2
    # 打印详细信息
    print(f"pred_prob > {threshold}的总样本数: {total_2}")
    print(f"gemini-3 == golden的样本数: {correct_2}")
    print(f"召回率: {recall_2:.4f} ({recall_2*100:.2f}%)")
    # overall recall
    overall_correct = correct + correct_1 + correct_2
    overall_total = total + total_1 + total_2
    overall_recall = overall_correct / overall_total
    print(f"Total samples considered: {overall_total}")
    print(f"Total correct predictions: {overall_correct}")
    print(f"整体召回率: {overall_recall:.4f} ({overall_recall*100:.2f}%)")
    CHOICE = "PRED_2"
    if CHOICE == "PRED_0":
        filtered_df = df[(df['pred_prob'] < threshold) & (df['pred_prob'] < threshold_2)& (df['pred_prob'] < threshold_3) & (df['pred_prob'] >= 0.19)]
        total_3, correct_3 = get_accuracy(filtered_df, key="pred_0")
        # 计算召回率
        recall_3 = correct_3 / total_3
        money += (total_3) * JUDGE_COST
        money += (total_3 - correct_3) * ANNOTATE_COST
        # 打印详细信息
        print(f"pred_prob == 0.45的总样本数: {total_3}")
        print(f"gemini-3 == golden的样本数: {correct_3}")
        print(f"召回率: {recall_3:.4f} ({recall_3*100:.2f}%)")


        print("Left samples:")
        left_df = df[df['pred_prob'] < 0.19]
        print(len(left_df))
        money += (len(left_df)) * ANNOTATE_COST
        print("annotate_number:", len(left_df)+total_3 - correct_3)

    else:
        filtered_df = df[(df['pred_prob'] < threshold) & (df['pred_prob'] < threshold_2)& (df['pred_prob'] < threshold_3) & (df['pred_prob'] >= 0.)]
        total_3, correct_3 = get_accuracy(filtered_df, key="pred_2")
        # 计算召回率
        recall_3 = correct_3 / total_3
        money += total_3 * 12.00 / 1e6 * 2e4
        money += (total_3) * JUDGE_COST
        money += (total_3 - correct_3) * ANNOTATE_COST
        # 打印详细信息
        print(f"pred_prob == 0.45的总样本数: {total_3}")
        print(f"gemini-3 == golden的样本数: {correct_3}")
        print(f"召回率: {recall_3:.4f} ({recall_3*100:.2f}%)")


        print("Left samples:")
        left_df = df[df['pred_prob'] < 0.]
        print(len(left_df))
        money += (len(left_df)) * ANNOTATE_COST
        print("annotate_number:", len(left_df)+total_3 - correct_3)
    print("----- Cost Summary -----")
    

    print(f"Total money spent: {money:.2f} $")
    print(f"Gemini No ECP money spent: {gemini_no_ecp_money:.2f} $")
    print(f"GPT No ECP money spent: {gpt_no_ecp_money:.2f} $")
    print(f"Human money spent: {ANNOTATE_COST * len(df):.2f} $")
    return overall_recall

if __name__ == "__main__":
    

    csv_file = "experiments/best_practice/diagnosis/request_data/new/theory_predictions-v2.csv"
    # threshold = 0.9
    # threshold_2 = 0.78
    threshold = 0.90
    threshold_2 = 0.9
    threshold_3 = 0.75
    calculate_recall(csv_file, threshold, threshold_2, threshold_3)