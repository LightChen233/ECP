'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2024-07-27 10:04:46
LastEditTime: 2025-04-19 11:28:58
Description: 

'''
import json
import os
from tqdm import tqdm
import yaml

def read_yaml(file_name):
    """Load YAML file to be dict"""
    if os.path.exists(file_name):
        with open(file_name, 'r', encoding="utf-8") as fr:
            dict_obj = yaml.load(fr, Loader=yaml.FullLoader)
        return dict_obj
    else:
        raise FileNotFoundError('NOT Found YAML file %s' % file_name)

def write_yaml(file_name, save_obj):
    """Save YAML file to be dict"""
    with open(file_name, 'w', encoding="utf-8") as fr:
        yaml.dump(save_obj, fr)

def read_jsonl(data_path):
    input_data = []
    if os.path.exists(data_path):
        with open(data_path, "r", encoding="utf8") as f:
            for line in f:
                input_data.append(json.loads(line.strip()))
    else:
        raise FileExistsError(f"Missing {data_path}")
    return input_data

def judge_in_list(input_str, match_list):
    for ma in match_list:
        if ma in input_str:
            return True
    return False

def write_jsonl(save_path, save_object, mode="a", enable_tqdm=False):
    with open(save_path, mode, encoding="utf8") as f:
        iterable = tqdm(save_object) if enable_tqdm else save_object
        for obj in iterable:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def evaluate_expression(expression):
    max_dict = {"plus": 0, "time": 0}
    def parse_expression(i):
        # Parse a term followed by either + or - followed by another term
        value, i = parse_term(i)
        while i < len(expression) and expression[i] in '+-':
            if expression[i] == '+':
                i += 1
                right_value, i = parse_term(i)
                value += right_value
                if abs(value) > abs(max_dict["plus"]):
                    max_dict["plus"] = abs(value)
            elif expression[i] == '-':
                i += 1
                right_value, i = parse_term(i)
                value -= right_value
                
        return value, i
    
    def parse_term(i):
        # Parse a factor followed by either * or / followed by another factor
        value, i = parse_factor(i)
        while i < len(expression) and expression[i] in '*/':
            if expression[i] == '*':
                i += 1
                right_value, i = parse_factor(i)
                value *= right_value
                if abs(value) > abs(max_dict["time"]):
                    max_dict["time"] = abs(value)
            elif expression[i] == '/':
                i += 1
                right_value, i = parse_factor(i)
                value /= right_value
        return value, i
    
    def parse_factor(i):
        # Parse a number or a parenthesized expression
        if expression[i] == '(':
            i += 1  # Skip '('
            value, i = parse_expression(i)
            i += 1  # Skip ')'
        else:
            start_i = i
            while i < len(expression) and (expression[i] == "." or expression[i].isdigit()):
                i += 1
            if "." in expression:
                value = float(expression[start_i:i])
            else:
                value = int(expression[start_i:i])
        return value, i
    
    # Remove whitespace from the expression
    expression = expression.replace(' ', '')
    if expression.startswith("-"):
        expression = "0" + expression
    value, _ = parse_expression(0)
    return value, max_dict

def match_brancket(input_str, brancket_type="{", back_brancket_type=None):
    if back_brancket_type is None:
        if brancket_type == "{":
            back_brancket_type = "}"
        elif brancket_type == "[":
            back_brancket_type = "]"
        elif brancket_type == "(":
            back_brancket_type = ")"
    stack_list = []
    res_list = []
    temp_str = ""
    for inp_str in input_str:
        
        if inp_str == brancket_type:
            stack_list.append(brancket_type)
            if len(stack_list) != 1:
                temp_str += inp_str
        elif inp_str == back_brancket_type:
            if len(stack_list) == 0:
                break
            stack_list.pop()
            if len(stack_list) == 0:
                if temp_str != "":
                    res_list.append(temp_str)
                temp_str = ""
            if len(stack_list) != 0:
                temp_str += inp_str
        elif len(stack_list) != 0:
            temp_str += inp_str
    if temp_str != "" and len(stack_list) == 0:
        res_list.append(temp_str)
    return res_list