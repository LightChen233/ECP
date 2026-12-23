import re

import tiktoken

from utils.request_tool import RequestOutput
from utils.tools import evaluate_expression

import math



class PowerCalculator():

    def __init__(self, U, R_E, U_W) -> None:
        self.U, self.R_E, self.U_W = U, R_E, U_W
    
    

        

    def get_r(self, response_list, idx, enable_cot=True, return_dict=False):
        input_data = response_list.data[idx]
        origin_eqs = [s for s in re.findall(r'<<(.*)?>>', input_data["origin"]["answer"])]
        
        x = len(origin_eqs)
        operation_list = [operation for eq1 in origin_eqs for operation in re.findall(r'[\+\-\*/]', eq1.split("=")[0])]
        
        max_time = 0
        sum_time = 0
        for eq0 in origin_eqs:
            value, max_dict = evaluate_expression(eq0.split("=")[0])
            if max_time < max_dict["time"]:
                max_time = max_dict["time"]
            sum_time += max_dict["time"]
        
        
        if len(operation_list) == len(origin_eqs):
            r1 = len([x for x in origin_eqs if not x.strip("0.").startswith("0")])
        else:
            r1 = len(operation_list)
        r2 = max_time
        N = 1.6e5
        M = 7.0
        SIGMA = 20000
        if enable_cot:
            return abs(r1/M + (r2 + SIGMA)/N - 0.4) * 2
        else:
            return abs(r1/M*4.5 + (r2 + SIGMA)/N*5.2 - 0.1) * 2

        
    def calculate_power(self,
                        response_list:RequestOutput=None, idx=0,
                        enable_cot=True,
                        return_dict=False,
                        input_obj=None):
        if input_obj is None:
            input_data = response_list.data[idx]
        else:
            input_data = input_obj
        R_dict = self.get_r(response_list, idx, enable_cot=enable_cot, return_dict=return_dict)
        
        if R_dict == -1:
            return None
        if return_dict:
            R = R_dict["R"]
        else:
            R = R_dict
        origin_data = input_data["origin"]
        if "demo_list" in origin_data:
            U_2 = self.U_W * sum([x["flux"]-self.U_B if x["flux"] != 0 else 0 for x in origin_data["demo_list"]])
        else:
            U_2 = 0
            
        if U_2 > 0:
            P = (U_2 + self.U) * (U_2 + self.U) * self.R_E / ((self.R_E + R)*(self.R_E + R))
        else:
            P = (U_2 + self.U) * (U_2 + self.U) * self.R_E / ((self.R_E + R)*(self.R_E + R))
        
        if return_dict:
            return {"P": P, "U_ICL": U_2, "U_Model": self.U, "R_CoT": R, "R_0": self.R_E} | R_dict
        return P


class ScalingLawCalculator(PowerCalculator):
    def __init__(self):
        self.tokenizer = tiktoken.encoding_for_model('gpt-4o')
    def calculate_power(self,
                        response_list:RequestOutput=None, idx=0,
                        enable_cot=True,
                        return_dict=False,
                        input_obj=None):
        pred_str = response_list.get_last_pred_text(idx)
        if pred_str == "":
            return None
        tokenized_res = self.tokenizer.encode(pred_str)
        # print(tokenized_res)
        if idx == 0:
            print([self.tokenizer.decode([x]) for x in tokenized_res])
        P = math.log(len(tokenized_res)+1e-14) * 100
        if return_dict:
            return {"P": P}
        return P
 
class RoBERTaPowerCalculator(PowerCalculator):
    def __init__(self) -> None:
        self.U = 95
        self.R_E = 2.5
        self.U_W = 100
        self.U_B = 0

class SkillPowerCalculator(PowerCalculator):
    def __init__(self) -> None:
        self.U = 60
        self.R_E = 2.5
        self.U_W = 100
        self.U_B = 0

U_DICT = {
    "gemini-1.5-pro": 85,
    "gemini-1.5-flash": 65,
    "glm-3-turbo": 50,
    "glm-4": 52,
    "o1-mini": 85,
    "gpt-3.5-turbo": 28,
    "gpt3.5": 60,
    "gpt-4o": 29,
    "gpt-4o-mini": 35,
    "o1-preview": 95,
    "Qwen2.5-7B-Instruct": 60,
    "Qwen2.5-14B-Instruct": 60,
    "Qwen2.5-32B-Instruct": 65,
    "Qwen2.5-72B-Instruct": 70,
    "claude-3-5-sonnet-20240620": 80,
    "claude-3-haiku-20240307": 65,
    "claude-3-opus-20240229": 85,
    "claude-3-sonnet-20240229": 80,
}


U_W_DICT = {
    "bert": 0.018,
    "roberta": 0.1,
    "bge": 0.05,
    "skill": 100,
}

class AutoPowerCalculator(PowerCalculator):
    def __init__(self, reason_model,
                 represent_model,
                 distance_model="projection_length",
                 task_config=None,
                 model_config=None,
                 represent_config=None) -> None:
        if model_config is None:
            self.U = U_DICT.get(reason_model, 50)
        else:
            self.U = model_config.get(reason_model, 50)
        self.R_E = 2.5
        if represent_config is None:
            self.U_W = U_W_DICT.get(represent_model, 0.05)
            self.U_B = 0
        else:
            self.U_W = represent_config.get(represent_model, {}).get("weight", 0.05)
            self.U_B = represent_config.get(represent_model, {}).get("bias", 0)
        self.task_config = task_config
    
    def get_r_from_row(self, row, enable_cot=True, return_dict=False):
        plan_num_mean, plan_num_std = 0, 7.0
        # calculate_num_mean, calculate_num_std = 0, 12.5
        calculate_num_mean, calculate_num_std = 0, 18
        local_num_mean, local_num_std = 0, 10
        entity_num_mean, entity_num_std = 1, 0.1

        input_data = row
        
        plan_num = input_data["origin"].get("plan_num", 0)
        pred_str = row["pred"][-1]["content"][0]["text"]
        if pred_str == "":
            return -1
        if plan_num == 0:
            return -1
        plan_r = abs(plan_num - plan_num_mean)/plan_num_std
        calculate_num = input_data["origin"].get("calculate_num", 0)
        calculate_r = abs(math.log(calculate_num) - calculate_num_mean)/ calculate_num_std if calculate_num != 0 else 0
        # calculate_r = abs(calculate_num)/8e5 if calculate_num != 0 else 0
        # if calculate_r != 0:
        #     print(calculate_r)
        # calculate_r = abs(math.log(calculate_num) - calculate_num_mean)/ calculate_num_std if calculate_num != 0 else 0
        local_num = input_data["origin"].get("operation_num", 0)
        
        local_r = abs(local_num - local_num_mean) /local_num_std if local_num != 0 else 0
        entity_num = input_data["origin"].get("entity_num", 1)
        entity_r = abs(entity_num - entity_num_mean) /entity_num_std if entity_num != 0 else 0
        task_name = "-".join(input_data["origin"]["id"].split("-")[:-2])
        task_constant = self.task_config.get(task_name, 0)
        if task_constant == 0:
            task_name = input_data["origin"]["task"]
            task_constant = self.task_config.get(task_name, 0)
        if isinstance(task_constant, dict):
            task_constant = task_constant["R"]
        # if entity_r != 0:
        #     print(plan_r, calculate_r, local_r, entity_r, task_constant)
        if enable_cot:
            R = plan_r + calculate_r  + local_r + entity_r + task_constant
            # return task_constant
        else:
            R = (plan_r)*1.1 + calculate_r*1.5 + (local_r)*1.6 + entity_r + task_constant
        if R < 1:
            print(1)
        if return_dict:
            return {
                "plan_r": plan_r,
                "calculate_r": calculate_r,
                "local_r": local_r,
                "R": R
            }
        else:
            return R
        
    def get_r(self, response_list, idx, enable_cot=True, return_dict=False):
        plan_num_mean, plan_num_std = 0, 7.0
        # calculate_num_mean, calculate_num_std = 0, 12.5
        calculate_num_mean, calculate_num_std = 0, 18
        local_num_mean, local_num_std = 0, 10
        entity_num_mean, entity_num_std = 0, 0.00001

        input_data = response_list.data[idx]
        
        plan_num = input_data["origin"].get("plan_num", 0)
        pred_str = response_list.get_last_pred_text(idx)
        if pred_str == "":
            return -1
        if plan_num == 0:
            return -1
        plan_r = abs(plan_num - plan_num_mean)/plan_num_std
        calculate_num = input_data["origin"].get("calculate_num", 0)
        calculate_r = abs(math.log(calculate_num) - calculate_num_mean)/ calculate_num_std if calculate_num != 0 else 0
        # calculate_r = abs(calculate_num)/8e5 if calculate_num != 0 else 0
        # if calculate_r != 0:
        #     print(calculate_r)
        # calculate_r = abs(math.log(calculate_num) - calculate_num_mean)/ calculate_num_std if calculate_num != 0 else 0
        local_num = input_data["origin"].get("operation_num", 0)
        
        local_r = abs(local_num - local_num_mean) /local_num_std if local_num != 0 else 0
        entity_num = input_data["origin"].get("entity_num", 0)
        entity_r = abs(entity_num - entity_num_mean) /entity_num_std if entity_num != 0 else 0
        task_name = "-".join(input_data["origin"]["id"].split("-")[:-2])
        task_constant = self.task_config.get(task_name, 0)
        if isinstance(task_constant, dict):
            task_constant = task_constant["R"]
        # if entity_r != 0:
        #     print(plan_r, calculate_r, local_r, entity_r, task_constant)
        if enable_cot:
            R = plan_r + calculate_r  + local_r + entity_r + task_constant
            # return task_constant
        else:
            R = (plan_r)*1.1 + calculate_r*1.5 + (local_r)*1.6 + entity_r + task_constant
        if return_dict:
            return {
                "plan_r": plan_r,
                "calculate_r": calculate_r,
                "local_r": local_r,
                "R": R
            }
        else:
            return R
    

class AutoMathPowerCalculator(PowerCalculator):
    def __init__(self, reason_model, represent_model, distance_model="projection_length") -> None:
        self.U = U_DICT[reason_model]
        self.R_E = 2.5
        self.U_W = U_W_DICT[represent_model]
        if distance_model == "manhattan":
            self.U_W /= 200

class AutoMultiHopQAPowerCalculator(PowerCalculator):
    def __init__(self, reason_model, represent_model) -> None:
        self.U = U_DICT[reason_model]
        self.R_E = 2.5
        if represent_model == "roberta":
            self.U_W = 0.5
        else:
            raise ValueError(f"Unknown represent_model for {represent_model}")
        from transformers import AutoTokenizer, AutoModelForTokenClassification
        from transformers import pipeline
        tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
        model = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
        self.process_func = pipeline("ner", model=model, tokenizer=tokenizer)
    
    def get_r(self, response_list, idx, enable_cot=True):
        origin_eqs = response_list.get_origin_input(idx)["hop"]
        if len(origin_eqs) == 0:
            return -1, -1
        x = len(origin_eqs)
        knowledge_num = response_list.get_origin_input(idx).get("knowledge_num", None)
        if knowledge_num is None:
            ner_results = []
            for t in origin_eqs:
                knowledge_num = 0
                for entity in self.process_func(t):
                    if "B-" in entity["entity"]:
                        knowledge_num += 1
                ner_results.append(knowledge_num)
            y = max(ner_results)
            response_list.data[idx]["origin"]["knowledge_num"] = y
        else:
            y = knowledge_num
        r1 = y
        r2 = x
        N = 10
        M = 10
        SIGMA = 0.2
        if enable_cot:
            return abs(r1/M + (r2 + SIGMA)/N - 0.4)
        else:
            # return r1/M * (r2 + SIGMA)/N * 9.8 - 0.2
            return abs(r1/M*2 + (r2 + SIGMA)/N - 0.4)
        

class AutoMedProbPowerCalculator(PowerCalculator):
    def __init__(self, reason_model, represent_model) -> None:
        self.U = U_DICT[reason_model]
        self.R_E = 2.5
        if represent_model == "roberta":
            self.U_W = 0.5
        else:
            raise ValueError(f"Unknown represent_model for {represent_model}")
        from transformers import AutoTokenizer, AutoModelForTokenClassification
        from transformers import pipeline
        tokenizer = AutoTokenizer.from_pretrained("Clinical-AI-Apollo/Medical-NER")
        model = AutoModelForTokenClassification.from_pretrained("Clinical-AI-Apollo/Medical-NER")
        self.process_func = pipeline("ner", model=model, tokenizer=tokenizer)
    
    def get_r(self, response_list, idx, enable_cot=True):
        if "step_num" in response_list.get_origin_input(idx):
            x = response_list.get_origin_input(idx)["step_num"]
            y = response_list.get_origin_input(idx)["entity_num"]
        else:
            origin_eqs = response_list.get_origin_input(idx)["exp"].split(". ")
            if len(origin_eqs) == 0:
                return -1
            x = len(origin_eqs)
            knowledge_num = response_list.get_origin_input(idx).get("knowledge_num", None)
            if knowledge_num is None:
                ner_results = []
                for t in origin_eqs:
                    knowledge_num = 0
                    for entity in self.process_func(t):
                        if "B-" in entity["entity"]:
                            knowledge_num += 1
                    ner_results.append(knowledge_num)
                y = max(ner_results)
                
                response_list.data[idx]["origin"]["knowledge_num"] = y
            else:
                y = knowledge_num
        if x < 0 or y < 0:
            return -1
        r1 = x
        r2 = y
        N = 10
        M = 10
        SIGMA = 0.2
        if enable_cot:
            return abs(r1/M + (r2 + SIGMA)/N - 0.1) * 0.4
        else:
            return abs(r1/M*2 + (r2 + SIGMA)/N - 0.1) * 0.4
        
class AutoRoboticPlanningPowerCalculator(PowerCalculator):
    def __init__(self, reason_model, represent_model) -> None:
        self.U = U_DICT[reason_model]
        self.R_E = 2.5
        if represent_model == "roberta":
            self.U_W = 1.5
        else:
            raise ValueError(f"Unknown represent_model for {represent_model}")
    
    def get_r(self, response_list, idx, enable_cot=True):
        plan_list = []
        if isinstance(response_list.data[idx]["ground_truth_plan"], str):
            plan_list = response_list.data[idx]["ground_truth_plan"].split("\n")
        else:
            plan_list = response_list.data[idx]["ground_truth_plan"]
        r1 = len(plan_list)
        r2 = max([len(x.split(" "))-1 for x in plan_list])
        N = 7.0
        M = 7.0
        SIGMA = 0.2
        if enable_cot:
            return abs(r1/M + (r2 + SIGMA)/N - 0.4) * 2
        else:
            return abs(r1/M*2 + (r2 + SIGMA)/N - 0.4) * 2