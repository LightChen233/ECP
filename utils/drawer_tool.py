'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-01-15 13:06:00
LastEditTime: 2025-04-30 16:53:53
Description: 

'''
from copy import deepcopy
import plotly.express as px
import numpy as np
from tqdm import tqdm
from sklearn.metrics import r2_score,mean_squared_error
from utils.acc_calculator import AutoCorrectCalculator, CorrectCalculator, MedProbCorrectCalculator, MultiHopQACorrectCalculator, RoboticPlanningCorrectCalculator
from utils.power_calculator import AutoMedProbPowerCalculator, AutoMultiHopQAPowerCalculator, AutoMathPowerCalculator, AutoPowerCalculator, AutoRoboticPlanningPowerCalculator, PowerCalculator, ScalingLawCalculator
from utils.request_tool import RequestOutput
from scipy import stats
import seaborn as sns
from matplotlib import pyplot as plt, transforms
from pandas import DataFrame
import scipy
from matplotlib.patches import Ellipse

from utils.tools import judge_in_list, write_jsonl, write_yaml

def confidence_ellipse(x, y, ax, n_std=3.0, facecolor='none', **kwargs):
    """
    Create a plot of the covariance confidence ellipse of *x* and *y*.

    Parameters
    ----------
    x, y : array-like, shape (n, )
        Input data.

    ax : matplotlib.axes.Axes
        The Axes object to draw the ellipse into.

    n_std : float
        The number of standard deviations to determine the ellipse's radiuses.

    **kwargs
        Forwarded to `~matplotlib.patches.Ellipse`

    Returns
    -------
    matplotlib.patches.Ellipse
    """
    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    cov = np.cov(x, y)
    pearson = cov[0, 1]/np.sqrt(cov[0, 0] * cov[1, 1])
    # Using a special case to obtain the eigenvalues of this
    # two-dimensional dataset.
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2,
                      facecolor=facecolor, **kwargs)

    # Calculating the standard deviation of x from
    # the squareroot of the variance and multiplying
    # with the given number of standard deviations.
    scale_x = np.sqrt(cov[0, 0]) * n_std
    mean_x = np.mean(x)

    # calculating the standard deviation of y ...
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_y = np.mean(y)

    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)

    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)

class PlotDrawer():
    def __init__(self):
        self.SAMPLE_INTERVAL = 30
        self.MIN_SAMPLE_SIZE = 10
        self.MAX_POWER = 2000
        

    def draw_points(self,
            data_path:str,
            enable_cot:bool,
            split_name:str,
            power_calculator:PowerCalculator,
            correct_calculator:CorrectCalculator):
        
        response_list = RequestOutput(data_path, auto_index=False)
        
        res_list = []
        
        for idx in range(len(response_list)):
            res_dict = power_calculator.calculate_power(response_list, idx, enable_cot=enable_cot,return_dict=True)
            if res_dict is None:
                continue
            res_dict["C"] = correct_calculator.calculate_correct(response_list, idx)
            if "id" in response_list.data[idx]["origin"]:
                res_dict["index"] = response_list.data[idx]["origin"]["id"]
            else:
                res_dict["index"] = response_list.data[idx]["origin"]["index"]
            if res_dict["P"] > self.MAX_POWER:
                continue
            res_list.append(res_dict)
            
        p_list = {res["index"]: res['P'] for res in res_list}
        R_list = {res["index"]: res['R_CoT'] for res in res_list}
        I_list = {res["index"]: res['U_ICL'] for res in res_list}
        C_list = {res["index"]: res['C'] for res in res_list}
        middle_res = {
            "P": sum([p_list[key] for key in p_list])/len(p_list),
            "R_CoT": sum([R_list[key] for key in R_list])/len(R_list),
            "U_ICL": sum([I_list[key] for key in I_list])/len(I_list),
            "C": sum([C_list[key] for key in C_list])/len(C_list),
            }
        print(f"{split_name}\tAVG P: {middle_res['P']}")
        
        print(f"{split_name}\tAVG R_CoT: {middle_res['R_CoT']}")
        print(f"{split_name}\tAVG U_ICL: {middle_res['U_ICL']}")
        print(f"{split_name}\tAVG C: {middle_res['C']}")
        correct_list = {}
        idx_list = {}
        for res in res_list:
            key = int(res["P"]/self.SAMPLE_INTERVAL)
            if key not in correct_list:
                correct_list[key] = []
                idx_list[key] = []
            correct_list[key].append(res["C"])
            idx_list[key].append(res["index"])
        key_list = list(correct_list.keys())
        draw_data = {"acc": [], "p": [], "index": []}
        total = 0
        correct = 0
        for key in sorted(key_list):
            total += len(correct_list[key])
            correct += sum(correct_list[key])
            if len(correct_list[key]) >= self.MIN_SAMPLE_SIZE:
                draw_data["p"].append(key*self.SAMPLE_INTERVAL)
                draw_data["acc"].append(sum(correct_list[key])/len(correct_list[key]))
                draw_data["index"].append(idx_list[key])
        print("Total: ", total, " Correct: ", correct, " Acc: ", round(correct/total*100, 2))
        return draw_data, p_list, middle_res
    
    def draw(self, path_dict, save_path, specific_color=True, unified_draw=False, print_split_cor=False, draw_flag=True, draw_group=False, task_config=None):
        sns.set_theme(style="ticks")
        res_data = {"acc": [], "p": [], "class": []}
    
        dict_p_list = {}
        middle_res = {}
        for key in path_dict:
            # Prepare correct_calculator
            if "task_name" not in path_dict[key]:
                path_dict[key]["task_name"] = "math"
            if path_dict[key]["task_name"] == "math":
                correct_calculator = CorrectCalculator()
            elif path_dict[key]["task_name"] == "multihopqa":
                correct_calculator = MultiHopQACorrectCalculator()
            elif path_dict[key]["task_name"] == "robotic-planning":
                correct_calculator = RoboticPlanningCorrectCalculator()
            elif path_dict[key]["task_name"] == "med-prob":
                correct_calculator = MedProbCorrectCalculator()
            else:
                correct_calculator = AutoCorrectCalculator()
            # Prepare power_calculator
            if path_dict[key]["task_name"] == "math":
                power_calculator = AutoMathPowerCalculator(
                                    reason_model=path_dict[key]["reason_model"],
                                    represent_model=path_dict[key]["represent_model"],
                                    distance_model=path_dict[key].get("distance_model", "projection_length")
                                )
            elif path_dict[key]["task_name"] == "multihopqa":
                power_calculator = AutoMultiHopQAPowerCalculator(
                                    reason_model=path_dict[key]["reason_model"],
                                    represent_model=path_dict[key]["represent_model"]
                                )
            elif path_dict[key]["task_name"] == "robotic-planning":
                power_calculator = AutoRoboticPlanningPowerCalculator(
                                    reason_model=path_dict[key]["reason_model"],
                                    represent_model=path_dict[key]["represent_model"]
                                )
            elif path_dict[key]["task_name"] == "med-prob":
                power_calculator = AutoMedProbPowerCalculator(
                                    reason_model=path_dict[key]["reason_model"],
                                    represent_model=path_dict[key]["represent_model"]
                                )
            else:
                power_calculator = AutoPowerCalculator(
                                    reason_model=path_dict[key]["reason_model"],
                                    represent_model=path_dict[key]["represent_model"],
                                    distance_model=path_dict[key].get("distance_model", "projection_length"),
                                    task_config=task_config
                                )
            # Annotate Data & Get Point
            draw_data, p_list, temp_middle_res = self.draw_points(
                path_dict[key]["data_path"], 
                path_dict[key]["enable_cot"],
                split_name=key,
                power_calculator=power_calculator,
                correct_calculator=correct_calculator
            )
            middle_res[key] = temp_middle_res
            # Prepare analysis data format
            dict_p_list[key] = p_list
            for i, (acc, p, idx) in enumerate(zip(draw_data["acc"], draw_data["p"], draw_data["index"])):
                res_data["acc"].append(acc)
                res_data["p"].append(p)
                if unified_draw:
                    res_data["class"].append("unified")
                
                else:
                    res_data["class"].append(key)
        if print_split_cor and not unified_draw:
            for key in path_dict:
                temp_acc = [x for x, y in  zip(res_data["acc"], res_data["class"]) if y == key]
                temp_p = [x for x, y in  zip(res_data["p"], res_data["class"]) if y == key]
                print(f"{key} Corr", stats.spearmanr(temp_acc, temp_p))
                slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(temp_acc, temp_p)
                print(f"R-squared: {r_value**2:.6f}")
        print(stats.spearmanr(res_data["acc"], res_data["p"]))
        
        slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(res_data["acc"], res_data["p"])
        print(f"R-squared: {r_value**2:.6f}")
        if draw_flag:
            # print(slope, intercept)
            if draw_group:
                fig, ax_kwargs = plt.subplots(figsize=(6, 6))
                if len(path_dict) == 4:
                    color_list = [(98,40,158), (150,73,136), (200,106,114), (239,175,83)]
                else:
                    color_list = [(98,40,158), (200,106,114), (239,175,83)]
                color_list.reverse()
                color_list = [(x/256.0, y/256.0, z/256.0) for x, y, z in color_list]
                for i, key in enumerate(path_dict):
                    confidence_ellipse(np.array([x for _i, x in enumerate(res_data["acc"]) if res_data["class"][_i] == key]), np.array([x for _i, x in enumerate(res_data["p"]) if res_data["class"][_i] == key]), ax_kwargs, n_std= 1.5,
                                alpha=0.5, facecolor=color_list[i], edgecolor=color_list[i])
                    ax_kwargs.scatter(np.array([x for _i, x in enumerate(res_data["acc"]) if res_data["class"][_i] == key]), np.array([x for _i, x in enumerate(res_data["p"]) if res_data["class"][_i] == key]), c=[color_list[i] for _i, x in enumerate(res_data["p"]) if res_data["class"][_i] == key], s=10)
            else:
                fig = px.scatter(
                        data=DataFrame(res_data),
                        x="acc", y="p", hue="class", color='petal_length',
                    )
                fig.show()
                # if specific_color:
                #     color_list = [(98,40,158), (200,106,114), (239,175,83)]
                #     color_list.reverse()
                #     color_list = [(x/256.0, y/256.0, z/256.0) for x, y, z in color_list]
                #     g = sns.lmplot(
                #         data=DataFrame(res_data),
                #         x="acc", y="p", hue="class",
                #         height=5, robust=True, palette=color_list, 
                #     )
                # else:
                #     g = sns.lmplot(
                #         data=DataFrame(res_data),
                #         x="acc", y="p", hue="class",
                #         height=5, robust=True,
                #     )
            # plt.savefig(save_path, format='svg')
            # plt.show()
        return middle_res

class PlotDrawerMultiTask():
    def __init__(self):
        self.SAMPLE_INTERVAL = 8
        self.MIN_SAMPLE_SIZE = 10
        self.MAX_POWER = 2000
        self.response_list = None
        
    def calculate_p_acc(self, response_list, power_calculator: PowerCalculator, enable_cot, correct_calculator):
        res_list = {}
        for idx in range(len(response_list)):
            res_dict = power_calculator.calculate_power(response_list, idx, enable_cot=enable_cot,return_dict=True)
            if res_dict is None:
                continue
            res_dict["C"] = correct_calculator.calculate_correct(response_list, idx)
            if "id" in response_list.data[idx]["origin"]:
                res_dict["index"] = response_list.data[idx]["origin"]["id"]
            else:
                res_dict["index"] = response_list.data[idx]["origin"]["index"]
            if res_dict["P"] > self.MAX_POWER:
                continue
            task_name = "-".join(res_dict["index"].split("-")[:-2])
            if task_name not in res_list:
                res_list[task_name] = []
            res_list[task_name].append(res_dict)
        return res_list

    
    def print_res(self, split_name, res_list):
        p_list = {res["index"]: res['P'] for key in res_list for res in res_list[key]}
        R_list = {res["index"]: res.get('R_CoT', 0) for key in res_list for res in res_list[key]}
        I_list = {res["index"]: res.get('U_ICL', 0) for key in res_list for res in res_list[key]}
        C_list = {res["index"]: res.get('C', 0) for key in res_list for res in res_list[key]}
        fine_grain_dict = {}
        fine_grain_dict = {res["index"]: res for key in res_list for res in res_list[key]}
        middle_res = {
            "P": sum([p_list[key] for key in p_list])/len(p_list),
            "R_CoT": sum([R_list[key] for key in R_list])/len(R_list),
            "U_ICL": sum([I_list[key] for key in I_list])/len(I_list),
            "C": sum([C_list[key] for key in C_list])/len(C_list),
        }
        print(f"{split_name}\tAVG P: {middle_res['P']}")
        
        print(f"{split_name}\tAVG R_CoT: {middle_res['R_CoT']}")
        print(f"{split_name}\tAVG U_ICL: {middle_res['U_ICL']}")
        print(f"{split_name}\tAVG C: {middle_res['C']}")
        return middle_res, fine_grain_dict
        
    def draw_points(self,
            data_path:str,
            enable_cot:bool,
            split_name:str,
            power_calculator:PowerCalculator,
            correct_calculator:CorrectCalculator,
            force_load:bool=False,
            origin_data=None,
            task_config=None,
            context_data=None):
        # LOAD DATA
        if self.response_list is None or force_load:
            self.response_list = RequestOutput(
                data_path,
                auto_index=False,
                origin_data=origin_data,
                context_data=context_data
            )
        response_list = self.response_list
        
        
        res_list = self.calculate_p_acc(
            response_list,
            power_calculator,
            enable_cot,
            correct_calculator
        )
        
        middle_res, fine_grain_dict = self.print_res(split_name, res_list)
            
        
        draw_data = {key: {"acc": [], "p": [], "index": [], "R_CoT": [], "U_ICL": [], "U_E": [], } for key in res_list}
        
        total = 0
        correct = 0
        fine_grain_data = []
        for key in res_list:
            if isinstance(task_config[key], dict) and "interval" in task_config[key]:
                self.SAMPLE_INTERVAL = task_config[key]["interval"]
            correct_list = {}
            idx_list = {}
            for res in res_list[key]:
                power_key = int(res["P"]/self.SAMPLE_INTERVAL)
                if power_key not in correct_list:
                    correct_list[power_key] = []
                    idx_list[power_key] = []
                correct_list[power_key].append(res["C"])
                idx_list[power_key].append(res["index"])
            key_list = list(correct_list.keys())
            
            for power_key in sorted(key_list):
                total += len(correct_list[power_key])
                correct += sum(correct_list[power_key])
                if len(correct_list[power_key]) >= self.MIN_SAMPLE_SIZE:
                    acc = sum(correct_list[power_key])/len(correct_list[power_key])
                    # for idx in idx_list[power_key]:
                    #     fine_grain_data.append({
                    #         "acc": acc,
                    #         "C": fine_grain_dict[idx]["C"],
                    #         "p": power_key * self.SAMPLE_INTERVAL,
                    #         "index": idx,
                    #         "R_CoT": fine_grain_dict[idx]["R_CoT"],
                    #         "U_ICL": fine_grain_dict[idx]["U_ICL"],
                    #         "U_Model": fine_grain_dict[idx]["U_Model"],
                    #         "R_0": fine_grain_dict[idx]["R_0"],
                    #     })
                    idx = idx_list[power_key][0]
                    fine_grain_data.append({
                            "acc": acc,
                            "p": power_key * self.SAMPLE_INTERVAL,
                            "index": idx_list[power_key],
                            "R_CoT": fine_grain_dict[idx]["R_CoT"],
                            "U_ICL": fine_grain_dict[idx]["U_ICL"],
                            "U_Model": fine_grain_dict[idx]["U_Model"],
                            "R_0": fine_grain_dict[idx]["R_0"],
                            "task": key,
                        })
                    draw_data[key]["p"].append(power_key*self.SAMPLE_INTERVAL)
                    draw_data[key]["acc"].append(acc)
                    draw_data[key]["index"].append(idx_list[power_key])
        print("Total: ", total, " Correct: ", correct, " Acc: ", round(correct/total*100, 2))
        return draw_data, middle_res, fine_grain_data
    
    def draw(self, path_dict, save_path,
             specific_color=True,
             unified_draw=False,
             print_split_cor=False,
             figure_type="online",
             return_fine_grain=False,
             draw_flag=True,
             draw_group=False,
             task_config=None,
             model_config=None,
             represent_config=None,
             origin_data=None,
             skip_zero=False,
             context_data=None):
        sns.set_theme(style="ticks")
        
    
        # dict_p_list = {}
        middle_res = {}
        key_list = ["BigGSM++",] # "SuperGPQA-" "BigGSM++", "GSM", "MMLU-Pro-math", "MMLU-Pro-chemistry",
        # ignore_list = ["BBH-b", "BBH-c", "BBH-d", "BBH-e", "BBH-f", "BBH-g", "BBH-h", "SuperGPQA-Patho", "SuperGPQA-Design", "SuperGPQA-Labor", "SuperGPQA-Sports", "SuperGPQA-Genetics", "MGSM", "HotpotQA", "BBH-logical_deduction_", "BBH-sports", "BBH-word_sorting", "BBH-web", "MMLU-sociology", "SuperGPQA-Traditional Chinese Pharmacy", "MMLU-moral_scenarios", "BBH-tracking_shuffled_objects", "BBH-ruin", "MMLU-miscellaneous", "MMLU-professional_psychology"] # "MMLU-Pro-physics", "BBH", "MMLU", "MGSM"
        ignore_list = []
        fine_grain_res = {}
        res_data = {"acc": [], "p": [], "class": []}
        for key in path_dict:
            # Prepare correct_calculator
            correct_calculator = AutoCorrectCalculator()
            # Prepare power_calculator
            if path_dict[key]["framework_name"] == "scaling":
                power_calculator = ScalingLawCalculator()
            else:
                power_calculator = AutoPowerCalculator(
                                    reason_model=path_dict[key]["reason_model"],
                                    represent_model=path_dict[key]["represent_model"],
                                    distance_model = path_dict[key].get("distance_model", "projection_length"),
                                    task_config=task_config,
                                    model_config=model_config,
                                    represent_config=represent_config
                                )
            # Annotate Data & Get Point
            draw_data, temp_middle_res, temp_fine_grain_res = self.draw_points(
                path_dict[key]["data_path"],
                path_dict[key]["enable_cot"],
                split_name=key,
                force_load=True,
                power_calculator=power_calculator,
                correct_calculator=correct_calculator,
                origin_data=origin_data,
                task_config=task_config,
                context_data=context_data,
            )
            middle_res[key] = temp_middle_res
            fine_grain_res[key] = temp_fine_grain_res
            # Prepare analysis data format
            # dict_p_list[key] = p_list
            
            
            for task in draw_data:
                for i, (acc, p, idx) in enumerate(zip(draw_data[task]["acc"], draw_data[task]["p"], draw_data[task]["index"])):
                    if acc == 1:
                        continue
                    if acc == 0 and skip_zero:
                        continue
                    task_name = "-".join(idx[0].split("-")[:-2])
                    if (len(key_list) == 0 or judge_in_list(task_name, key_list)) and not judge_in_list(task_name, ignore_list): #  and acc > 0.5 and p<200
                        res_data["acc"].append(acc)
                        res_data["p"].append(p)
                        
                        if path_dict[key]["draw_mode"] == "task":
                            res_data["class"].append(task)
                        elif path_dict[key]["draw_mode"] == "dataset":
                            res_data["class"].append(task.split("-")[0])
                        elif path_dict[key]["draw_mode"] == "split":
                            res_data["class"].append(key)
                            # res_data["class"].append(task)
                        else:
                            res_data["class"].append("unified")
                        
                        # if acc>0.7 and p < 110 and "MATH-Alge" in idx[0]:
                        #     print("Acc: ", acc, "\nP:", p, "\nID: ", idx)
                        # if acc>0.7 and p < 420:
                        #     print(idx)
                        # print("Acc: ", acc, "\nP:", p, "\nID: ", idx)
                        # standard_value = acc*100+25
                        # if (standard_value-25>=p or p>=standard_value+50) and len(draw_data[task]["acc"])>1:
                        #     print("Acc: ", acc, "\tP:", p, "\tSTANDARD P:", standard_value, "\nID: ", idx)
        if print_split_cor and not unified_draw:
            for key in path_dict:
                temp_acc = [x for x, y in  zip(res_data["acc"], res_data["class"]) if y == key]
                temp_p = [x for x, y in  zip(res_data["p"], res_data["class"]) if y == key]
                print(f"{key} Corr", stats.spearmanr(temp_acc, temp_p))
                slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(temp_acc, temp_p)
                r_2 = r2_score([acc*slope + intercept for acc in temp_acc], [p for p in temp_p])
                # mse = mean_squared_error([acc*slope + intercept for acc in res_data["acc"]], [p for p in res_data["p"]])
                print(f"R-value: {r_value:.6f}")
                print(f"R-squared: {r_value**2:.6f}")
                print(f"R^2: {r_2:.6f}")
        spearman_ = stats.spearmanr(res_data["acc"], res_data["p"])
        print(spearman_)
        # print(res_data["acc"], res_data["p"])
        slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(res_data["acc"], res_data["p"])
        r_2 = r2_score([acc*slope + intercept for acc in res_data["acc"]], [p for p in res_data["p"]])
        # mse = mean_squared_error([acc*slope + intercept for acc in res_data["acc"]], [p for p in res_data["p"]])
        print(f"R-value: {r_value:.6f}")
        print(f"R-squared: {r_value**2:.6f}")
        print(f"R^2: {r_2:.6f}")
        # print(f"RMSE: {np.sqrt(mse):.6f}")
        middle_res[key]["Spearman"] = spearman_.statistic
        middle_res[key]["R-value"] = r_value
        middle_res[key]["R^2"] = r_2
        print("TASK NUMBER: ", len(set(res_data["class"])))
        write_jsonl("task.jsonl", sorted(list(set(res_data["class"]))), "w")
        if draw_flag:
            # print(slope, intercept)
            if draw_group:
                fig, ax_kwargs = plt.subplots(figsize=(6, 6))
                if len(path_dict) == 4:
                    color_list = [(98,40,158), (150,73,136), (200,106,114), (239,175,83)]
                else:
                    color_list = [(98,40,158), (200,106,114), (239,175,83)]
                color_list.reverse()
                color_list = [(x/256.0, y/256.0, z/256.0) for x, y, z in color_list]
                for i, key in enumerate(path_dict):
                    confidence_ellipse(np.array([x for _i, x in enumerate(res_data["acc"]) if res_data["class"][_i] == key]), np.array([x for _i, x in enumerate(res_data["p"]) if res_data["class"][_i] == key]), ax_kwargs, n_std= 0.95,
                                alpha=0.5, facecolor=color_list[i], edgecolor=color_list[i])
                    ax_kwargs.scatter(np.array([x for _i, x in enumerate(res_data["acc"]) if res_data["class"][_i] == key]), np.array([x for _i, x in enumerate(res_data["p"]) if res_data["class"][_i] == key]), c=[color_list[i] for _i, x in enumerate(res_data["p"]) if res_data["class"][_i] == key], s=10)
                if save_path != "":
                    plt.savefig(save_path, format='svg')
                plt.show()
            else:
                if figure_type == "online":
                    fig = px.scatter(
                                            data_frame=DataFrame(res_data),
                                            x="acc", y="p", hover_name="class", color="class" #color='petal_length',
                                        )
                    fig.show()
                    # if specific_color:
                    #     color_list = [(98,40,158), (200,106,114), (239,175,83)]
                    #     color_list.reverse()
                    #     color_list = [(x/256.0, y/256.0, z/256.0) for x, y, z in color_list]
                        # g = sns.scatterplot(
                        #     data=DataFrame(res_data),
                        #     x="acc", y="p", hue="class",
                        #     # height=5, palette=color_list, 
                        # )
                        # g.legend_.set_title(None)
                    
                    
                    
                elif figure_type == "histplot":
                    
                    color_list = ["mako", "plasma"]
                    for i, key in enumerate(path_dict):
                        acc_list = [x for _i, x in enumerate(res_data["acc"]) if res_data["class"][_i] == key]
                        p_list = [x for _i, x in enumerate(res_data["p"]) if res_data["class"][_i] == key]
                        
                        sns.scatterplot(x=acc_list, y=p_list, s=15, color=".15")
                        sns.histplot(
                            x=acc_list, y=p_list, bins=20, pthresh=.001, cmap=color_list[i])
                        sns.kdeplot(
                            x=acc_list, y=p_list, levels=6, color="w", linewidths=1)
                        if save_path != "":
                            save_path = save_path.split(".")[0]+"-"+key +".svg"
                            plt.savefig(save_path, format='svg')
                        plt.show()
                        # break
                elif figure_type == "lmplot":
                    g = sns.lmplot(
                        data=DataFrame(res_data),
                        x="acc", y="p", hue="class",
                        height=5, robust=True,
                    )
                    if save_path != "":
                        plt.savefig(save_path, format='svg')
                    plt.show()
                else:
                    # g = sns.plot(
                    #     data=DataFrame(res_data),
                    #     x="acc", y="p", hue="class",
                    #     height=5,
                    # )
                    
                    g = sns.scatterplot(
                            data=DataFrame(res_data),
                            x="acc", y="p", hue="class",
                            # height=5, palette=color_list, 
                        )
                    if save_path != "":
                        plt.savefig(save_path, format='svg')
                    plt.show()
            # plt.legend([], [], frameon=False)
        
        if return_fine_grain:
            return middle_res, fine_grain_res
        return middle_res
    
    def __get_spearman__(self, path_dict, task_config=None, model_config=None, origin_data=None):
        res_data = {"acc": [], "p": [], "class": []}
    
        dict_p_list = {}
        middle_res = {}
        key_list = [] # "SuperGPQA-" "BigGSM++", "GSM", "MMLU-Pro-math", "MMLU-Pro-chemistry",
        ignore_list = ["BBH-b", "BBH-c", "BBH-d", "BBH-e", "BBH-f", "BBH-g", "BBH-h", "SuperGPQA-Patho", "SuperGPQA-Design", "SuperGPQA-Labor", "SuperGPQA-Sports", "SuperGPQA-Genetics", "MGSM", "HotpotQA", "BBH-logical_deduction_seven_objects", "BBH-sports", "BBH-word_sorting", "BBH-web", "MMLU-sociology", "SuperGPQA-Traditional Chinese Pharmacy", "MMLU-moral_scenarios", "BBH-tracking_shuffled_objects"] # "MMLU-Pro-physics", "BBH", "MMLU", "MGSM"
        for key in path_dict:
            # Prepare correct_calculator
            correct_calculator = AutoCorrectCalculator()
            # Prepare power_calculator
            power_calculator = AutoPowerCalculator(
                                reason_model=path_dict[key]["reason_model"],
                                represent_model=path_dict[key]["represent_model"],
                                distance_model=path_dict[key].get("distance_model", "projection_length"),
                                task_config=task_config,
                                model_config=model_config
                            )
            # Annotate Data & Get Point
            draw_data, p_list, temp_middle_res = self.draw_points(
                path_dict[key]["data_path"], 
                path_dict[key]["enable_cot"],
                split_name=key,
                power_calculator=power_calculator,
                correct_calculator=correct_calculator,
                origin_data=origin_data
            )
            middle_res[key] = temp_middle_res
            # Prepare analysis data format
            dict_p_list[key] = p_list
            for task in draw_data:
                for i, (acc, p, idx) in enumerate(zip(draw_data[task]["acc"], draw_data[task]["p"], draw_data[task]["index"])):
                    if acc == 1:
                        continue
                    task_name = "-".join(idx[0].split("-")[:-2])
                    if (len(key_list) == 0 or judge_in_list(task_name, key_list)) and not judge_in_list(task_name, ignore_list): #  and acc > 0.5 and p<200
                        res_data["acc"].append(acc)
                        res_data["p"].append(p)
                        res_data["class"].append(task)
                        # if acc>0.7 and p < 110 and "MATH-Alge" in idx[0]:
                        #     print(idx)
                        # print("Acc: ", acc, "\nP:", p, "\nID: ", idx)
                        # if acc*150-25>p:
                            # print("Acc: ", acc, "\nP:", p, "\nID: ", idx)
        
        spearman_value = stats.spearmanr(res_data["acc"], res_data["p"])
        
        slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(res_data["acc"], res_data["p"])
        return spearman_value.correlation, spearman_value.pvalue, r_value
    
    def calculate_config(self, path_dict, task_config=None, model_config=None, origin_data=None):
        spearman_value, pvalue, r2 = self.__get_spearman__(path_dict, task_config,model_config, origin_data)
        last_spearman_value = spearman_value
        print("#####BEGIN#####\nSpearmanr: ", spearman_value, "\tp_value: ", pvalue, "\tR^2: ", r2)
        MAX_TEST_TIME = 26
        for idx, key in enumerate(tqdm(task_config)):
            if idx < 14:
                continue
            temp_task_config = deepcopy(task_config)
            test_time = 0
            for num in range(-10, 10, 2):
                
                if test_time > MAX_TEST_TIME:
                    break
                print("Test: ", max(task_config[key] + num * 1.0 / 10, 0))
                temp_task_config[key] = max(task_config[key] + num * 1.0 / 10, 0)
                if temp_task_config[key] == 0:
                    continue
                spearman_value, pvalue, r2 = self.__get_spearman__(path_dict, temp_task_config)
                print("Spearmanr: ", spearman_value, "\tp_value: ", pvalue, "\tR^2: ", r2)
                if spearman_value > last_spearman_value:
                    print(f"Upated: {last_spearman_value} to {spearman_value}")
                    print(f"KEY {key}: {temp_task_config[key]}")
                    last_spearman_value = spearman_value
                    task_config = temp_task_config
                    write_yaml("config/task_constant_v2.yaml", temp_task_config)
                else:
                    test_time += 1
        return task_config
    
    def calculate_config_by_func(self, path_dict, task_config=None, model_config=None):
        last_spearman_value = self.__get_spearman__(path_dict, task_config,model_config)[0]
        print("#####BEGIN#####\nSpearmanr: ", spearman_value, "\tp_value: ", pvalue, "\tR^2: ", r2)
        for idx, key in enumerate(tqdm(task_config)):
            temp_task_config = deepcopy(task_config)
            
            for num in range(-10, 10, 2):
                print("Test: ", max(task_config[key] + num * 1.0 / 10, 0))
                temp_task_config[key] = max(task_config[key] + num * 1.0 / 10, 0)
                if temp_task_config[key] == 0:
                    continue
                spearman_value, pvalue, r2 = self.__get_spearman__(path_dict, temp_task_config)
                print("Spearmanr: ", spearman_value, "\tp_value: ", pvalue, "\tR^2: ", r2)
                if spearman_value > last_spearman_value:
                    print(f"Updated: {last_spearman_value} to {spearman_value}")
                    print(f"KEY {key}: {temp_task_config[key]}")
                    last_spearman_value = spearman_value
                    task_config = temp_task_config
                    write_yaml("config/task_constant_v2.yaml", temp_task_config)
            
        return task_config