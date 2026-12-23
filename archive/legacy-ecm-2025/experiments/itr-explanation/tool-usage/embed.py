import os
import numpy as np
import torch
from tqdm import tqdm
from utils.tools import read_jsonl, write_jsonl
import fire
from scipy.spatial.distance import cdist
from transformers import AutoModel, AutoTokenizer


def compute_inverse_covariance(demo_embeddings):
    embeddings = demo_embeddings.tolist()
    covariance_matrix = np.cov(embeddings, rowvar=False)
    return np.linalg.inv(covariance_matrix)

def compute_icl_embed(tokenizer, encoder):
    train_data = {"exact-match": [], "multi-choice": []}
    input_str = {
        "exact-match": ["Leo's assignment was divided into three parts. He finished the first part of his assignment in 25 minutes. It took him twice as long to finish the second part. If he was able to finish his assignment in 2 hours, how many minutes did Leo finish the third part of the assignment?",
    "Liza bought 10 kilograms of butter to make cookies. She used one-half of it for chocolate chip cookies, one-fifth of it for peanut butter cookies, and one-third of the remaining butter for sugar cookies. How many kilograms of butter are left after making those three kinds of cookies?",
    "Tina makes $18 an hour.  If she works more than 8 hours per shift, she is eligible for overtime, which is paid by your hourly wage + 1/2 your hourly wage.  If she works 10 hours every day for 5 days, how much money does she make?"]}
    for key in input_str:
        for req in tqdm(input_str[key]):
            encoded_input = tokenizer(req, return_tensors='pt', max_length=512).to("cuda")
            train_data[key].append(encoder(**encoded_input)[-1].tolist()[0])
        
    return train_data

def run(
        model="bge",
        distance_metric="projection", 
    ):

        
        model_name_dict = {
            "bert": "bert-base-uncased",
            "roberta": "roberta-base",
            "bge": "BAAI/bge-m3",
        }
        test_data_path = fr"semantic/{model}_embed.jsonl"
        tokenizer = AutoTokenizer.from_pretrained(model_name_dict[model])
        encoder = AutoModel.from_pretrained(model_name_dict[model]).to("cuda")
        test_data = read_jsonl(test_data_path)
        train_data = compute_icl_embed(tokenizer, encoder)
        res_list = []
        for i, test_d in enumerate(tqdm(test_data)):
            
            idx_list = []
            test_embed = torch.tensor(test_d["embed"])
            

            for t_i, train_d in enumerate(train_data[test_d.get("task_type", "exact-match")]):
                train_embed = torch.tensor(train_d)
                if distance_metric == 'projection':
                    norm_test = torch.norm(test_embed)
                    flux = torch.dot(test_embed, train_embed) / norm_test
                else:
                    flux = cdist([train_embed.numpy()], [test_embed.numpy()], metric=distance_metric)
                
                idx_list.append({"flux": flux.item()})
                
            
            test_data[i]["demo_list"] = idx_list
            res_list.append({"id": test_data[i]["id"], "flux_list": idx_list})
        write_jsonl(f"experiments/itr-explanation/tool-usage/data/{model}_{distance_metric}.jsonl", res_list, "w")

if __name__ == "__main__":
    fire.Fire(run)