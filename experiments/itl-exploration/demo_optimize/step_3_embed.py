'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2025-04-26 17:52:02
LastEditTime: 2025-04-27 13:36:14
Description: 

'''
import os

import torch
from tqdm import tqdm
os.environ['HF_ENDPOINT']= 'https://hf-mirror.com'
from utils.tools import read_jsonl, write_jsonl
from transformers import AutoModel, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
model = AutoModel.from_pretrained("BAAI/bge-m3").to("cuda") 
for key in ["res-01", "res-05", "res-08", ]:
    for i in tqdm(range(1,16)):
        temp = key.split("-")[-1]
        data_path = fr"experiments/itl-exploration/demo_optimize/request_data/{key}/unified-{i}-tp-{temp}.jsonl"
        
        request_data = read_jsonl(data_path)
        data_list = []
        
        for req in tqdm(request_data):
            test_question = req['origin']['question']
            if "Question: " in req['pred'][0]['content'][0]['text']:
                train_question = req['pred'][0]['content'][0]['text'].split("Question: ")[1:-1]
            else:
                train_question = [x.split("[[Answer]]")[0] for x in req['pred'][0]['content'][0]['text'].split("[[Question]]")[1:-1]]
            test_embed = model(**tokenizer(test_question.strip(), return_tensors='pt', max_length=512).to("cuda"))[-1][0]
            norm_test = torch.norm(test_embed)
            req["origin"]["demo_list"] = []
            for idx, tq in enumerate(train_question):
                
                encoded_input = tokenizer(tq.strip(), return_tensors='pt', max_length=512).to("cuda")
                train_embed = model(**encoded_input)[-1][0]
                flux = torch.dot(test_embed, train_embed) / norm_test
                req["origin"]["demo_list"].append({"index": str(idx), "flux": flux.item()})
            req["origin"]["demo_list"] = sorted(req["origin"]["demo_list"], key=lambda x: x["flux"], reverse=True)
            data_list.append(req)

        write_jsonl(data_path, data_list, "w")