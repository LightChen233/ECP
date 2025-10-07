'''
Author: Qiguang Chen
LastEditors: Qiguang Chen
Date: 2024-07-27 09:52:35
LastEditTime: 2025-04-22 14:17:22
Description: 

'''
import os

from tqdm import tqdm
os.environ['HF_ENDPOINT']= 'https://hf-mirror.com'
from utils.tools import read_jsonl, write_jsonl
from transformers import AutoModel, AutoTokenizer
# import torch
# SPLIT = "train"
data_path = fr"data/annotated-all-test-v2.jsonl"
request_data = read_jsonl(data_path)
data_list = []
tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
model = AutoModel.from_pretrained("BAAI/bge-m3").to("cuda") # BAAI/bge-m3 , roberta-base, bert-base-uncased
for req in tqdm(request_data):
    encoded_input = tokenizer(req["question"].replace("_", " "), return_tensors='pt', max_length=512).to("cuda")
    output = model(**encoded_input)[-1].tolist()[0]
    req["embed"] = output
    data_list.append(req)

write_jsonl(fr"semantic/bge_embed.jsonl", data_list, "w")