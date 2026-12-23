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
        "exact-match": ["""Ron is part of a book club that allows each member to take a turn picking a new book every week. The club is made up of three couples and five single people along with Ron and his wife. How many times a year does Ron get to pick a new book?""",
    """The government donated tons of sand to four Cities. City A received 16 1/2 tons of sand, City B received 26 tons of sand, and City C received 24 1/2 tons of sand. The supplier lost the data for City D; however, they know the total for all four cities was 95 tons. How many tons of sand did City D receive?""",
    """Kat gets a 95% on her first math test and an 80% on her second math test. If she wants an average grade of at least 90% in her math class, what does she need to get on her third final math test?"""],
        "multi-choice": ["""One afternoon, a pilot was flying a small airplane when it suddenly ran out of gas. As he was coming in for an emergency landing, the plane crossed into a neighboring state at a very low altitude. At this time, a 9-year-old boy was walking to school when he was struck and injured by an object, which may have fallen from the plane. In federal court, a negligence suit was brought against the pilot by the father of the boy for his son. Accompanied by his father, the boy had visited an attorney for preliminary discussions regarding the case. However, the father did not retain the attorney to represent his son in the lawsuit. Instead, the father hired another lawyer to handle the case. At trial, the pilot's attorney calls the consulting attorney to testify what the boy had said to him regarding his physical condition during the consultation that the attorney had had with the boy and his father. The attorney's testimony is""",
    """A state statute provides: "Whenever a person knows or should know that he (or she) is being arrested by a police officer, it is the duty of such person to refrain from using force or any weapon in resisting arrest. " Violation of the statute is made punishable by fine and/or imprisonment. One morning, there was a bank robbery in the state. That afternoon, a police officer arrested a suspect who he believed was involved in the crime. However, the police officer and the suspect have given different accounts concerning what happened next. According to the police officer, after the suspect was apprehended, he resisted arrest and hit the police officer in the mouth with his fist. The police officer, who was momentarily stunned, pulled out his nightstick and struck the suspect over the head with it. On the other hand, the suspect claimed that after he was arrested, he cursed at the policeman, whereupon the police officer began hitting the suspect with his nightstick. To avoid being hit again, the suspect hit the police officer with his fist, knocking him down. The suspect was charged with assault. The suspect should be found""",
    """A taxpayer was notified by the government that her individual income tax was underpaid by $1,012. 69. The taxpayer retained an attorney to represent her in contesting the assessment. During the preparation of his client's case, the attorney suggested that it might be a good idea if the taxpayer hired an accountant to organize her records and prepare a financial statement for the year in question. Following the attorney's advice, the taxpayer consulted an accountant, an old family friend, who prepared a financial statement, which the attorney referred to at trial. During the trial, the attorney representing the government called the accountant to testif' about statements that the taxpayer made to him. The accountant's proposed testimony is"""]}
    for key in input_str:
        for req in tqdm(input_str[key]):
            encoded_input = tokenizer(req, return_tensors='pt', max_length=512).to("cuda")
            train_data[key].append(encoder(**encoded_input)[-1].tolist()[0])
        
    return train_data

def run():

        
        model_name_dict = {
            "bert": "bert-base-uncased",
            "roberta": "roberta-base",
            "bge": "BAAI/bge-m3",
        }
        for model in model_name_dict.keys():
            
            test_data_path = fr"semantic/{model}_embed.jsonl"
            tokenizer = AutoTokenizer.from_pretrained(model_name_dict[model]) # BAAI/bge-m3 , roberta-base, bert-base-uncased
            encoder = AutoModel.from_pretrained(model_name_dict[model]).to("cuda")
            test_data = read_jsonl(test_data_path)
            train_data = compute_icl_embed(tokenizer, encoder)
            for distance_metric in ["euclidean", "cosine", "projection", "cityblock", "chebyshev"]: # , "correlation", "cityblock", "chebyshev", "mahalanobis", "manhattan", 
                if os.path.exists(f"experiments/theory-verification/itl-verification/map/{model}_{distance_metric}.jsonl"):
                    continue
                VI = compute_inverse_covariance(torch.tensor(train_data["exact-match"]).numpy()) if 'mahalanobis' == distance_metric else None
                res_list = []
                for i, test_d in enumerate(tqdm(test_data)):
                    idx_list = []
                    test_embed = torch.tensor(test_d["embed"])

                    for t_i, train_d in enumerate(train_data[test_d.get("task_type", "exact-match")]):
                        train_embed = torch.tensor(train_d)
                        if distance_metric == 'mahalanobis':
                            flux = cdist([train_embed.numpy()], [test_embed.numpy()], metric='mahalanobis', VI=VI)[0][0]
                        elif distance_metric == 'projection':
                            norm_test = torch.norm(test_embed)
                            flux = torch.dot(test_embed, train_embed) / norm_test
                        else:
                            flux = cdist([train_embed.numpy()], [test_embed.numpy()], metric=distance_metric)
                        
                        idx_list.append({"flux": flux.item()})
                    
                    test_data[i]["demo_list"] = idx_list
                    res_list.append({"id": test_data[i]["id"], "flux_list": idx_list})
                write_jsonl(f"experiments/theory-verification/itl-verification/map/{model}_{distance_metric}.jsonl", res_list, "w")

if __name__ == "__main__":
    fire.Fire(run)