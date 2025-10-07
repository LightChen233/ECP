import os
print("###########ITR###########")
model_list = ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash", "gpt-3.5-turbo", "gpt-4o", "gpt-4o-mini", "deepseek-r1-250120", "qwen2.5-7B-instruct", "qwen2.5-72B-instruct"]
for model in model_list:
    os.system(f"python experiments/theory-verification/itr-verification/draw.py --model {model}")

print("########### ITL ###########")
os.system("python experiments/theory-verification/itl-verification/draw.py --model gpt-3.5-turbo --represent_model bge --distance_model projection")
os.system("python experiments/theory-verification/itl-verification/draw.py --model gpt-3.5-turbo --represent_model bge --distance_model no_distance")
os.system("python experiments/theory-verification/itl-verification/draw.py --model gpt-3.5-turbo --represent_model bge --distance_model cosine")
os.system("python experiments/theory-verification/itl-verification/draw.py --model gpt-3.5-turbo --represent_model bge --distance_model euclidean")
os.system("python experiments/theory-verification/itl-verification/draw.py --model gpt-3.5-turbo --represent_model roberta --distance_model projection")
os.system("python experiments/theory-verification/itl-verification/draw.py --model gpt-3.5-turbo --represent_model bert --distance_model projection")


print("########### NO-ITR ###########")
os.system("python experiments/itr-explanation/no-cot/draw.py")

print("########### Consistency ###########")
os.system("python experiments/itr-explanation/self-consistency/draw.py")

print("########### Tool/PoT ###########")
os.system("python experiments/itr-explanation/tool-usage/draw.py")

print("###########Synthetic-CoT###########")
os.system("python experiments/itl-explanation/synthetic-cot/draw.py")


print("########### META-Recognition ###########")
os.system("python experiments/itl-explanation/meta-recognition/draw.py")


print("########### Few-Shot ###########")
os.system("python experiments/itl-exploration/few-shot/draw.py")

print("########### Diversity ###########")
os.system("python experiments/itl-exploration/diversity/eval_dd_icl.py")
os.system("python experiments/itl-exploration/diversity/eval_sd_ds_icl.py")


print("########### Demo-Optimization ###########")
os.system("python experiments/itl-exploration/demo_optimize/step_5_draw.py")