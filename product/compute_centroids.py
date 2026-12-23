"""预计算每个 task 的 embedding 质心, 用于 embedding 相似度匹配"""
import os, json, random
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
EMB_MODEL = "text-embedding-3-small"
SAMPLES_PER_TASK = 20

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)

# ── 加载题目, 按 task 分组 ──
task_questions = {}
with open(os.path.join(ROOT, "data", "all_data.jsonl")) as f:
    for line in f:
        obj = json.loads(line)
        parts = obj["id"].rsplit("-", 2)
        if len(parts) == 3:
            task_name = parts[0]
        else:
            continue
        text = obj.get("question", "")
        if text:
            task_questions.setdefault(task_name, []).append(text)

print(f"Tasks: {len(task_questions)}")
print(f"Total questions: {sum(len(v) for v in task_questions.values())}")

# ── 采样 + embedding ──
random.seed(42)
task_names = sorted(task_questions.keys())
all_texts = []
task_indices = {}  # task_name → (start, end) in all_texts

for tname in task_names:
    qs = task_questions[tname]
    sampled = random.sample(qs, min(SAMPLES_PER_TASK, len(qs)))
    start = len(all_texts)
    all_texts.extend(sampled)
    task_indices[tname] = (start, len(all_texts))

print(f"Total texts to embed: {len(all_texts)}")

# 分批 embedding (max 2048 per batch)
BATCH = 2048
all_embs = []
for i in range(0, len(all_texts), BATCH):
    batch = all_texts[i:i+BATCH]
    resp = client.embeddings.create(input=batch, model=EMB_MODEL)
    embs = [d.embedding for d in resp.data]
    all_embs.extend(embs)
    print(f"  Embedded {min(i+BATCH, len(all_texts))}/{len(all_texts)}")

all_embs = np.array(all_embs, dtype=np.float32)
print(f"Embedding matrix: {all_embs.shape}")

# ── 计算质心 (L2 归一化) ──
centroids = {}
for tname in task_names:
    start, end = task_indices[tname]
    centroid = all_embs[start:end].mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-12
    centroids[tname] = centroid

# ── 保存 ──
out_path = os.path.join(BASE, "task_centroids.npz")
np.savez_compressed(out_path,
    task_names=np.array(task_names),
    centroids=np.stack([centroids[t] for t in task_names]))
print(f"\n保存到 {out_path}")
print(f"Tasks: {len(task_names)}, Dim: {all_embs.shape[1]}")
