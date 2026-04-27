from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
import os

# 加载环境变量
load_dotenv()
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")

# 初始化通义千问客户端
client = OpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# ---------------------- 1. 定义余弦相似度计算函数 ----------------------
def cosine_similarity(vector_a, vector_b):
    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)
    return np.dot(vector_a, vector_b) / (
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )

# ---------------------- 2. 待处理文本列表 ----------------------
texts = [
    "我喜欢自然语言处理，尤其是大语言模型。",
    "大模型可以完成文本生成、摘要和问答任务。",
    "今天学校食堂的红烧肉很好吃。",
    "语义向量可以用来计算两个句子的相似度。",
]

# ---------------------- 3. 获取所有句子的向量 ----------------------
vectors = []
print("正在获取句子向量...")
for text in texts:
    response = client.embeddings.create(
        model="text-embedding-v4",  # 题目指定的阿里 Embedding 模型
        input=text
    )
    vector = response.data[0].embedding
    vectors.append(vector)
    print(f"已处理：{text}")

# ---------------------- 4. 计算并打印两两相似度 ----------------------
print("\n===== 句子两两相似度 =====")
for i in range(len(texts)):
    for j in range(i + 1, len(texts)):
        sim = cosine_similarity(vectors[i], vectors[j])
        print(f"[{i+1}] {texts[i]}")
        print(f"[{j+1}] {texts[j]}")
        print(f"相似度：{sim:.4f}\n")

# ---------------------- 5. 查找与目标句子最相似的文本 ----------------------
target_sentence = "语义向量有哪些作用"
print(f"\n===== 与「{target_sentence}」最相似的句子 =====")

# 获取目标句子的向量
target_response = client.embeddings.create(
    model="text-embedding-v4",
    input=target_sentence
)
target_vector = target_response.data[0].embedding

# 计算与所有句子的相似度，找到最高的那个
max_sim = -1
most_similar_text = ""
for idx, vec in enumerate(vectors):
    sim = cosine_similarity(target_vector, vec)
    if sim > max_sim:
        max_sim = sim
        most_similar_text = texts[idx]

print(f"最相似句子：{most_similar_text}")
print(f"相似度：{max_sim:.4f}")