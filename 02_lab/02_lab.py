import json
import hashlib
import numpy as np
import os
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ================= 配置区 =================
CORPUS_FILE = "corpus.jsonl"
CLAIMS_DEV_FILE = "claims_dev.jsonl"
MODEL_NAME = "all-MiniLM-L6-v2"  # 你可以换成 BAAI/bge-small-en-v1.5
K = 3
TOKEN_BUDGET = 2048


# ==========================================

def claim_label(claim):
    """提取 claim 的标签 (SUPPORT, CONTRADICT, NOINFO)"""
    labels = {r["label"] for rs in claim["evidence"].values() for r in rs}
    if not claim["evidence"]:
        return "NOINFO"
    return labels.pop() if len(labels) == 1 else None


def split_dev(claims, per_class=30):
    """按照实验要求划分 dev 集"""
    by_class = {}
    for c in claims:
        label = claim_label(c)
        if label:
            by_class.setdefault(label, []).append(c["id"])

    dev_ids, holdout_ids = [], []
    for label in ("SUPPORT", "CONTRADICT", "NOINFO"):
        ids = sorted(by_class[label], key=lambda i: hashlib.sha256(f"scifact:{i}".encode()).hexdigest())
        dev_ids += ids[:per_class]
        holdout_ids += ids[per_class:]
    return dev_ids, holdout_ids


def load_data():
    corpus = {}
    with open(CORPUS_FILE, 'r') as f:
        for line in f:
            doc = json.loads(line)
            # 拼接标题和正文
            text = doc["title"] + " " + " ".join(doc["abstract"])
            corpus[doc["doc_id"]] = {"title": doc["title"], "abstract": doc["abstract"], "text": text}

    claims = {}
    with open(CLAIMS_DEV_FILE, 'r') as f:
        for line in f:
            c = json.loads(line)
            claims[c["id"]] = c

    return corpus, claims


def build_index(corpus, model):
    """构建向量索引"""
    doc_ids = list(corpus.keys())
    texts = [corpus[did]["text"] for did in doc_ids]

    print("Encoding corpus...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    # 归一化以便计算余弦相似度
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return doc_ids, embeddings


def retrieve(query, model, doc_ids, embeddings, k=5):
    """检索 Top-K 文档"""
    q_emb = model.encode([query], convert_to_numpy=True)[0]
    q_emb = q_emb / np.linalg.norm(q_emb)

    # 计算余弦相似度
    scores = np.dot(embeddings, q_emb)
    top_k_idx = np.argsort(scores)[::-1][:k]

    results = []
    for idx in top_k_idx:
        results.append({"doc_id": doc_ids[idx], "score": float(scores[idx])})
    return results


def build_context(retrieved_docs, corpus, token_budget=2048, tokenizer=None):
    """按照 Token 预算组装上下文"""
    context_str = ""
    passed_docs = []

    # 简单估算，如果不用 tokenizer，直接按字符数截断 (1 token ≈ 4 chars)
    current_tokens = 0

    for doc in retrieved_docs:
        doc_id = doc["doc_id"]
        title = corpus[doc_id]["title"]
        abstract = corpus[doc_id]["abstract"]

        # 格式化文档内容
        doc_text = f"Document ID: {doc_id}\nTitle: {title}\n"
        for i, sent in enumerate(abstract):
            doc_text += f"[{i}] {sent}\n"

        # 粗略计算 token (如果有 tokenizer 请替换)
        doc_tokens = len(doc_text) // 4

        if current_tokens + doc_tokens > token_budget:
            break

        context_str += doc_text + "\n"
        passed_docs.append({"doc_id": doc_id, "sentences": list(range(len(abstract)))})
        current_tokens += doc_tokens

    return context_str, passed_docs


def evaluate_retrieval(claim, retrieved, k):
    """计算 Hit@k, Recall@k, RR@k (强化兼容版)"""
    if claim_label(claim) == "NOINFO":
        return None

    # 强行提取所有的 gold doc_id，无论 key 是什么类型，全部转成字符串
    gold_docs = set()
    for key, val in claim["evidence"].items():
        # 兼容直接存 doc_id 或存了 dict 的情况
        if isinstance(val, list):
            gold_docs.add(str(key))
        elif isinstance(val, dict):
            gold_docs.add(str(val.get("doc_id", key)))
        else:
            gold_docs.add(str(key))

    # 强行把检索到的 doc_id 也全部转成字符串
    retrieved_docs = [str(d["doc_id"]) for d in retrieved[:k]]

    hits = [1 if d in gold_docs else 0 for d in retrieved_docs]

    hit_at_k = 1 if sum(hits) > 0 else 0
    recall_at_k = sum(hits) / len(gold_docs) if len(gold_docs) > 0 else 0

    rr_at_k = 0.0
    for i, d in enumerate(retrieved_docs):
        if d in gold_docs:
            rr_at_k = 1.0 / (i + 1)
            break

    return hit_at_k, recall_at_k, rr_at_k


# 这里替换为你实际的 LLM 调用代码
def call_llm(mode, claim_text, context, oracle_context=None):
    """模拟 LLM 调用 (需替换为真实 API 请求)"""
    # 在实际代码中，这里需要构造 prompt 并请求 OpenAI/vLLM
    # 返回值为解析后的 JSON
    pass


if __name__ == "__main__":
    # 1. 加载数据
    print("Loading data...")
    corpus, claims = load_data()
    dev_ids, _ = split_dev(list(claims.values()))

    # 2. 初始化模型和索引
    print(f"Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    doc_ids, embeddings = build_index(corpus, model)

    # 3. 检索评估 (对应 4.2)
    metrics = {1: [], 3: [], 5: []}
    print("\nEvaluating Retrieval...")
    for cid in tqdm(dev_ids):
        claim = claims[cid]
        retrieved = retrieve(claim["claim"], model, doc_ids, embeddings, k=5)

        for k in metrics.keys():
            res = evaluate_retrieval(claim, retrieved, k)
            if res:
                metrics[k].append(res)

    for k, res_list in metrics.items():
        if not res_list: continue
        hit = np.mean([r[0] for r in res_list])
        recall = np.mean([r[1] for r in res_list])
        mrr = np.mean([r[2] for r in res_list])
        print(f"k={k}: Hit@{k}={hit:.3f}, Recall@{k}={recall:.3f}, MRR@{k}={mrr:.3f}")

    # 4. 生成实验 (此处仅展示 prompt 拼接逻辑，实际需调用 LLM API)
    print("\nPreparing RAG Prompts (Example for 1 claim)...")
    sample_claim = claims[dev_ids[0]]
    retrieved = retrieve(sample_claim["claim"], model, doc_ids, embeddings, k=3)
    context, passed_docs = build_context(retrieved, corpus, token_budget=TOKEN_BUDGET)

    print(f"Claim: {sample_claim['claim']}")
    print(f"Passed Docs: {passed_docs}")
    # 下一步：将 context 和 claim 传入 LLM 进行生成