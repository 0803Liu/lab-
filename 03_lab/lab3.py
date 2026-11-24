import json
import hashlib
import numpy as np
import os
import re
import time
from sentence_transformers import SentenceTransformer, CrossEncoder
from tqdm import tqdm
import bm25s

# ================= 配置区 =================
# 使用绝对路径，直接读取 02_lab 里的数据集，无需复制文件
CORPUS_FILE = "/Users/liushenao/PycharmProjects/PythonProject/0-8/02_lab/corpus.jsonl"
CLAIMS_DEV_FILE = "/Users/liushenao/PycharmProjects/PythonProject/0-8/02_lab/claims_dev.jsonl"

MODEL_NAME = "all-MiniLM-L6-v2"
CE_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
K = 3
TOKEN_BUDGET = 2048


# ==========================================

def claim_label(claim):
    labels = {r["label"] for rs in claim["evidence"].values() for r in rs}
    if not claim["evidence"]: return "NOINFO"
    return labels.pop() if len(labels) == 1 else None


def load_data():
    corpus = {}
    with open(CORPUS_FILE, 'r') as f:
        for line in f:
            doc = json.loads(line)
            text = doc["title"] + " " + " ".join(doc["abstract"])
            corpus[str(doc["doc_id"])] = {"title": doc["title"], "abstract": doc["abstract"], "text": text}

    claims = {}
    with open(CLAIMS_DEV_FILE, 'r') as f:
        for line in f:
            c = json.loads(line)
            claims[c["id"]] = c
    return corpus, claims


# ---------------- BM25 检索 ----------------
def build_bm25(corpus):
    doc_ids = list(corpus.keys())
    texts = [corpus[did]["text"] for did in doc_ids]

    # 题目要求的简单分词
    def tokenize(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    corpus_tokens = [tokenize(t) for t in texts]
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    return retriever, doc_ids, tokenize


# ---------------- 向量检索 ----------------
def build_dense_index(corpus, model):
    doc_ids = list(corpus.keys())
    texts = [corpus[did]["text"] for did in doc_ids]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return doc_ids, embeddings


def retrieve_dense(query, model, doc_ids, embeddings, k=20):
    q_emb = model.encode([query], convert_to_numpy=True)[0]
    q_emb = q_emb / np.linalg.norm(q_emb)
    scores = np.dot(embeddings, q_emb)
    # 如果分数相等，按 doc_id 升序排序
    top_k_idx = sorted(range(len(scores)), key=lambda i: (-scores[i], int(doc_ids[i])))[:k]
    return [{"doc_id": doc_ids[idx], "score": float(scores[idx])} for idx in top_k_idx]


# ---------------- RRF 融合 ----------------
def rrf_fusion(dense_res, bm25_res, c=60, top=20):
    scores = {}
    # Dense
    for rank, item in enumerate(dense_res, start=1):
        did = item["doc_id"]
        scores[did] = scores.get(did, 0.0) + 1.0 / (c + rank)
    # BM25
    for rank, item in enumerate(bm25_res, start=1):
        did = item["doc_id"]
        scores[did] = scores.get(did, 0.0) + 1.0 / (c + rank)

    # 排序，分数相同按 doc_id 升序
    sorted_docs = sorted(scores.keys(), key=lambda d: (-scores[d], int(d)))[:top]
    return [{"doc_id": d, "score": scores[d]} for d in sorted_docs]


# ---------------- 指标计算 ----------------
def evaluate_retrieval(claim, retrieved, k):
    if claim_label(claim) == "NOINFO": return None
    gold_docs = set(str(k) for k in claim["evidence"].keys())
    retrieved_docs = [str(d["doc_id"]) for d in retrieved[:k]]

    hits = [1 if d in gold_docs else 0 for d in retrieved_docs]
    hit_at_k = 1 if sum(hits) > 0 else 0
    recall_at_k = sum(hits) / len(gold_docs) if gold_docs else 0
    rr_at_k = 0.0
    for i, d in enumerate(retrieved_docs):
        if d in gold_docs:
            rr_at_k = 1.0 / (i + 1)
            break
    return hit_at_k, recall_at_k, rr_at_k


if __name__ == "__main__":
    print("Loading data...")
    corpus, claims = load_data()

    # 划分 Q+ (有标准证据的断言)
    dev_q_plus = [cid for cid, c in claims.items() if claim_label(c) in ("SUPPORT", "CONTRADICT")]

    print("Loading Dense Model...")
    dense_model = SentenceTransformer(MODEL_NAME)
    dense_ids, dense_emb = build_dense_index(corpus, dense_model)

    print("Building BM25 Index...")
    bm25_retriever, bm25_ids, tokenizer = build_bm25(corpus)

    print("Loading Cross-Encoder...")
    ce_model = CrossEncoder(CE_MODEL_NAME)

    # 存储结果
    metrics = {
        "Dense": {3: [], 20: []},
        "BM25": {3: [], 20: []},
        "RRF": {3: [], 20: []},
        "RRF+CE": {3: []}
    }

    print("\nEvaluating Retrieval (This might take a few minutes due to Cross-Encoder)...")
    for cid in tqdm(dev_q_plus):
        claim_text = claims[cid]["claim"]

        # 1. Dense
        d_res = retrieve_dense(claim_text, dense_model, dense_ids, dense_emb, k=20)

        # 2. BM25
        q_tokens = tokenizer(claim_text)
        # 【已修复】：传入嵌套列表 [q_tokens] 以符合 bm25s 的批次要求
        bm25_idx, bm25_scores = bm25_retriever.retrieve([q_tokens], k=20)
        b_res = []
        if len(bm25_idx) > 0 and len(bm25_idx[0]) > 0:
            for idx, score in zip(bm25_idx[0], bm25_scores[0]):
                if score > 0:
                    b_res.append({"doc_id": bm25_ids[idx], "score": float(score)})

        # 3. RRF
        rrf_res = rrf_fusion(d_res, b_res, c=60, top=20)

        # 4. RRF + Cross-Encoder
        if len(rrf_res) > 0:
            # 为 CE 准备输入 (claim, doc_text)
            ce_inputs = [(claim_text, corpus[d["doc_id"]]["text"]) for d in rrf_res]
            ce_scores = ce_model.predict(ce_inputs)
            # 将 CE 分数附加上去，重新排序
            for i, d in enumerate(rrf_res):
                d["ce_score"] = float(ce_scores[i])
            ce_res = sorted(rrf_res, key=lambda x: (-x["ce_score"], int(x["doc_id"])))
        else:
            ce_res = []

        # 计算指标
        for name, res in [("Dense", d_res), ("BM25", b_res), ("RRF", rrf_res), ("RRF+CE", ce_res)]:
            for k in metrics[name].keys():
                val = evaluate_retrieval(claims[cid], res, k)
                if val: metrics[name][k].append(val)

    # 打印结果
    print("\n=== Retrieval Metrics on Dev (Q+) ===")
    print(f"{'Method':<10} | {'Hit@3':<8} | {'Recall@3':<8} | {'MRR@3':<8} | {'Recall@20':<8}")
    print("-" * 60)
    for method in ["Dense", "BM25", "RRF", "RRF+CE"]:
        k3_res = metrics[method][3]
        if len(k3_res) == 0: continue
        hit3 = np.mean([r[0] for r in k3_res])
        rec3 = np.mean([r[1] for r in k3_res])
        mrr3 = np.mean([r[2] for r in k3_res])

        rec20 = 0.0
        if 20 in metrics[method] and len(metrics[method][20]) > 0:
            rec20 = np.mean([r[1] for r in metrics[method][20]])

        rec20_str = f"{rec20:.3f}" if rec20 > 0 else "-"
        print(f"{method:<10} | {hit3:.3f}    | {rec3:.3f}     | {mrr3:.3f}    | {rec20_str}")