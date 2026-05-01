import numpy as np

def evaluate(ranked_docs, k=10):
    total_relevant = sum(1 for d in ranked_docs if int(d.get('relevance', 0) or 0) > 0)
    top_k = ranked_docs[:k]

    # Precision@k
    relevant_in_k = sum(1 for d in top_k if int(d.get('relevance', 0) or 0) > 0)
    precision = relevant_in_k / k if k > 0 else 0

    # Recall@k
    recall = relevant_in_k / total_relevant if total_relevant > 0 else 0

    # nDCG@k
    dcg = sum(
        (2 ** int(d.get('relevance', 0) or 0) - 1) / np.log2(i + 2)
        for i, d in enumerate(top_k)
    )
    ideal = sorted(ranked_docs, key=lambda x: int(x.get('relevance', 0) or 0), reverse=True)
    idcg = sum(
        (2 ** int(d.get('relevance', 0) or 0) - 1) / np.log2(i + 2)
        for i, d in enumerate(ideal[:k])
    )
    ndcg = dcg / idcg if idcg > 0 else 0

    # MRR
    mrr = 0
    for i, d in enumerate(ranked_docs):
        if int(d.get('relevance', 0) or 0) > 0:
            mrr = 1 / (i + 1)
            break

    # Average Precision
    hits, ap = 0, 0
    for i, d in enumerate(ranked_docs):
        if int(d.get('relevance', 0) or 0) > 0:
            hits += 1
            ap += hits / (i + 1)
    avg_precision = ap / total_relevant if total_relevant > 0 else 0

    return {
        'Precision@10': round(precision, 4),
        'Recall@10':    round(recall, 4),
        'nDCG@10':      round(ndcg, 4),
        'MRR':          round(mrr, 4),
        'AP':           round(avg_precision, 4)
    }
