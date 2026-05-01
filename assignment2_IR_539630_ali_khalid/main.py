import numpy as np
import sys
sys.path.insert(0, '/home/ali/Documents')

from rankers import get_docs_for_query, rank_bm25, rank_tfidf, rank_lm_pagerank
from evaluation import evaluate

def get_query_ids(filepath):
    qids = set()
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) > 1:
                qids.add(parts[1].split(':')[1])
    return list(qids)

print("Loading query IDs from test set...")
query_ids = get_query_ids('/home/ali/Documents/MQ2007/Fold1/test.txt')
print(f"Found {len(query_ids)} queries\n")

formulas = {
    'BM25':          rank_bm25,
    'TF-IDF':        rank_tfidf,
    'LM + PageRank': rank_lm_pagerank
}

for name, ranker in formulas.items():
    all_metrics = []
    print(f"Running {name}...")

    for qid in query_ids:
        docs = get_docs_for_query(qid)
        if not docs:
            continue
        ranked = ranker(docs)
        metrics = evaluate(ranked, k=10)
        all_metrics.append(metrics)

    print(f"\n========== {name} ==========")
    print(f"Precision@10 : {np.mean([m['Precision@10'] for m in all_metrics]):.4f}")
    print(f"Recall@10    : {np.mean([m['Recall@10']    for m in all_metrics]):.4f}")
    print(f"nDCG@10      : {np.mean([m['nDCG@10']      for m in all_metrics]):.4f}")
    print(f"MRR          : {np.mean([m['MRR']          for m in all_metrics]):.4f}")
    print(f"MAP          : {np.mean([m['AP']            for m in all_metrics]):.4f}")
    print()
