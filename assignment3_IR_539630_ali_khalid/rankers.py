"""
rankers.py  —  BM25, Language Model, and Fusion

MQ2007 already provides precomputed BM25 and LM scores as features.
We extract and combine field variants with fixed weights.

  BM25 features (0-indexed): 0,1,2,3,4  → body,anchor,title,url,whole
  LM   features (0-indexed): 5,6,7,8,9  → body,anchor,title,url,whole
"""

import numpy as np


FIELD_WEIGHTS = [0.4, 0.1, 0.3, 0.1, 0.1]   # body, anchor, title, url, whole


def _weighted(features, indices):
    return float(sum(w * features[i] for i, w in zip(indices, FIELD_WEIGHTS)))


# ── BM25 ──────────────────────────────────────────────────────────────────

def bm25_run(queries):
    """Return {qid: {docid: score}}"""
    run = {}
    for qid, docs in queries.items():
        run[qid] = {docid: _weighted(f, [0,1,2,3,4]) for docid, _, f in docs}
    return run


# ── Language Model (Query Likelihood) ─────────────────────────────────────

def lm_run(queries):
    """Return {qid: {docid: score}}"""
    run = {}
    for qid, docs in queries.items():
        run[qid] = {docid: _weighted(f, [5,6,7,8,9]) for docid, _, f in docs}
    return run


# ── Normalize scores to [0,1] per query ───────────────────────────────────

def normalize(run):
    normed = {}
    for qid, docs in run.items():
        scores = list(docs.values())
        mn, mx = min(scores), max(scores)
        denom  = mx - mn if mx != mn else 1.0
        normed[qid] = {d: (s - mn) / denom for d, s in docs.items()}
    return normed


# ── Weighted Fusion ────────────────────────────────────────────────────────

def fusion_run(bm25, lm, pr, alpha=0.4, beta=0.4, gamma=0.2):
    """
    Weighted linear fusion of three normalized runs.
    score = alpha*BM25 + beta*LM + gamma*PageRank
    """
    run = {}
    for qid in set(bm25) | set(lm) | set(pr):
        docs = set(bm25.get(qid, {})) | set(lm.get(qid, {})) | set(pr.get(qid, {}))
        run[qid] = {
            docid: (alpha * bm25.get(qid, {}).get(docid, 0.0)
                  + beta  * lm.get(qid,   {}).get(docid, 0.0)
                  + gamma * pr.get(qid,   {}).get(docid, 0.0))
            for docid in docs
        }
    return run
