"""
pagerank.py  —  PageRank via cosine similarity graph

MQ2007 has no hyperlink structure, so we construct a proxy graph:
  - Nodes  : documents for a given query
  - Edges  : edge (i→j) if cosine_similarity(i,j) >= threshold
  - Weight : similarity score

This is computed per-query so PageRank scores are comparable to
BM25/LM scores at query time.
"""

import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize as sk_normalize


def compute_pagerank(queries, threshold=0.85, damping=0.85, max_iter=100):
    """
    Compute per-query PageRank scores.

    Args:
        queries   : dict  qid -> [(docid, label, features), ...]
        threshold : float cosine similarity cutoff for adding an edge
        damping   : float PageRank damping factor
        max_iter  : int   maximum power-iteration steps

    Returns:
        run : dict  qid -> {docid: pagerank_score}
    """
    run = {}
    no_edge_count = 0

    for qid, docs in queries.items():
        docids   = [d[0] for d in docs]
        features = np.array([d[2] for d in docs], dtype=np.float32)

        if len(docids) == 1:
            run[qid] = {docids[0]: 1.0}
            continue

        # build graph
        normed = sk_normalize(features, norm='l2')
        sim    = cosine_similarity(normed)

        G = nx.DiGraph()
        G.add_nodes_from(docids)
        n = len(docids)
        for i in range(n):
            for j in range(n):
                if i != j and sim[i][j] >= threshold:
                    G.add_edge(docids[i], docids[j], weight=float(sim[i][j]))

        if G.number_of_edges() == 0:
            no_edge_count += 1
            uniform = 1.0 / n
            run[qid] = {d: uniform for d in docids}
            continue

        try:
            scores = nx.pagerank(G, alpha=damping, max_iter=max_iter, weight='weight')
        except nx.PowerIterationFailedConvergence:
            uniform = 1.0 / n
            scores  = {d: uniform for d in docids}

        run[qid] = scores

    if no_edge_count:
        print(f"  [PageRank] {no_edge_count} queries had no edges — used uniform scores")

    return run


def graph_stats(queries, threshold=0.85, sample=10):
    """Print basic graph statistics on a sample of queries."""
    sample_qids = list(queries.keys())[:sample]
    node_counts, edge_counts, densities = [], [], []

    for qid in sample_qids:
        docs     = queries[qid]
        docids   = [d[0] for d in docs]
        features = np.array([d[2] for d in docs], dtype=np.float32)
        if len(docids) < 2:
            continue

        normed = sk_normalize(features, norm='l2')
        sim    = cosine_similarity(normed)
        n      = len(docids)

        G = nx.DiGraph()
        G.add_nodes_from(docids)
        for i in range(n):
            for j in range(n):
                if i != j and sim[i][j] >= threshold:
                    G.add_edge(docids[i], docids[j])

        node_counts.append(n)
        edge_counts.append(G.number_of_edges())
        densities.append(nx.density(G))

    print(f"  Graph stats (sample={len(node_counts)} queries):")
    print(f"    Avg nodes   : {np.mean(node_counts):.1f}")
    print(f"    Avg edges   : {np.mean(edge_counts):.1f}")
    print(f"    Avg density : {np.mean(densities):.4f}")
