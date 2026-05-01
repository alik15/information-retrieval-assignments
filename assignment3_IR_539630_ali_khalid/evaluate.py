"""
evaluate.py  —  Evaluation metrics, results table, and plots

Metrics computed via pytrec_eval:
  MAP, nDCG, nDCG@5, nDCG@10, P@5, P@10, P@20
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pytrec_eval


METRICS = {'map', 'ndcg', 'ndcg_cut_5', 'ndcg_cut_10', 'P_5', 'P_10', 'P_20'}

METRIC_LABELS = {
    'map':          'MAP',
    'ndcg':         'nDCG',
    'ndcg_cut_5':   'nDCG@5',
    'ndcg_cut_10':  'nDCG@10',
    'P_5':          'P@5',
    'P_10':         'P@10',
    'P_20':         'P@20',
}


def evaluate(run, qrels):
    """Return per-query metric dict via pytrec_eval."""
    filtered = {qid: docs for qid, docs in run.items() if qid in qrels}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, METRICS)
    return evaluator.evaluate(filtered)


def mean_metrics(results):
    """Average per-query results across all queries."""
    if not results:
        return {}
    metrics = list(next(iter(results.values())).keys())
    return {m: np.mean([r[m] for r in results.values() if m in r]) for m in metrics}


def results_table(runs, qrels):
    """
    Build a comparison DataFrame.

    Args:
        runs  : dict  model_name -> run_dict
        qrels : dict  qid -> {docid: label}

    Returns:
        pd.DataFrame  rows=models, cols=metrics
    """
    rows = []
    for name, run in runs.items():
        agg = mean_metrics(evaluate(run, qrels))
        rows.append({
            'Model':    name,
            'MAP':      agg.get('map',          0.0),
            'nDCG':     agg.get('ndcg',         0.0),
            'nDCG@5':   agg.get('ndcg_cut_5',   0.0),
            'nDCG@10':  agg.get('ndcg_cut_10',  0.0),
            'P@5':      agg.get('P_5',           0.0),
            'P@10':     agg.get('P_10',          0.0),
            'P@20':     agg.get('P_20',          0.0),
        })
    return pd.DataFrame(rows).set_index('Model')


def print_table(df):
    print("\n" + "=" * 70)
    print("  RESULTS — MQ2007")
    print("=" * 70)
    print(df.round(4).to_string())
    print("=" * 70 + "\n")


def precision_at_k(run, qrels, k):
    """Mean Precision@k across queries."""
    ps = []
    for qid, docs in run.items():
        if qid not in qrels:
            continue
        top_k = sorted(docs.items(), key=lambda x: x[1], reverse=True)[:k]
        rel   = sum(1 for d, _ in top_k if qrels[qid].get(d, 0) > 0)
        ps.append(rel / k)
    return np.mean(ps) if ps else 0.0


# ── Plots ─────────────────────────────────────────────────────────────────

COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']


def plot_bar(df, path='results_comparison.png'):
    cols = [c for c in ['MAP', 'nDCG@10', 'P@5', 'P@10'] if c in df.columns]
    x     = np.arange(len(cols))
    width = 0.8 / len(df)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (model, row) in enumerate(df.iterrows()):
        ax.bar(x + i * width, [row[c] for c in cols], width,
               label=model, color=COLORS[i % len(COLORS)], alpha=0.85)

    ax.set_xticks(x + width * (len(df) - 1) / 2)
    ax.set_xticklabels(cols, fontsize=11)
    ax.set_ylabel('Score')
    ax.set_title('Retrieval Model Comparison — MQ2007', fontsize=13)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.set_ylim(0, min(1.0, df[cols].max().max() * 1.3))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_precision_curve(runs, qrels, ks=(1, 5, 10, 15, 20),
                          path='precision_at_k.png'):
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, run) in enumerate(runs.items()):
        vals = [precision_at_k(run, qrels, k) for k in ks]
        ax.plot(ks, vals, marker='o', label=name,
                color=COLORS[i % len(COLORS)], linewidth=2)

    ax.set_xlabel('k')
    ax.set_ylabel('Precision@k')
    ax.set_title('Precision@k — MQ2007', fontsize=13)
    ax.legend()
    ax.grid(linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
