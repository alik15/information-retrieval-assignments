"""
main.py  —  Assignment 3: Ranking Model Comparison on MQ2007
CS-825 Information Retrieval

Models: BM25 | Language Model | PageRank | Fusion

Usage:
  python main.py                        # defaults: fold=1, threshold=0.85
  python main.py --fold 2 --threshold 0.80
  python main.py --alpha 0.4 --beta 0.4 --gamma 0.2
"""

import argparse
import time

from data_loader import load_fold, get_qrels
from rankers     import bm25_run, lm_run, fusion_run, normalize
from pagerank    import compute_pagerank, graph_stats
from evaluate    import results_table, print_table, plot_bar, plot_precision_curve


def main(args):
    print("\n" + "=" * 60)
    print("  Assignment 3 — Ranking Model Comparison")
    print(f"  Fold={args.fold}  PR-threshold={args.threshold}")
    print("=" * 60)

    # 1. Load data
    print("\n[1] Loading data ...")
    queries = load_fold('MQ2007', fold=args.fold, split='test')
    qrels   = get_qrels(queries)

    # 2. BM25
    print("\n[2] BM25 ...")
    t0  = time.time()
    bm  = normalize(bm25_run(queries))
    print(f"    Done ({time.time()-t0:.2f}s)")

    # 3. Language Model
    print("\n[3] Language Model ...")
    t0  = time.time()
    lm  = normalize(lm_run(queries))
    print(f"    Done ({time.time()-t0:.2f}s)")

    # 4. PageRank
    print(f"\n[4] PageRank (threshold={args.threshold}) ...")
    graph_stats(queries, threshold=args.threshold)
    t0  = time.time()
    pr  = normalize(compute_pagerank(queries,
                                     threshold=args.threshold,
                                     damping=0.85))
    print(f"    Done ({time.time()-t0:.2f}s)")

    # 5. Fusion
    print(f"\n[5] Fusion (α={args.alpha} β={args.beta} γ={args.gamma}) ...")
    fu  = fusion_run(bm, lm, pr,
                     alpha=args.alpha, beta=args.beta, gamma=args.gamma)

    # 6. Evaluate
    print("\n[6] Evaluating ...")
    runs = {
        'BM25'    : bm,
        'LM'      : lm,
        'PageRank': pr,
        'Fusion'  : fu,
    }
    df = results_table(runs, qrels)
    print_table(df)

    # 7. Plots
    print("[7] Saving plots ...")
    plot_bar(df)
    plot_precision_curve(runs, qrels, ks=(5, 10, 15, 20))

    print("\nDone.")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fold',      type=int,   default=1)
    p.add_argument('--threshold', type=float, default=0.85)
    p.add_argument('--alpha',     type=float, default=0.4,
                   help='BM25 fusion weight')
    p.add_argument('--beta',      type=float, default=0.4,
                   help='LM fusion weight')
    p.add_argument('--gamma',     type=float, default=0.2,
                   help='PageRank fusion weight')
    main(p.parse_args())
