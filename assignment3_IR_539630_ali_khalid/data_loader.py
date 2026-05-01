"""
data_loader.py  —  Parse MQ2007 LETOR format

Line format:
  <label> qid:<id> 1:<f1> 2:<f2> ... 46:<f46> #docid = <docid> ...

Feature groups (query-level normalized):
  0-4   : BM25 variants       (body, anchor, title, url, whole-doc)
  5-9   : Language Model / QL (body, anchor, title, url, whole-doc)
  10-14 : TF variants
  15-19 : IDF variants
  20-24 : TF-IDF variants
  25-29 : BM25 second set
  30-34 : LM second set
  40-45 : PageRank, inlink, outlink, etc.
"""

import os
import numpy as np
from collections import defaultdict


def parse_letor_file(filepath):
    queries = defaultdict(list)
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            main, _, comment = line.partition('#')
            parts  = main.strip().split()
            label  = int(parts[0])
            qid    = parts[1].split(':')[1]

            features = np.zeros(46, dtype=np.float32)
            for part in parts[2:]:
                if ':' in part:
                    idx, val = part.split(':')
                    features[int(idx) - 1] = float(val)

            # extract docid from comment
            docid = 'unknown'
            tokens = comment.strip().split()
            for i, t in enumerate(tokens):
                if t == '=' and i + 1 < len(tokens):
                    docid = tokens[i + 1]
                    break

            queries[qid].append((docid, label, features))

    return dict(queries)


def load_fold(data_dir, fold=1, split='test'):
    """Load a specific fold/split from MQ2007."""
    path = os.path.join(data_dir, f'Fold{fold}', f'{split}.txt')
    print(f"Loading: {path}")
    queries = parse_letor_file(path)
    total_docs = sum(len(v) for v in queries.values())
    print(f"  {len(queries)} queries, {total_docs} query-doc pairs")
    return queries


def get_qrels(queries):
    """Build pytrec_eval qrels: {qid: {docid: label}}"""
    return {qid: {docid: label for docid, label, _ in docs}
            for qid, docs in queries.items()}
