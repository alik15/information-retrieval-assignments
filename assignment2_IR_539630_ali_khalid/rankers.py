import pysolr

solr = pysolr.Solr('http://localhost:8983/solr/letor_core', timeout=30)

def get_docs_for_query(qid):
    results = solr.search(
        f'query_id:{qid}',
        rows=1000,
        fl='id,query_id,relevance,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,'
           'f11,f12,f13,f14,f15,f16,f17,f18,f19,f20,f21,f22,f23,'
           'f24,f25,f26,f27,f28,f29,f30,f31,f32,f33,f34,f35,f36,'
           'f37,f38,f39,f40,f41,f42,f43,f44,f45,f46'
    )
    return list(results)

# FORMULA 1: BM25
# f1=BM25 body, f2=BM25 title, f3=BM25 anchor
def rank_bm25(docs):
    def score(doc):
        f1 = float(doc.get('f1', 0) or 0)
        f2 = float(doc.get('f2', 0) or 0)
        f3 = float(doc.get('f3', 0) or 0)
        return 0.5 * f1 + 0.3 * f2 + 0.2 * f3
    return sorted(docs, key=score, reverse=True)

# FORMULA 2: TF-IDF
# f16=TF-IDF body, f17=TF-IDF title, f18=TF-IDF anchor
def rank_tfidf(docs):
    def score(doc):
        f16 = float(doc.get('f16', 0) or 0)
        f17 = float(doc.get('f17', 0) or 0)
        f18 = float(doc.get('f18', 0) or 0)
        return 0.5 * f16 + 0.3 * f17 + 0.2 * f18
    return sorted(docs, key=score, reverse=True)

# FORMULA 3: Language Model + PageRank
# f31=LM body, f32=LM title, f33=LM anchor, f46=PageRank
def rank_lm_pagerank(docs):
    def score(doc):
        f31 = float(doc.get('f31', 0) or 0)
        f32 = float(doc.get('f32', 0) or 0)
        f33 = float(doc.get('f33', 0) or 0)
        f46 = float(doc.get('f46', 0) or 0)
        lm = 0.5 * f31 + 0.3 * f32 + 0.2 * f33
        return 0.85 * lm + 0.15 * f46
    return sorted(docs, key=score, reverse=True)
