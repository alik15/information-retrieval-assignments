import pysolr

solr = pysolr.Solr('http://localhost:8983/solr/letor_core', always_commit=True, timeout=30)

def parse_and_index(filepath):
    docs = []
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            parts = line.split('#')
            main = parts[0].strip().split()

            relevance = int(main[0])
            qid = main[1].split(':')[1]

            features = {}
            for token in main[2:]:
                if ':' in token:
                    fid, fval = token.split(':')
                    features[f'f{fid}'] = float(fval)

            doc = {
                'id': f'{qid}_{i}',
                'query_id': qid,
                'relevance': relevance,
                **features
            }
            docs.append(doc)

            if len(docs) >= 500:
                solr.add(docs)
                print(f"Indexed {i+1} documents...")
                docs = []

    if docs:
        solr.add(docs)

    print("Indexing complete!")

parse_and_index('/home/ali/Documents/MQ2007/Fold1/train.txt')
