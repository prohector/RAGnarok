# Υλοποίηση BM25 και VSM με τις βιβλιοθήκες rank_bm25 και scikit-learn
import os
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from indexing import parse_cf_documents
from utility_functions import preprocess

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cfc")


class BM25Lib:
    def __init__(self, docs, b=0.75, k1=1.2):
        self.doc_ids = [str(int(doc["doc_id"])) for doc in docs]
        tokenized_corpus = [preprocess(doc["text"]) for doc in docs]
        self.model = BM25Okapi(tokenized_corpus, k1=k1, b=b)

    def search(self, Q):
        query_tokens = preprocess(Q)
        if not query_tokens:
            return []
        scores = self.model.get_scores(query_tokens)
        results = [(doc_id, float(score)) for doc_id, score in zip(self.doc_ids, scores) if score > 0]
        return sorted(results, key=lambda item: item[1], reverse=True)


class VSMLib:
    def __init__(self, docs):
        self.doc_ids = [str(int(doc["doc_id"])) for doc in docs]
        corpus = [" ".join(preprocess(doc["text"])) for doc in docs]
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def search(self, Q):
        query_text = " ".join(preprocess(Q))
        if not query_text:
            return []
        query_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        results = [(doc_id, float(score)) for doc_id, score in zip(self.doc_ids, sims) if score > 0]
        return sorted(results, key=lambda item: item[1], reverse=True)


_docs_cache = None
_bm25_instance = None
_vsm_instance = None


def _get_docs(data_dir=DEFAULT_DATA_DIR):
    global _docs_cache
    if _docs_cache is None:
        _docs_cache = parse_cf_documents(data_dir)
    return _docs_cache


def bm25_lib(Q, b=0.75, k1=1.2, data_dir=DEFAULT_DATA_DIR):
    global _bm25_instance
    if _bm25_instance is None:
        _bm25_instance = BM25Lib(_get_docs(data_dir), b=b, k1=k1)
    return _bm25_instance.search(Q)


def vsm_lib(Q, data_dir=DEFAULT_DATA_DIR):
    global _vsm_instance
    if _vsm_instance is None:
        _vsm_instance = VSMLib(_get_docs(data_dir))
    return _vsm_instance.search(Q)


if __name__ == "__main__":
    print("BM25 (rank_bm25):", bm25_lib("Pain and tooth")[:10])
    print("VSM (scikit-learn):", vsm_lib("Pain and tooth")[:10])
