import os
import sys
import urllib3
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from elasticsearch import Elasticsearch

try:
    from src.utility_functions import preprocess, doc_text
except ModuleNotFoundError:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.utility_functions import preprocess, doc_text

try:
    from gowpy.feature_extraction.gow import TwidfVectorizer
    GOWPY_AVAILABLE = True
except Exception:
    GOWPY_AVAILABLE = False


class GowModel:
    name = "Graph of Words (TW-IDF)"

    def __init__(self, docs, window_size=4):
        self.doc_ids = [d["doc_id"] for d in docs]
        doc_texts = [" ".join(preprocess(doc_text(d))) for d in docs]
        self.vectorizer = None
        self.matrix = None
        if GOWPY_AVAILABLE:
            try:
                self.vectorizer = TwidfVectorizer(directed=False, window_size=window_size)  # TW-IDF του gowpy
                self.matrix = self.vectorizer.fit_transform(doc_texts)  # διανύσματα όλων των κειμένων
                print("GoW: χρησιμοποιείται η βιβλιοθήκη gowpy.")
            except Exception as e:
                print("GoW: σφάλμα κατά την αρχικοποίηση του gowpy:", e)
                self.vectorizer = None
        else:
            print("GoW: δεν είναι διαθέσιμη η βιβλιοθήκη gowpy.")

    def search(self, query, k=100):  # επιστροφή των k καλύτερων κειμένων
        if self.vectorizer is None or self.matrix is None:
            print("GoW: η αναζήτηση δεν μπορεί να εκτελεστεί γιατί δεν είναι διαθέσιμο το gowpy.")
            return []
        q_text = " ".join(preprocess(query))
        q_vec = self.vectorizer.transform([q_text])  # διάνυσμα ερωτήματος
        sims = cosine_similarity(q_vec, self.matrix)[0]  # χρήση ομοιότητας συνημιτόνου για όλα τα κείμενα
        order = np.argsort(-sims)[:k]  # τα k καλύτερα
        return [(self.doc_ids[i], float(sims[i])) for i in order if sims[i] > 0]  # επιστρέφει μόνο όσα έχουν θετική ομοιότητα συνημιτόνου


EMBEDDING_MODEL = "sentence-transformers/msmarco-MiniLM-L6-v3"


class EmbeddingModel:
    name = "Embeddings (MiniLM-L6)"

    def __init__(self, docs, model_name=EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer
        self.doc_ids = [d["doc_id"] for d in docs]
        self.model = SentenceTransformer(model_name)
        cache = os.path.join("embeddings_" + model_name.split("/")[-1] + ".npz")
        if os.path.exists(cache):
            data = np.load(cache)
            if list(data["ids"]) == self.doc_ids:
                self.doc_emb = data["emb"]
                return
        texts = [doc_text(d) for d in docs]
        self.doc_emb = self.model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)  # μετατροπή όλων των εγγράφων σε κανονικοποιημένα διανύσματα
        np.savez(cache, ids=np.array(self.doc_ids), emb=self.doc_emb)  # αποθήκευση στη cache

    def encode_query(self, query):  # μετατροπή ερωτήματος σε διάνυσμα
        return self.model.encode([query], normalize_embeddings=True)[0]

    def search(self, query, k=100):  # επιστροφή των k καλύτερων κειμένων
        q_vec = self.encode_query(query)  # διάνυσμα ερωτήματος
        sims = self.doc_emb @ q_vec  # εσωτερικό γινόμενο κανονικοποιημένων διανυσμάτων, δηλαδή ομοιότητα συνημιτόνου
        order = np.argsort(-sims)[:k]  # δείκτες των k εγγράφων με τη μεγαλύτερη ομοιότητα
        return [(self.doc_ids[i], float(sims[i])) for i in order]  # επιστροφή (doc_id, ομοιότητα)


def _get_es_client():  
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    return Elasticsearch(
        "https://localhost:9200",
        basic_auth=("markos", "123456"),  
        verify_certs=False,
    )


def load_docs(index_name="cf_documents", batch_size=500):  # φόρτωση όλων των εγγράφων από την Elasticsearch
    es = _get_es_client()
    if not es.ping():
        raise ConnectionError("Αποτυχία σύνδεσης στην Elasticsearch. Βεβαιωθείτε ότι ο διακομιστής είναι ενεργός.")

    if not es.indices.exists(index=index_name):
        raise ValueError(f"Το ευρετήριο '{index_name}' δεν βρέθηκε στην Elasticsearch. Τρέξτε πρώτα το indexing.py.")

    documents = []
    resp = es.search(
        index=index_name,
        query={"match_all": {}},
        size=batch_size,
        scroll="2m",
    )
    scroll_id = resp.get("_scroll_id")
    hits = resp.get("hits", {}).get("hits", [])

    try:
        while hits:
            for hit in hits:
                src = hit.get("_source", {})
                doc_id = str(src.get("doc_id") or hit.get("_id"))
                title = src.get("title", "") or ""
                full_text = src.get("text", "") or ""

                if title and full_text.startswith(title):
                    abstract = full_text[len(title):].strip()
                else:
                    abstract = full_text.strip()

                documents.append({
                    "doc_id": doc_id,
                    "title": title,
                    "abstract": abstract,
                    "mesh": src.get("mesh", "") or "",
                })

            resp = es.scroll(scroll_id=scroll_id, scroll="2m")
            scroll_id = resp.get("_scroll_id")
            hits = resp.get("hits", {}).get("hits", [])
    finally:
        if scroll_id:
            try:
                es.clear_scroll(scroll_id=scroll_id)
            except Exception:
                pass

    return documents


if __name__ == "__main__":  
    docs = load_docs()
    print(f"Φορτώθηκαν {len(docs)} έγγραφα από την Elasticsearch.")
    sample_query = "pain and tooth"

    gow = GowModel(docs)
    print("Αποτελέσματα GoW για το παράδειγμα:", gow.search(sample_query, k=5))

    emb = EmbeddingModel(docs)
    print("Αποτελέσματα Embeddings για το παράδειγμα:", emb.search(sample_query, k=5))