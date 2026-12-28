import os
import sys
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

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
        token_lists = [preprocess(doc_text(d)) for d in docs]
        self.vectorizer = None
        self.matrix = None
        if GOWPY_AVAILABLE:
            try:
                self.vectorizer = TwidfVectorizer(directed=False, window_size=window_size)  # TW-IDF του gowpy
                self.matrix = self.vectorizer.fit_transform(token_lists)  # διανύσματα όλων των κειμένων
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
        q_vec = self.vectorizer.transform([preprocess(query)])  # διάνυσμα ερωτήματος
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