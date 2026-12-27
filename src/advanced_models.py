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