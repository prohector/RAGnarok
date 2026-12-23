#Εδώ θα υλοποιηθεί το custom Okapi BM25 και το VSM
from indexing import es
from utility_functions import preprocess
from elasticsearch import NotFoundError
import math

def scoreBM25(tf, N, n, len, avgdl, b, k1):
    #Συχνότητα όρου, συνολικά κείμενα, κείμενα με τον όρο, μήκος κειμένου, μέσο μήκος όλων των κειμένων, σταθερεές
    idf = math.log((N - n + 0.5)/ (n + 0.5) + 1)
    score = idf * tf*(k1+1) / (tf+k1 * (1-b + b* len / avgdl))
    return(score)

def bm25(Q, b=0.75, k1=1.2):
    #κανονικοποιώ το ερώτημα
    Q = preprocess(Q)

    #παίρνω τα στοιχεία για τον συνολικό αριθμό εγγράφων και μέσο μήκος κειμένων
    stats = es.get(index="custom_inverted_index", id="__collection_stats__")["_source"]
    N = stats["total_docs"]
    avgdl = stats["avgdl"]
    scores = {}

    #Για κάθε όρο της ερώτησης
    for term in Q:
        try:
            inverted = es.get(index="custom_inverted_index", id=term)
        except NotFoundError:
            continue

        data = inverted["_source"]
        df = data["df"]

        #Για κάθε έγγραφο της απάντησης
        for doc in data["postings"]:
            doc_id = doc["doc_id"]
            score = scoreBM25(doc["tf"], N, df, doc["doc_len"], avgdl, b, k1)
            #αθροίζει το σκορ με τους άλλους όρους
            scores[doc_id] = scores.get(doc_id, 0) + score

    #επιστρέφει λίστα ταξινομημένη
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)

if __name__ == "__main__":
    print(bm25("pain and tooth")[:10])
