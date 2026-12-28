#Εδώ θα υλοποιηθεί το custom Okapi BM25 και το VSM
from indexing import es
from utility_functions import preprocess
from utility_functions import count_terms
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

def VSM(Q):
    #κανονικοποιώ το ερώτημα
    Q = preprocess(Q)


    stats = es.get(index="custom_inverted_index", id="__collection_stats__")["_source"]
    N = stats["total_docs"]

    scores = {}
    doc_norms_sq = {}
    query_norm_sq = 0.0
    term_count = count_terms(Q) 
        
    #Για κάθε όρο της ερώτησης... (Kάθε όρος θα είναι μία διάσταση του διανύσματος)
    for term, q_tf in term_count.items():
        try:
            inverted = es.get(index="custom_inverted_index", id=term)
        except NotFoundError:
            continue

        data = inverted["_source"]
        df = data["df"]

        idf = math.log(N / df)
        term_weight_query = q_tf * idf
        query_norm_sq += term_weight_query ** 2

        #Για κάθε έγγραφο της απάντησης
        for doc in data["postings"]:
            doc_id = doc["doc_id"]

            d_tf = doc["tf"]
            weight_d = d_tf * idf

            score = term_weight_query * weight_d

            #αθροίζει το σκορ με τους άλλους όρους
            scores[doc_id] = scores.get(doc_id, 0.0) + score
            doc_norms_sq[doc_id] = doc_norms_sq.get(doc_id, 0.0) + weight_d ** 2

    query_norm = math.sqrt(query_norm_sq)
    for doc_id in scores:
        doc_norm = math.sqrt(doc_norms_sq[doc_id])
        if doc_norm > 0 and query_norm > 0:
            scores[doc_id] /= (doc_norm * query_norm)

    #επιστρέφει λίστα ταξινομημένη
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)

if __name__ == "__main__":
    print(VSM("Pain and tooth")[:10])
