#Εδώ θα υλοποιηθεί το custom Okapi BM25 και το VSM
from indexing import es
import math

def scoreBM25(tf, N, n, len, avgdl, b, k1):
    #Συχνότητα όρου, συνολικά κείμενα, κείμενα με τον όρο, μήκος κειμένου, μέσο μήκος όλων των κειμένων, σταθερεές
    idf = math.log((N - n + 0.5)/ (n + 0.5) + 1)
    score = idf * tf*(k1+1) / (tf+k1 * (1-b + b* len / avgdl))
    return(score)

def bm25(Q):
    #ζητάω απο την elastic να μου δώσει όλα τα αρχεία που περιέχουν το Q
    inverted = es.get(
    index="custom_inverted_index",
    id=Q)

    data = inverted["_source"]
    for doc in data["postings"]:
        print(doc["tf"])
    df = data["df"]




if __name__ == "__main__":
    bm25("lung")
