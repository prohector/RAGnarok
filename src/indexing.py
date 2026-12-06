import os
import re
import urllib3
from collections import defaultdict, Counter
from elasticsearch import Elasticsearch, helpers
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Απενεργοποίηση προειδοποιήσεων SSL
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Κατέβασμα stopwords (τρέχει μία φορά)
nltk.download('stopwords', quiet=True)
STOP_WORDS = set(stopwords.words('english'))
STEMMER = PorterStemmer()

# 1. Σύνδεση στην τοπική Elasticsearch
es = Elasticsearch(
    "https://localhost:9200",
    basic_auth=("markos", "123456"),
    verify_certs=False
)

def preprocess_text(text):
    """Καθαρισμός κειμένου: πεζά, αφαίρεση σημείων στίξης, stopwords και stemming."""
    text = text.lower()
    tokens = re.findall(r'\b[a-z]+\b', text)
    cleaned_tokens = [
        STEMMER.stem(token) for token in tokens if token not in STOP_WORDS
    ]
    return cleaned_tokens

def parse_cf_documents(data_dir):
    """Διαβάζει τα αρχεία cf74-cf79 και εξάγει τα 1239 κείμενα."""
    documents = []
    doc_files = ['cf74', 'cf75', 'cf76', 'cf77', 'cf78', 'cf79']
    
    for filename in doc_files:
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"Προσοχή: Δεν βρέθηκε το αρχείο {filepath}")
            continue
            
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            
        # Κάθε εγγραφή ξεκινάει με το πεδίο PN (Paper Number)
        records = re.split(r'\n(?=PN\s+)', content.strip())
        for rec in records:
            if not rec.strip():
                continue
            
            pn_match = re.search(r'^PN\s+(\d+)', rec, re.MULTILINE)
            rn_match = re.search(r'^RN\s+(\d+)', rec, re.MULTILINE)
            ti_match = re.search(r'^TI\s+(.*?)(?=\n[A-Z]{2}\s|\Z)', rec, re.DOTALL | re.MULTILINE)
            ab_match = re.search(r'^AB\s+(.*?)(?=\n[A-Z]{2}\s|\Z)', rec, re.DOTALL | re.MULTILINE)
            ex_match = re.search(r'^EX\s+(.*?)(?=\n[A-Z]{2}\s|\Z)', rec, re.DOTALL | re.MULTILINE)
            
            doc_id = rn_match.group(1).strip() if rn_match else (pn_match.group(1).strip() if pn_match else None)
            title = " ".join(ti_match.group(1).split()) if ti_match else ""
            # Στη συλλογή CF το κείμενο βρίσκεται είτε στο AB (Abstract) είτε στο EX (Extract)
            body = " ".join(ab_match.group(1).split()) if ab_match else (" ".join(ex_match.group(1).split()) if ex_match else "")
            
            if doc_id:
                documents.append({
                    "doc_id": doc_id,
                    "title": title,
                    "text": f"{title} {body}".strip()
                })
                
    return documents

def build_and_store_indices():
    if not es.ping():
        print("Αποτυχία σύνδεσης στην Elasticsearch.")
        return

    print("1. Ανάγνωση εγγράφων από τον φάκελο data/cfc...")
    docs = parse_cf_documents("data/cfc")
    print(f"Βρέθηκαν {len(docs)} έγγραφα.")

    if len(docs) == 0:
        print("Δεν βρέθηκαν έγγραφα! Βεβαιωθείτε ότι τα αρχεία cf74-cf79 είναι μέσα στο data/cfc/")
        return

    # 2. Αποθήκευση αρχικών εγγράφων στην Elasticsearch
    print("2. Αποθήκευση εγγράφων στο index 'cf_documents'...")
    if es.indices.exists(index="cf_documents"):
        es.indices.delete(index="cf_documents")
        
    doc_actions = [
        {
            "_index": "cf_documents",
            "_id": doc["doc_id"],
            "_source": doc
        }
        for doc in docs
    ]
    helpers.bulk(es, doc_actions)
    print("Τα έγγραφα αποθηκεύτηκαν επιτυχώς!")

    # 3. Κατασκευή Custom Inverted Index στη μνήμη
    print("3. Κατασκευή Custom Inverted Index (για BM25 & VSM)...")
    inverted_index = defaultdict(list)
    doc_lengths = {}
    total_length = 0

    for doc in docs:
        doc_id = doc["doc_id"]
        tokens = preprocess_text(doc["text"])
        doc_len = len(tokens)
        doc_lengths[doc_id] = doc_len
        total_length += doc_len
        
        term_counts = Counter(tokens)
        for term, tf in term_counts.items():
            inverted_index[term].append({
                "doc_id": doc_id,
                "tf": tf,
                "doc_len": doc_len
            })

    avgdl = total_length / len(docs) if docs else 0

    # 4. Αποθήκευση Custom Inverted Index στην Elasticsearch
    print("4. Αποθήκευση ευρετηρίου στο index 'custom_inverted_index'...")
    if es.indices.exists(index="custom_inverted_index"):
        es.indices.delete(index="custom_inverted_index")

    index_actions = []
    # Αποθήκευση των στατιστικών συλλογής (N και avgdl)
    index_actions.append({
        "_index": "custom_inverted_index",
        "_id": "__collection_stats__",
        "_source": {
            "total_docs": len(docs),
            "avgdl": avgdl
        }
    })

    # Αποθήκευση κάθε όρου (term) με το df και τα postings του
    #df = document frequency - σε ποσα docs εμφανίστηκε
    #tf = term frequency - πόσες φορές εμφανίστηκε ο ορος σε ενα doc


    for term, postings in inverted_index.items():
        index_actions.append({
            "_index": "custom_inverted_index",
            "_id": term,
            "_source": {
                "term": term,
                "df": len(postings),
                "postings": postings
            }
        })

    helpers.bulk(es, index_actions)
    print(f"Ολοκληρώθηκε! Αποθηκεύτηκαν {len(inverted_index)} μοναδικοί όροι στο ευρετήριο.")

if __name__ == "__main__":
    build_and_store_indices()