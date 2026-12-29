import os
import re
import sys

try:
    from src.ir_models import bm25, VSM
    from src.ir_models_lib import bm25_lib, vsm_lib
    from src.advanced_models import GowModel, EmbeddingModel, load_docs
except ModuleNotFoundError:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.ir_models import bm25, VSM
    from src.ir_models_lib import bm25_lib, vsm_lib
    from src.advanced_models import GowModel, EmbeddingModel, load_docs

DEFAULT_QUERY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "cfc",
    "cfquery",
)


def parse_cf_queries(filepath=DEFAULT_QUERY_PATH):
    """Διαβάζει το cfquery και επιστρέφει λίστα από (query_id, query_text, relevant_set)."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    queries = []
    records = re.split(r"\n(?=QN\s+)", content.strip())
    for rec in records:
        if not rec.strip():
            continue

        qn_match = re.search(r"^QN\s+(\d+)", rec, re.MULTILINE)
        qu_match = re.search(r"^QU\s+(.*?)(?=\n[A-Z]{2}\s|\Z)", rec, re.DOTALL | re.MULTILINE)
        rd_match = re.search(r"^RD\s+(.*?)(?=\n[A-Z]{2}\s|\Z)", rec, re.DOTALL | re.MULTILINE)

        if not (qn_match and qu_match and rd_match):
            continue

        query_id = qn_match.group(1).strip()
        query_text = " ".join(qu_match.group(1).split())

        # Κάθε εγγραφή στο RD είναι ζεύγος: <doc_id> <4-digit relevance>
        rd_tokens = rd_match.group(1).split()
        relevant = set()
        for i in range(0, len(rd_tokens) - 1, 2):
            doc_id = str(int(rd_tokens[i]))
            rel_score = rd_tokens[i + 1]
            # Κάθε ψηφίο != '0' σημαίνει ότι κάποιος κριτής το θεώρησε σχετικό
            if any(ch != "0" for ch in rel_score):
                relevant.add(doc_id)

        queries.append((query_id, query_text, relevant))

    return queries


def _normalize_doc_ids(R):
    """Επιστρέφει λίστα doc_ids (strings χωρίς αρχικά μηδενικά) από λίστα (doc_id, score) ή doc_id."""
    ids = []
    for item in R:
        doc_id = item[0] if isinstance(item, (tuple, list)) else item
        ids.append(str(int(doc_id)))
    return ids


def PatK(R, relevant, k=10):
    """Precision@K: ποσοστό σχετικών εγγράφων στα top-K αποτελέσματα."""
    if k <= 0:
        return 0.0
    top_k = _normalize_doc_ids(R)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k


def APatK(R, relevant, k=10):
    """Average Precision@K για ένα ερώτημα."""
    if not relevant or k <= 0:
        return 0.0
    top_k = _normalize_doc_ids(R)[:k]
    hits = 0
    precision_sum = 0.0
    for i, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / i
    denom = min(len(relevant), k)
    return precision_sum / denom if denom > 0 else 0.0


def MAPatK(all_results, all_relevant, k=10):
    """Mean Average Precision@K σε όλα τα ερωτήματα."""
    if not all_results:
        return 0.0
    ap_scores = [APatK(R, rel, k) for R, rel in zip(all_results, all_relevant)]
    return sum(ap_scores) / len(ap_scores)


def evaluate_model(name, search_fn, queries, k=10):
    all_results = []
    all_relevant = []
    p_scores = []

    for _, query_text, relevant in queries:
        results = search_fn(query_text)
        all_results.append(results)
        all_relevant.append(relevant)
        p_scores.append(PatK(results, relevant, k))

    mean_p = sum(p_scores) / len(p_scores) if p_scores else 0.0
    map_k = MAPatK(all_results, all_relevant, k)
    return {
        "name": name,
        f"P@{k}": mean_p,
        f"MAP@{k}": map_k,
    }


def main(k=10):
    queries = parse_cf_queries()
    print(f"Φορτώθηκαν {len(queries)} ερωτήματα από το cfquery (k={k}).\n")

    docs = load_docs()
    gow_model = GowModel(docs)
    emb_model = EmbeddingModel(docs)

    models = [
        ("Custom BM25", lambda q: bm25(q)[:k]),
        ("Custom VSM", lambda q: VSM(q)[:k]),
        ("Library BM25 (rank_bm25)", lambda q: bm25_lib(q)[:k]),
        ("Library VSM (scikit-learn)", lambda q: vsm_lib(q)[:k]),
        (GowModel.name, lambda q: gow_model.search(q, k=k)),
        (EmbeddingModel.name, lambda q: emb_model.search(q, k=k))
    ]

    print(f"{'Model':<28} {'P@' + str(k):>8} {'MAP@' + str(k):>10}")
    print("-" * 48)
    for name, fn in models:
        metrics = evaluate_model(name, fn, queries, k=k)
        print(f"{metrics['name']:<28} {metrics[f'P@{k}']:>8.4f} {metrics[f'MAP@{k}']:>10.4f}")


if __name__ == "__main__":
    main(k=10)
