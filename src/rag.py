import os
import sys
import json
import urllib.request
import urllib.error

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.advanced_models import GowModel, EmbeddingModel, load_docs, doc_text
from src.ir_models_lib import bm25_lib, vsm_lib
from src.ir_models import bm25, VSM
from src.evaluation import parse_cf_queries

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")


def generate_with_ollama(prompt, model=DEFAULT_OLLAMA_MODEL, system_prompt="", temperature=0.2, base_url=OLLAMA_URL, timeout=300): 
    # κλήση τοπικού μοντέλου μέσω Ollama HTTP API και επιστροφή της απάντησης ως κείμενο

    payload = {"model": model, 
               "prompt": prompt, 
               "stream": False, 
               "options": {"temperature": temperature}
    }
    if system_prompt:
        payload["system"] = system_prompt

    req = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return (data.get("response") or "").strip()
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Αδυναμία σύνδεσης στο Ollama ({base_url}). Βεβαιωθείτε ότι τρέχει το Ollama και υπάρχει το μοντέλο '{model}'.") from exc


class RAGPipeline:
    # ανάκτηση εγγράφων από τη συλλογή και παραγωγή απάντησης με τοπικό LLM μέσω Ollama

    # System prompt που περιορίζει το LLM στα ανακτηθέντα έγγραφα και ζητάει ρητή αναφορά doc_id
    SYSTEM_PROMPT = (
        "You are an information retrieval assistant. Answer the user's question "
        "in clear, accurate English based strictly on the provided documents from the collection. "
        "Do not invent facts, citations, or document IDs. "
        "If the provided documents do not contain enough information to answer the question, "
        "state that clearly. Cite the exact doc_id (e.g., [doc_id=00533]) whenever you use information from a document."
    )

    def __init__(self, docs=None, retriever_name="Library BM25", ollama_model=DEFAULT_OLLAMA_MODEL, ollama_url=OLLAMA_URL):
        self.docs = docs if docs is not None else load_docs()

        self.docs_by_id = {}
        for d in self.docs:
            raw_id = str(d["doc_id"]).strip()
            self.docs_by_id[raw_id] = d
            self.docs_by_id[self._normalize_id(raw_id)] = d

        self.retriever_name = retriever_name
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url

        self._gow = None
        self._emb = None

    @staticmethod
    def _normalize_id(doc_id):  # κανονικοποίηση doc_id σε 5 ψηφία με μηδενικά μπροστά 
        s = str(doc_id).strip()
        return s.zfill(5) if s.isdigit() else s

    def _get_gow(self):  # δημιουργία και επιστροφή του μοντέλου Graph of Words 
        if self._gow is None:
            self._gow = GowModel(self.docs)
        return self._gow

    def _get_emb(self):  # δημιουργία και επιστροφή του μοντέλου Embeddings 
        if self._emb is None:
            self._emb = EmbeddingModel(self.docs)
        return self._emb

    def retrieve(self, query, top_k=5):  # ανάκτηση των top_k εγγράφων μόνο βάσει του ερωτήματος, χωρίς χρήση των σχετικών εγγράφων (RD)
        if self.retriever_name == "Library BM25":
            raw = bm25_lib(query)[:top_k]
        elif self.retriever_name == "Custom BM25":
            raw = bm25(query)[:top_k]
        elif self.retriever_name == "Library VSM":
            raw = vsm_lib(query)[:top_k]
        elif self.retriever_name == "Custom VSM":
            raw = VSM(query)[:top_k]
        elif self.retriever_name == "Graph of Words (TW-IDF)":
            raw = self._get_gow().search(query, k=top_k)
        elif self.retriever_name == "Embeddings (MiniLM-L6)":
            raw = self._get_emb().search(query, k=top_k)
        else:
            raise ValueError(f"Άγνωστος retriever: {self.retriever_name}")

        retrieved = []
        for item in raw:
            raw_id = str(item[0] if isinstance(item, (tuple, list)) else item).strip()
            score = float(item[1]) if isinstance(item, (tuple, list)) and len(item) > 1 else 0.0
            doc = self.docs_by_id.get(raw_id) or self.docs_by_id.get(self._normalize_id(raw_id))
            if doc is not None:
                canonical_id = str(doc["doc_id"]).strip()
                retrieved.append({
                    "doc_id": canonical_id,
                    "score": score,
                    "title": doc.get("title", ""),
                    "text": doc_text(doc)
                })
        return retrieved

    def build_prompt(self, query, retrieved_docs, max_chars_per_doc=700):
        # δημιουργία τελικού prompt με το κείμενο των ανακτηθέντων εγγράφων (έως max_chars_per_doc χαρακτήρες ανά έγγραφο)
        context_blocks = []
        for idx, d in enumerate(retrieved_docs, start=1):
            snippet = d["text"][:max_chars_per_doc].strip()
            context_blocks.append(f"[Document {idx} | doc_id={d['doc_id']} | Title={d['title'] or 'Untitled'}]\n{snippet}")
        context_str = "\n\n".join(context_blocks) if context_blocks else "(No relevant documents retrieved)"
        return (
            f"User question:\n{query}\n\n"
            f"Retrieved collection documents:\n{context_str}\n\n"
            f"Write a concise, well-grounded answer in English based only on the documents above."
        )

    def answer(self, query, top_k=5, temperature=0.2):
        # ανάκτηση εγγράφων, δημιουργία prompt και επιστροφή της απάντησης του LLM μαζί με τις πηγές
        retrieved = self.retrieve(query, top_k=top_k)
        prompt = self.build_prompt(query, retrieved)
        response = generate_with_ollama(
            prompt=prompt, 
            model=self.ollama_model, 
            system_prompt=self.SYSTEM_PROMPT, 
            temperature=temperature, 
            base_url=self.ollama_url
        )
        return {"query": query, 
                "answer": response, 
                "sources": retrieved
        }


def evaluate_rag_sample(num_queries=20, top_k=10, ollama_model=DEFAULT_OLLAMA_MODEL):
    # εκτέλεση του RAG σε ερωτήματα του cfquery και εμφάνιση των αποτελεσμάτων
    queries = parse_cf_queries()[:num_queries]
    docs = load_docs()
    rag = RAGPipeline(docs=docs, retriever_name="Library BM25", ollama_model=ollama_model)

    for qid, qtext, relevant_set in queries:
        result = rag.answer(qtext, top_k=top_k)
        retrieved_ids = {s["doc_id"] for s in result["sources"]}
        normalized_relevant = {RAGPipeline._normalize_id(r) for r in relevant_set}
        overlap = len(retrieved_ids & normalized_relevant)
        print("=" * 70)
        print(f"Query ID: {qid} | Επικάλυψη top-{top_k} με RD: {overlap}/{top_k}")
        print(f"Ερώτημα: {qtext}")
        print(f"Ανακτηθέντα doc_ids: {[s['doc_id'] for s in result['sources']]}")
        print(f"\nΑπάντηση LLM:\n{result['answer']}\n")


if __name__ == "__main__":
    evaluate_rag_sample(num_queries=20, top_k=10)