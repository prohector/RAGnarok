import os
import sys
import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.rag import RAGPipeline, DEFAULT_OLLAMA_MODEL, OLLAMA_URL
from src.advanced_models import load_docs
from src.evaluation import parse_cf_queries


@st.cache_resource
def get_collection_data():
    # φόρτωση της συλλογής εγγράφων και των ερωτημάτων της συλλογής
    docs = load_docs()
    queries = parse_cf_queries()
    return docs, queries


def main():
    st.set_page_config(page_title="RAGnarok - IR & RAG Demo", layout="wide")
    st.title("RAGnarok — Ανάκτηση Πληροφορίας")
    st.caption("Αξιολόγηση RAG πάνω στα ερωτήματα της συλλογής CF με τοπικό LLM μέσω Ollama.")

    docs, cf_queries = get_collection_data()

    st.sidebar.header("Ρυθμίσεις RAG")
    retriever_options = [
        "Library BM25",
        "Custom BM25",
        "Library VSM",
        "Custom VSM",
        "Graph of Words (TW-IDF)",
        "Embeddings (MiniLM-L6)"
    ]
    retriever_name = st.sidebar.selectbox("Μοντέλο ανάκτησης (Retriever)", retriever_options, index=0)
    top_k = st.sidebar.slider("Αριθμός ανακτηθέντων εγγράφων (top_k)", min_value=1, max_value=20, value=10)
    temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
    ollama_model = st.sidebar.text_input("Μοντέλο Ollama", value=DEFAULT_OLLAMA_MODEL)
    ollama_url = st.sidebar.text_input("Ollama URL", value=OLLAMA_URL)

    query_labels = [f"{qid}: {qtext}" for qid, qtext, _ in cf_queries]
    chosen_idx = st.selectbox("Διάλεξε ερώτημα από τη συλλογή CF", range(len(query_labels)), format_func=lambda i: query_labels[i])
    _, query_text, selected_relevant = cf_queries[chosen_idx]
    st.text_area("Ερώτημα", value=query_text, height=70, disabled=True)

    if st.button("Εκτέλεση RAG", type="primary"):
        with st.spinner("Ανάκτηση εγγράφων και παραγωγή απάντησης από το Ollama..."):
            try:
                rag = RAGPipeline(
                    docs=docs,
                    retriever_name=retriever_name,
                    ollama_model=ollama_model.strip() or DEFAULT_OLLAMA_MODEL,
                    ollama_url=ollama_url.strip() or OLLAMA_URL
                )
                result = rag.answer(query_text, top_k=top_k, temperature=temperature)
            except Exception as exc:
                st.error(f"Σφάλμα κατά την εκτέλεση του RAG: {exc}")
                return

        st.subheader("Απάντηση LLM")
        st.write(result["answer"])

        retrieved_ids = {s["doc_id"] for s in result["sources"]}
        if selected_relevant:
            normalized_relevant = {RAGPipeline._normalize_id(r) for r in selected_relevant}
            overlap = len(retrieved_ids & normalized_relevant)
            st.info(f"Επικάλυψη top-{top_k} με σχετικά έγγραφα (RD): {overlap}/{top_k}")

        st.subheader("Ανακτηθέντα έγγραφα")
        if not result["sources"]:
            st.write("Δεν ανακτήθηκαν έγγραφα.")
        else:
            for idx, src in enumerate(result["sources"], start=1):
                title = src["title"] or "Χωρίς τίτλο"
                with st.expander(f"#{idx} | doc_id={src['doc_id']} | score={src['score']:.4f} | {title}"):
                    st.write(src["text"])


if __name__ == "__main__":
    main()