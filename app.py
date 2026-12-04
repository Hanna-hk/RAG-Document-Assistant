"""
RAG-Assistant for document analysis.

Streamlit UI: upload a PDF, ingest it into Supabase/pgvector, and ask
questions answered via retrieval-augmented generation.

Run with:
    streamlit run app.py
"""
import os

import streamlit as st
from dotenv import load_dotenv

from embedders import SentenceTransformerEmbedder
from stores import SupabaseVectorStore
from llm import GroqLLMClient
from ingest import DocumentIngestor
from rag import RagService

load_dotenv()
@st.cache_resource
def build_services():
    """Create the heavy objects once and reuse them across Streamlit reruns."""
    embedder = SentenceTransformerEmbedder()
    store = SupabaseVectorStore(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    llm = GroqLLMClient(
        os.environ["GROQ_API_KEY"],
        os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    )
    return DocumentIngestor(embedder, store, chunk_size=150, overlap=30), RagService(embedder, store, llm)

ingestor, rag = build_services()

st.title("RAG-Assistant for document analysis")

uploaded_file = st.file_uploader("Load PDF", type="pdf")
if uploaded_file:
    file_id = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("ingested_file") != file_id:
        try:
            with st.spinner("Processing document..."):
                count = ingestor.ingest(uploaded_file, filename=uploaded_file.name)
                st.success(f"Document loaded: {count} chunks stored.")
            st.session_state["ingested_file"] = file_id
            st.success("Document has been loaded to the base!")
        except Exception as e:
            st.error(f"Failed to process document: {e}")

query = st.text_input("Ask a question based on the documents:")
if query:
    with st.spinner("Searching for the answer..."):
        answer, sources = rag.answer(query)
    st.write(answer)
    with st.expander("Sources"):
        for s in sources:
            meta = s["metadata"]
            page = f", p. {meta['page']}" if "page" in meta else ""
            st.write(f"- {meta['source']}{page} (similarity: {s['similarity']:.2f})")