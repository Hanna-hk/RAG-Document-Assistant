"""
RAG Document Assistant — Streamlit Frontend.

Provides a lightweight web interface for uploading PDF documents, ingesting
their text embeddings into Supabase (pgvector), and running grounded Q&A
with page-level source citations via Retrieval-Augmented Generation (RAG).

Run locally with:
    streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv

from embedders import SentenceTransformerEmbedder
from ingest import DocumentIngestor
from llm import GroqLLMClient
from rag import RagService
from stores import SupabaseVectorStore

# Load environment variables from the local .env file before initializing clients.
load_dotenv()


@st.cache_resource
def build_services() -> tuple[DocumentIngestor, RagService]:
    """Initialize and cache core RAG services across Streamlit reruns.

    Using `@st.cache_resource` ensures heavy objects—such as the embedding
    model, database client, and LLM client—are instantiated only once per
    server session rather than on every UI interaction.

    Returns:
        tuple[DocumentIngestor, RagService]: Configured ingestion pipeline
        and RAG query service sharing the same embedder and vector store.
    """
    embedder = SentenceTransformerEmbedder()
    store = SupabaseVectorStore(
        url=os.environ["SUPABASE_URL"],
        key=os.environ["SUPABASE_KEY"],
    )
    llm = GroqLLMClient(
        api_key=os.environ["GROQ_API_KEY"],
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    )

    ingestor = DocumentIngestor(
        embedder=embedder,
        store=store,
        chunk_size=150,
        overlap=30,
    )
    rag_service = RagService(
        embedder=embedder,
        store=store,
        llm=llm,
    )
    return ingestor, rag_service


# --- Application Initialization ---
ingestor, rag = build_services()
st.title("RAG-Assistant for document analysis")

# --- Document Ingestion Flow ---
uploaded_file = st.file_uploader("Load PDF", type="pdf")
if uploaded_file:
    # Build a composite key (name + size) to avoid re-ingesting the same file on UI reruns.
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

# --- Question Answering Flow ---
query = st.text_input("Ask a question based on the documents:")
if query:
    with st.spinner("Searching for the answer..."):
        answer, sources = rag.answer(query)

    st.write(answer)

    # Display retrieved source citations and similarity scores for transparency.
    with st.expander("Sources"):
        for s in sources:
            meta = s["metadata"]
            page = f", p. {meta['page']}" if "page" in meta else ""
            st.write(f"- {meta['source']}{page} (similarity: {s['similarity']:.2f})")