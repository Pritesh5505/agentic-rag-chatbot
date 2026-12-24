import os
from functools import cache

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from backend.embeddings import EMBEDDING_DIM, INDEX_NAME, get_embeddings

load_dotenv()


@cache
def get_index():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(INDEX_NAME)


# ── Namespace (Session Isolation) ────────────────────────────────────────────

def get_namespace(session_id: str) -> str:
    """Convert session_id to valid Pinecone namespace."""
    return f"session_{session_id.replace('-', '_')}"


def get_vectorstore(session_id: str) -> PineconeVectorStore:
    """Get or create a vector store for the given session (namespace)."""
    namespace = get_namespace(session_id)
    return PineconeVectorStore(
        index=get_index(),
        embedding=get_embeddings(),
        namespace=namespace,
    )


# ── Public API ───────────────────────────────────────────────────────────────

def add_paper(docs: list[Document], session_id: str) -> None:
    get_vectorstore(session_id).add_documents(docs)


def list_papers(session_id: str) -> list[str]:
    """List unique paper titles in a session's namespace."""
    namespace = get_namespace(session_id)

    # Query with a dummy vector to fetch all metadata
    # Pinecone requires a vector for query, so we use a zero vector
    dummy_vector = [0.0] * EMBEDDING_DIM
    results = get_index().query(
        vector=dummy_vector,
        top_k=10000,  # Large number to get all
        namespace=namespace,
        include_metadata=True,
    )

    seen: set[str] = set()
    titles: list[str] = []
    for match in results.matches:
        metadata = match.metadata or {}
        title = metadata.get("title") or (metadata.get("metadata") or {}).get("title")
        if title and title not in seen:
            seen.add(title)
            titles.append(title)
    return titles


def search(query: str, session_id: str, k: int = 4) -> list[Document]:
    return get_vectorstore(session_id).similarity_search(query, k=k)
