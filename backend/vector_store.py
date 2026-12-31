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


def _session_metadata(session_id: str):
    """Read stored text and page offsets without embedding a search query."""
    results = get_index().query(
        vector=[0.0] * EMBEDDING_DIM,
        top_k=10000,
        namespace=get_namespace(session_id),
        include_metadata=True,
    )
    for match in results.matches:
        metadata = match.metadata or {}
        title = metadata.get("title") or (metadata.get("metadata") or {}).get("title")
        if title:
            yield title, metadata


def list_papers(session_id: str) -> list[str]:
    return sorted({title for title, _ in _session_metadata(session_id)})


def paper_chunks(session_id: str, query: str) -> list[Document]:
    """Return a single paper in reading order, or ask for clarification."""
    papers: dict[str, list[Document]] = {}
    for title, metadata in _session_metadata(session_id):
        if text := metadata.get("text"):
            papers.setdefault(title, []).append(
                Document(page_content=text, metadata={
                    "title": title,
                    "page": metadata.get("page", 0),
                    "start_index": metadata.get("start_index", 0),
                })
            )
    if not papers:
        return []
    if len(papers) == 1:
        title = next(iter(papers))
    else:
        matches = [name for name in papers if name.casefold() in query.casefold()]
        if len(matches) != 1:
            raise ValueError("Which paper should I summarize? Include its title from Loaded Documents.")
        title = matches[0]
    return sorted(papers[title], key=lambda d: (d.metadata["page"], d.metadata["start_index"]))


def search(query: str, session_id: str, k: int = 4) -> list[Document]:
    return get_vectorstore(session_id).similarity_search(query, k=k)
