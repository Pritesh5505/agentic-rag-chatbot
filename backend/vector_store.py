import os

from dotenv import load_dotenv
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# ── Config ───────────────────────────────────────────────────────────────────

EMBEDDING_DIM = 1536  # text-embedding-3-small
INDEX_NAME = "papeer"  # Single Pinecone index for all sessions

# ── Singletons ────────────────────────────────────────────────────────────────

base_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
embedding_file_store = LocalFileStore("./embedding_cache/")
embeddings = CacheBackedEmbeddings.from_bytes_store(
    base_embeddings,
    embedding_file_store,
    namespace=base_embeddings.model,
    query_embedding_cache=True,
    key_encoder="blake2b",
)

# Initialize Pinecone client
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Create index if it doesn't exist
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=EMBEDDING_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(INDEX_NAME)


# ── Namespace (Session Isolation) ────────────────────────────────────────────

def get_namespace(session_id: str) -> str:
    """Convert session_id to valid Pinecone namespace."""
    return f"session_{session_id.replace('-', '_')}"


def get_vectorstore(session_id: str) -> PineconeVectorStore:
    """Get or create a vector store for the given session (namespace)."""
    namespace = get_namespace(session_id)
    return PineconeVectorStore(
        index=index,
        embedding=embeddings,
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
    results = index.query(
        vector=dummy_vector,
        top_k=10000,  # Large number to get all
        namespace=namespace,
        include_metadata=True,
    )

    seen: set[str] = set()
    titles: list[str] = []
    for match in results.matches:
        title = (match.metadata or {}).get("metadata", {}).get("title")
        if title and title not in seen:
            seen.add(title)
            titles.append(title)
    return titles


def search(query: str, session_id: str, k: int = 4) -> list[Document]:
    return get_vectorstore(session_id).similarity_search(query, k=k)
