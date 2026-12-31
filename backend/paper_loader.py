import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5}(?:v\d+)?)")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
)
_md_splitter = RecursiveCharacterTextSplitter.from_language(
    "markdown", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
)


def _stamp_title(docs: list[Document], title: str) -> list[Document]:
    for doc in docs:
        doc.metadata["title"] = title
    return docs


def load_pdf(file_path: str) -> list[Document]:
    docs = PyMuPDFLoader(file_path).load()
    return _stamp_title(_splitter.split_documents(docs), Path(file_path).stem)


def load_text(file_path: str) -> list[Document]:
    docs = TextLoader(file_path, encoding="utf-8").load()
    return _stamp_title(_splitter.split_documents(docs), Path(file_path).stem)


def load_markdown(file_path: str) -> list[Document]:
    docs = TextLoader(file_path, encoding="utf-8").load()
    return _stamp_title(_md_splitter.split_documents(docs), Path(file_path).stem)


def load_webpage(url: str) -> list[Document]:
    docs = WebBaseLoader(url, requests_kwargs={"timeout": 30}).load()
    title = (docs[0].metadata.get("title") or url) if docs else url
    return _stamp_title(_splitter.split_documents(docs), title)


def _extract_arxiv_id(query: str) -> str | None:
    """Return bare ArXiv ID (no version suffix) if one appears in the query."""
    m = _ARXIV_ID_RE.search(query)
    if m:
        return re.sub(r"v\d+$", "", m.group(1))
    return None


def _arxiv_entry(**params: str) -> tuple[str, str]:
    """Resolve the first Atom entry with the same verified HTTPS client as the PDF."""
    response = requests.get(
        "https://export.arxiv.org/api/query",
        params={**params, "max_results": 1},
        timeout=15,
    )
    response.raise_for_status()
    entry = ET.fromstring(response.content).find("{*}entry")
    if entry is None:
        raise ValueError("No arXiv paper found. Check the title or enter its arXiv ID.")
    paper_id = _extract_arxiv_id(entry.findtext("{*}id") or "")
    if not paper_id:
        raise ValueError("Invalid paper ID returned by arXiv.")
    title = " ".join((entry.findtext("{*}title") or "").split())
    return paper_id, title or paper_id


def load_arxiv(query: str) -> list[Document]:
    """Download and chunk a paper by arXiv ID, URL or title."""
    arxiv_id = _extract_arxiv_id(query)
    title = ""
    if not arxiv_id:
        phrase = query.strip().strip('"')
        arxiv_id, title = _arxiv_entry(search_query=f'ti:"{phrase}"', sortBy="relevance")

    response = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=60)
    response.raise_for_status()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(response.content)
            tmp_path = tmp.name
        docs = PyMuPDFLoader(tmp_path).load()
        if not docs:
            raise ValueError(f"Could not load PDF for ArXiv ID: {arxiv_id}")
        title = title or (docs[0].metadata.get("title") or "").strip()
        if not title:
            _, title = _arxiv_entry(id_list=arxiv_id)
        return _stamp_title(_splitter.split_documents(docs), title)
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def load_document(source: str) -> list[Document]:
    """Dispatch to the appropriate loader based on URL prefix or file extension."""
    if source.startswith(("http://", "https://")):
        return load_webpage(source)
    ext = Path(source).suffix.lower()
    if ext == ".pdf":
        return load_pdf(source)
    if ext == ".txt":
        return load_text(source)
    if ext in (".md", ".markdown"):
        return load_markdown(source)
    raise ValueError(f"Unsupported file type: {ext}")
