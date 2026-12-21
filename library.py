"""Per-session document library: PDFs -> chunks -> in-memory Chroma collection."""
import threading
import time
import uuid

from pypdf import PdfReader
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import EMBED_MODEL, MAX_DISTANCE, MAX_FILES, MAX_PAGES, SESSION_TTL

_emb = None
_emb_lock = threading.Lock()
SESSIONS: dict[str, dict] = {}
_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)


def embeddings():
    global _emb
    with _emb_lock:
        if _emb is None:
            # Pin to CPU: on ZeroGPU, CUDA is only available inside @spaces.GPU functions.
            _emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={"device": "cpu"})
        return _emb


def new_session() -> str:
    sid = uuid.uuid4().hex
    SESSIONS[sid] = {
        "store": None, "collection": "c" + sid[:24], "files": {}, "history": [],
        "evidence": [], "questions": 0, "last": time.time(),
        "busy": threading.Lock(),      # held while a question is being answered
        "lib_lock": threading.Lock(),  # held while PDFs are being added or removed
    }
    return sid


def get_session(sid: str):
    s = SESSIONS.get(sid)
    if s:
        s["last"] = time.time()
    return s


def _store(s):
    if s["store"] is None:
        s["store"] = Chroma(
            collection_name=s["collection"],
            embedding_function=embeddings(),
            collection_metadata={"hnsw:space": "cosine"},  # distance = 1 - cosine similarity
        )
    return s["store"]


def add_pdf(s, name: str, path: str) -> int:
    if name not in s["files"] and len(s["files"]) >= MAX_FILES:
        raise ValueError(f"Library is full ({MAX_FILES} files). Remove one first.")
    if name in s["files"]:
        remove_file(s, name)
    reader = PdfReader(path)
    docs = []
    for i, page in enumerate(reader.pages[:MAX_PAGES]):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(page_content=text, metadata={"file": name, "page": i + 1}))
    chunks = _splitter.split_documents(docs)
    if not chunks:
        raise ValueError("No readable text found (scanned PDF?).")
    ids = [uuid.uuid4().hex for _ in chunks]
    _store(s).add_documents(chunks, ids=ids)
    s["files"][name] = ids
    return len(chunks)


def remove_file(s, name: str):
    ids = s["files"].pop(name, None)
    if ids and s["store"] is not None:
        s["store"].delete(ids=ids)


def search_library(s, query: str, k: int = 4):
    """Return up to k chunks, keeping only the ones that are actually close to the query."""
    if not s["files"] or s["store"] is None:
        return []
    hits = s["store"].similarity_search_with_score(query, k=k)
    return [doc for doc, distance in hits if distance <= MAX_DISTANCE]


def drop_session(sid: str):
    s = SESSIONS.pop(sid, None)
    if s and s["store"] is not None:
        try:
            s["store"].delete_collection()
        except Exception:
            pass


def purge():
    now = time.time()
    for sid in [k for k, v in SESSIONS.items() if now - v["last"] > SESSION_TTL]:
        drop_session(sid)
        yield sid