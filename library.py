import os
import time
import uuid
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from config import EMBED_MODEL, MAX_FILES, MAX_PAGES, SESSION_TTL

_embeddings = None
SESSIONS: dict[str, dict] = {}


def embeddings():
    """Load the embedding model once per process."""
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL, encode_kwargs={"normalize_embeddings": True})
    return _embeddings


def drop_store(s):
    if s.get("store") is not None:
        try:
            s["store"].delete_collection()
        except Exception:
            pass
        s["store"] = None


def purge():
    now = time.time()
    for sid in [k for k, v in SESSIONS.items() if now - v["last"] > SESSION_TTL]:
        drop_store(SESSIONS[sid])
        del SESSIONS[sid]


def get_session(sid: str) -> dict:
    purge()
    s = SESSIONS.get(sid)
    if s is None:
        s = {"store": None, "lib_key": (), "history": [], "evidence": [],
             "passages": 0, "files": [], "notes": [], "last": time.time(),
             "collection": "s" + uuid.uuid4().hex[:12]}
        SESSIONS[sid] = s
    s["last"] = time.time()
    return s


def _read_pdf(path: str):
    name = os.path.basename(path)
    reader = PdfReader(path)
    docs = []
    for i, page in enumerate(reader.pages[:MAX_PAGES]):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(page_content=text,
                                 metadata={"source": name, "page": i + 1}))
    return docs, len(reader.pages)


def status_text(s: dict) -> str:
    if not s["files"]:
        base = "No documents loaded. Answers will come from web search."
    else:
        n = len(s["files"])
        base = f"{n} document{'s' if n != 1 else ''}, {s['passages']} passages indexed."
    if s["notes"]:
        base += "\n\n" + "\n".join(f"- {n}" for n in s["notes"])
    return base


def sync_library(sid: str, files) -> str:
    """Index the uploaded PDFs for this session. Rebuilds only when the file set changes."""
    s = get_session(sid)
    paths = [getattr(f, "name", f) for f in (files or [])][:MAX_FILES]
    key = tuple((os.path.basename(p), os.path.getsize(p)) for p in paths)
    if key == s["lib_key"]:
        return status_text(s)

    drop_store(s)
    s.update({"lib_key": key, "passages": 0, "files": [], "notes": []})
    if not paths:
        return status_text(s)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = []
    for p in paths:
        name = os.path.basename(p)
        try:
            docs, total = _read_pdf(p)
        except Exception:
            s["notes"].append(f"{name}: could not be read.")
            continue
        if not docs:
            s["notes"].append(f"{name}: no extractable text (it may be a scan).")
            continue
        if total > MAX_PAGES:
            s["notes"].append(f"{name}: only the first {MAX_PAGES} pages were read.")
        s["files"].append(name)
        chunks += splitter.split_documents(docs)

    if chunks:
        store = Chroma(collection_name=s["collection"], embedding_function=embeddings())
        store.add_documents(chunks)
        s["store"] = store
        s["passages"] = len(chunks)
    return status_text(s)


def search_library(s: dict, query: str, k: int = 4):
    if s.get("store") is None:
        return []
    return s["store"].similarity_search(query, k=k)