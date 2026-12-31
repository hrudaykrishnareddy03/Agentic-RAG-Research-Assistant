"""Per-user source library: load, chunk, index and search whatever the user adds."""
import uuid
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_tavily import TavilyExtract
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
TOP_K = 5
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Loaded once and shared by all users.
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)


class SourceLibrary:
    """One in-memory collection per user session, so users never see each other's files."""

    def __init__(self):
        self.store = Chroma(
            collection_name=f"session_{uuid.uuid4().hex}",
            embedding_function=embeddings,
        )
        self.sources: list[str] = []

    def add_file(self, path: str) -> str:
        file = Path(path)
        suffix = file.suffix.lower()

        if suffix == ".pdf":
            documents = PyPDFLoader(str(file)).load()
        elif suffix in {".txt", ".md"}:
            text = file.read_text(encoding="utf-8", errors="ignore")
            documents = [Document(page_content=text)]
        else:
            raise ValueError("Only PDF, TXT and MD files are supported.")

        return self._index(documents, file.name)

    def add_url(self, url: str) -> str:
        url = url.strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError("Enter a full link starting with http:// or https://")

        # Tavily fetches the page, so this server never requests user-supplied links itself.
        response = TavilyExtract().invoke({"urls": [url]})
        results = response.get("results", []) if isinstance(response, dict) else []
        documents = [Document(page_content=r.get("raw_content") or "") for r in results]

        return self._index(documents, url)

    def _index(self, documents: list[Document], name: str) -> str:
        if name in self.sources:
            return f"{name}: already added"

        chunks = [c for c in splitter.split_documents(documents) if c.page_content.strip()]
        if not chunks:
            raise ValueError("No readable text found. Scanned PDFs need OCR first.")

        for chunk in chunks:
            chunk.metadata["name"] = name
        for start in range(0, len(chunks), 500):
            self.store.add_documents(chunks[start : start + 500])

        self.sources.append(name)
        return f"{name}: added ({len(chunks)} chunks)"

    def search(self, query: str) -> str:
        if not self.sources:
            return "The user has not added any sources."

        blocks = []
        for number, doc in enumerate(self.store.similarity_search(query, k=TOP_K), start=1):
            page = doc.metadata.get("page")
            where = f", p. {page + 1}" if isinstance(page, int) else ""
            blocks.append(
                f"[Excerpt {number} | {doc.metadata['name']}{where}]\n{doc.page_content.strip()}"
            )
        return "\n\n".join(blocks)

    def delete(self) -> None:
        self.store.delete_collection()
        self.sources.clear()