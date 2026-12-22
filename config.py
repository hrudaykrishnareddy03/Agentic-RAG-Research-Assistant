import hashlib
import os
import threading
import time

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.environ.get("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

MAX_FILES = 3            # PDFs per session
MAX_PAGES = 60           # pages read per PDF
MAX_DISTANCE = 2.0       # cosine distance cut-off; 2.0 keeps every retrieved chunk
MAX_WEB_SEARCHES = 4     # per question, protects your Tavily quota
WEB_SEARCHES_PER_HOUR = 200  # across all visitors
HISTORY_TURNS = 6        # past exchanges sent back to the model
SESSION_TTL = 60 * 60    # seconds of inactivity before a session is dropped

_web_calls = []
_web_lock = threading.Lock()
_limiters = {}
_limiter_lock = threading.Lock()


def web_budget_ok() -> bool:
    """Record one web search if the server-wide hourly budget allows it."""
    now = time.time()
    with _web_lock:
        _web_calls[:] = [t for t in _web_calls if now - t < 3600]
        if len(_web_calls) >= WEB_SEARCHES_PER_HOUR:
            return False
        _web_calls.append(now)
        return True


def make_llm(api_key: str):
    # One limiter per key, so it persists across questions.
    digest = hashlib.sha256(api_key.encode()).hexdigest()
    with _limiter_lock:
        if digest not in _limiters:
            if len(_limiters) >= 500:
                _limiters.clear()
            _limiters[digest] = InMemoryRateLimiter(
                requests_per_second=0.25, check_every_n_seconds=0.1, max_bucket_size=3)
        limiter = _limiters[digest]
    return ChatGoogleGenerativeAI(model=MODEL, google_api_key=api_key, thinking_level="low",
                                  max_retries=2, timeout=60, rate_limiter=limiter)