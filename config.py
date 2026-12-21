import hashlib
import os
import threading
import time

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.environ.get("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

MAX_FILES = 3
MAX_PAGES = 60
MAX_WEB_SEARCHES = 4          # per question
HISTORY_TURNS = 6
SESSION_TTL = 3600          # open sessions at once
MAX_DISTANCE = 0.7            # cosine distance; chunks farther than this count as "not relevant"
WEB_SEARCHES_PER_HOUR = 200   # total for all visitors, protects your Tavily quota
REQUESTS_PER_SECOND = 0.25    # Gemini calls per second, per API key (free tier is about 15/minute)

_limiters = {}
_web_calls = []
_lock = threading.Lock()


def web_budget_ok() -> bool:
    """True if the server-wide hourly web search budget still has room (and uses one)."""
    now = time.time()
    with _lock:
        _web_calls[:] = [t for t in _web_calls if now - t < 3600]
        if len(_web_calls) >= WEB_SEARCHES_PER_HOUR:
            return False
        _web_calls.append(now)
        return True


def make_llm(api_key: str):
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_google_genai import ChatGoogleGenerativeAI

    # One limiter per key, shared by all turns, so the bucket refills while the user is idle.
    # The key is hashed so the raw key is never kept in this dict.
    k = hashlib.sha256(api_key.encode()).hexdigest()
    with _lock:
        if len(_limiters) > 500:
            _limiters.clear()
        if k not in _limiters:
            _limiters[k] = InMemoryRateLimiter(
                requests_per_second=REQUESTS_PER_SECOND, check_every_n_seconds=0.1, max_bucket_size=3
            )
        limiter = _limiters[k]
    return ChatGoogleGenerativeAI(
        model=MODEL, google_api_key=api_key, rate_limiter=limiter, max_retries=2, timeout=60,
        thinking_level="low",  # the default "minimal" can stop multi-step tool use too early
    )