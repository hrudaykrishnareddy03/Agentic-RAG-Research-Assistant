import os
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

MAX_FILES = 3
MAX_PAGES = 60
MAX_WEB_SEARCHES = 4
HISTORY_TURNS = 6
SESSION_TTL = 3600


def make_llm(api_key: str):
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_google_genai import ChatGoogleGenerativeAI

    limiter = InMemoryRateLimiter(requests_per_second=0.2, check_every_n_seconds=0.1, max_bucket_size=3)
    return ChatGoogleGenerativeAI(
        model=MODEL, google_api_key=api_key, rate_limiter=limiter, max_retries=2, timeout=60
    )
