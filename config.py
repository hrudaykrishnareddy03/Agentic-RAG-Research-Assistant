import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
load_dotenv()

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

MAX_FILES = 3            # PDFs per session
MAX_PAGES = 60           # pages read per PDF
MAX_WEB_SEARCHES = 4     # per question, protects your Tavily quota
HISTORY_TURNS = 6        # past exchanges sent back to the model
SESSION_TTL = 60 * 60    # seconds of inactivity before a session is dropped

def make_llm(api_key: str):
    # The free tier allows about 15 requests a minute per key.
    limiter = InMemoryRateLimiter(requests_per_second=0.2,
                                  check_every_n_seconds=0.1,
                                  max_bucket_size=3)
    return ChatGoogleGenerativeAI(model=MODEL, google_api_key=api_key,
                                  max_retries=2, timeout=60, rate_limiter=limiter)