import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
HF_EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
).strip()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "5"))
MAX_WEB_RESULTS = int(os.getenv("MAX_WEB_RESULTS", "5"))


def validate_settings():
    """Validate the API keys required for the selected retrieval workflow."""
    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add it to your local .env file "
            "or Hugging Face Space Secrets."
        )

    if not TAVILY_API_KEY:
        raise RuntimeError(
            "TAVILY_API_KEY is missing. Add it to your local .env file "
            "or Hugging Face Space Secrets."
        )
