import os

from dotenv import load_dotenv

load_dotenv()


def _load_streamlit_secrets() -> None:
    """On Streamlit Community Cloud, settings live in st.secrets. Copy the top-level ones into
    the environment (without overriding real env vars) so every os.getenv below sees them."""
    try:
        import streamlit as st
        from streamlit.runtime import exists as in_streamlit

        if not in_streamlit():
            return
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(key, str(value))
    except Exception:  # no secrets file, or Streamlit not installed: nothing to load
        pass


_load_streamlit_secrets()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
DB_PATH = os.getenv("INVOICE_DB_PATH", "invoices.db")
SQLITE_URL = f"sqlite:///{DB_PATH}"


def _normalize_db_url(url: str) -> str:
    """Neon gives postgres:// or postgresql:// URLs; SQLAlchemy needs the psycopg driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


# Hosted Postgres (e.g. Neon free tier). Unset -> local SQLite file at DB_PATH.
DATABASE_URL = _normalize_db_url(os.getenv("DATABASE_URL", "").strip()) or SQLITE_URL
# If DATABASE_URL can't be reached at startup, use SQLite instead of failing.
DB_FALLBACK_TO_SQLITE = os.getenv("DB_FALLBACK_TO_SQLITE", "false").lower() in ("1", "true", "yes")

# Telegram bot (token from @BotFather). Optional allowlist of numeric Telegram user ids.
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_ALLOWED_USERS = {
    int(u) for u in os.getenv("TELEGRAM_ALLOWED_USERS", "").replace(" ", "").split(",") if u
}
TESSERACT_CMD = os.getenv("TESSERACT_CMD")
# Optional: "low" answers faster, "high" thinks longer. Unset uses the model's default
# (full thinking). Applies to GEMINI_MODEL.
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL") or None
# Give up on a single model request after this long (then the fallback model is tried).
# Generous so full thinking on long invoices isn't cut off.
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "180"))
# When both models return 503 "high demand", retry the whole primary -> fallback chain.
# Total attempts (1 = no retry); waits grow from the initial value with jitter, max 60s.
LLM_RETRY_ATTEMPTS = int(os.getenv("LLM_RETRY_ATTEMPTS", "4"))
LLM_RETRY_INITIAL_WAIT_SECONDS = float(os.getenv("LLM_RETRY_INITIAL_WAIT_SECONDS", "5"))

# Public demo (e.g. Streamlit Community Cloud): shows a notice, hides Delete, and caps usage
# so anonymous visitors can't wipe the sample data or burn the Gemini free quota.
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() in ("1", "true", "yes")
DEMO_DAILY_UPLOAD_LIMIT = int(os.getenv("DEMO_DAILY_UPLOAD_LIMIT", "20"))  # all visitors, per UTC day
DEMO_SESSION_QUESTION_LIMIT = int(os.getenv("DEMO_SESSION_QUESTION_LIMIT", "10"))  # per browser session

# Your own business name as it appears on invoices. Invoices where it is the seller count
# as sales (money in); everything else is a purchase (money out).
MY_BUSINESS_NAME = os.getenv("MY_BUSINESS_NAME", "").strip()

# Max characters of raw document text sent to the LLM for extraction.
MAX_TEXT_CHARS = 15000
# A PDF page with less embedded text than this is treated as scanned and OCR'd.
MIN_PDF_TEXT_CHARS = 30
