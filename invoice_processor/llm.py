"""LangChain + Google Gemini: structured invoice extraction and summarization."""
import logging
from functools import lru_cache
from typing import Optional

from google.genai.errors import ServerError
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from . import config

log = logging.getLogger(__name__)

class LineItem(BaseModel):
    description: str = Field(description="What was billed")
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = Field(None, description="Line total")


class InvoiceData(BaseModel):
    invoice_number: Optional[str] = None
    vendor_name: Optional[str] = Field(None, description="Seller / issuer of the invoice")
    customer_name: Optional[str] = Field(None, description="Buyer / bill-to party")
    invoice_date: Optional[str] = Field(None, description="ISO format YYYY-MM-DD")
    due_date: Optional[str] = Field(None, description="ISO format YYYY-MM-DD")
    currency: Optional[str] = Field(None, description="ISO 4217 code, e.g. USD, INR, EUR")
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total: Optional[float] = Field(None, description="Grand total payable")
    line_items: list[LineItem] = Field(default_factory=list)
    summary: str = Field(
        description="2-3 sentence plain-English summary: who billed whom, for what, "
        "how much, when it is due, and anything unusual (late fees, discounts, missing fields)."
    )


EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract structured data from invoices. The text came from OCR or a "
            "CSV export, so it may contain noise. Use only information present in the "
            "text; leave a field null rather than guessing. Amounts are plain numbers "
            "without currency symbols or thousands separators. Dates must be YYYY-MM-DD.",
        ),
        ("human", "Source type: {source_type}\n\nInvoice text:\n{text}"),
    ]
)


def _gemini(model: str, max_retries: int, **kwargs) -> ChatGoogleGenerativeAI:
    # The timeout stops one slow request from stalling the whole upload.
    return ChatGoogleGenerativeAI(
        model=model, temperature=0, max_retries=max_retries,
        timeout=config.LLM_TIMEOUT_SECONDS, **kwargs,
    )


def _with_fallback(build):
    """Apply `build` to the primary and fallback models; use the fallback when the
    primary fails (free-tier models often return 503 'high demand' or 429 quota errors)."""
    has_fallback = bool(config.GEMINI_FALLBACK_MODEL) and config.GEMINI_FALLBACK_MODEL != config.GEMINI_MODEL
    # With a fallback available, don't retry the primary: a 429 on the free tier is
    # often the daily quota, and retrying it just waits before falling back anyway.
    thinking = {"thinking_level": config.GEMINI_THINKING_LEVEL} if config.GEMINI_THINKING_LEVEL else {}
    primary = build(_gemini(config.GEMINI_MODEL, 0 if has_fallback else 2, **thinking))
    chain = primary if not has_fallback else primary.with_fallbacks(
        [build(_gemini(config.GEMINI_FALLBACK_MODEL, 2))]
    )
    # When both models are overloaded at once, wait and try the whole primary -> fallback
    # chain again instead of failing the upload.
    if config.LLM_RETRY_ATTEMPTS <= 1:
        return chain
    return chain.with_retry(
        retry_if_exception_type=_is_overloaded,
        stop_after_attempt=config.LLM_RETRY_ATTEMPTS,
        exponential_jitter_params={"initial": config.LLM_RETRY_INITIAL_WAIT_SECONDS, "max": 60},
    )


def _is_overloaded(exc: BaseException) -> bool:
    """Retry only temporary server-side failures (5xx such as 503 'high demand').
    429 quota errors are not retried: the daily free-tier quota won't come back in seconds."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    overloaded = isinstance(exc, ServerError) or (isinstance(code, int) and 500 <= code < 600)
    if overloaded:
        log.warning("Gemini is overloaded (%s); waiting and retrying both models.", code or type(exc).__name__)
    return overloaded


@lru_cache
def chat_model():
    return _with_fallback(lambda m: m)


@lru_cache
def invoice_extractor():
    return _with_fallback(lambda m: m.with_structured_output(InvoiceData))


def extract_invoice(text: str, source_type: str) -> InvoiceData:
    chain = EXTRACTION_PROMPT | invoice_extractor()
    return chain.invoke(
        {"source_type": source_type, "text": text[: config.MAX_TEXT_CHARS]}
    )
