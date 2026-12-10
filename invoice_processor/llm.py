"""LangChain + Google Gemini: structured invoice extraction and summarization."""
import logging
from functools import lru_cache
from typing import Literal, Optional

from google.genai.errors import ServerError
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from . import config

log = logging.getLogger(__name__)

# Spending categories for purchase bills. Keep in sync with insights charts.
CATEGORIES = (
    "Raw materials", "Inventory", "Marketing & ads", "Rent", "Utilities", "Salaries",
    "Travel", "Software", "Logistics", "Professional services", "Taxes & fees", "Other",
)
Category = Literal[CATEGORIES]  # type: ignore[valid-type]


class LineItem(BaseModel):
    description: str = Field(description="What was billed")
    product: Optional[str] = Field(
        None,
        description="Short normalised product or service name without size, colour, SKU or "
        "batch details, so the same product always gets the same name "
        "(e.g. 'Cotton T-Shirt (M, Blue) SKU-112' -> 'Cotton T-Shirt').",
    )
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
    direction: Optional[Literal["sale", "purchase"]] = Field(
        None,
        description="'sale' if OUR business is the seller/issuer (money coming in), "
        "'purchase' if OUR business is the buyer (a bill we pay). Null if unclear.",
    )
    category: Optional[Category] = Field(
        None, description="Main spending category of the invoice (what the money is for)."
    )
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
        ("human", "Our business: {business_name}\nSource type: {source_type}\n\n"
                  "Invoice text:\n{text}"),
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


def _norm(name: Optional[str]) -> str:
    return "".join(ch for ch in (name or "").lower() if ch.isalnum())


def _same_business(name: Optional[str], business: str) -> bool:
    """'Navkar Garments Pvt. Ltd.' matches 'Navkar Garments' (letters and digits only)."""
    n, b = _norm(name), _norm(business)
    return len(n) >= 3 and len(b) >= 3 and (b in n or n in b)


def guess_direction(
    vendor_name: Optional[str], customer_name: Optional[str], model_guess: Optional[str] = None,
    business: Optional[str] = None,
) -> str:
    """A name match on `business` (default MY_BUSINESS_NAME) wins; else the model's guess;
    else 'purchase'."""
    if business is None:
        business = config.MY_BUSINESS_NAME
    if _same_business(vendor_name, business):
        return "sale"
    if _same_business(customer_name, business):
        return "purchase"
    return model_guess or "purchase"


def extract_invoice(text: str, source_type: str, business: Optional[str] = None) -> InvoiceData:
    """`business` is the uploader's own business name; None uses MY_BUSINESS_NAME."""
    if business is None:
        business = config.MY_BUSINESS_NAME
    chain = EXTRACTION_PROMPT | invoice_extractor()
    data = chain.invoke({
        "source_type": source_type, "text": text[: config.MAX_TEXT_CHARS],
        "business_name": business or "unknown (treat invoices as purchases)",
    })
    data.direction = guess_direction(data.vendor_name, data.customer_name, data.direction,
                                     business=business)
    if data.direction == "sale":
        data.category = None  # categories describe spending only
    elif not data.category:
        data.category = "Other"
    for li in data.line_items:
        li.product = (li.product or li.description or "").strip() or None
    return data
