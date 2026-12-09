"""End-to-end: file bytes -> text -> structured data + summary -> database."""
from typing import Optional

from . import database
from .llm import extract_invoice
from .text_extraction import extract_text


def process_invoice(file_name: str, data: bytes, user_id: Optional[str] = None) -> dict:
    kind, text = extract_text(file_name, data)
    invoice = extract_invoice(text, kind)
    invoice_id = database.save_invoice(file_name, kind, text, invoice, user_id=user_id)
    return database.get_invoice(invoice_id)
