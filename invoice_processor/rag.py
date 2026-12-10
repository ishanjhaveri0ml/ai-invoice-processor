"""Retrieval-Augmented Generation over stored invoices for financial insights.

Each invoice becomes one document (header fields + summary + line items). Questions
retrieve the most relevant invoices by embedding similarity, plus aggregate stats from
SQL, and Gemini answers using only that context.
"""
import json
import threading
from typing import Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from . import config, database, insights
from .llm import chat_model

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a financial analyst answering questions about a company's invoices. "
            "Invoices are either 'purchase' bills the company pays (spending) or 'sale' "
            "invoices it issues to customers (revenue). Use only the context below. Cite "
            "invoices by their id and vendor. Do not add amounts in different currencies "
            "together. If the context does not contain the answer, say so.\n\n"
            "Aggregate statistics across ALL stored invoices ('totals_by_currency' is "
            "spending, 'sales_by_currency' is revenue):\n{stats}\n\n"
            "Business insights computed from ALL invoices (spend by category, sales by "
            "product, marketing return per product where roi = (sales - marketing) / "
            "marketing):\n{insights}\n\n"
            "Most relevant invoices:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def invoice_to_document(inv: dict) -> Document:
    lines = [
        f"Invoice id {inv['id']} ({inv['file_name']}) - "
        f"{'SALE (money in)' if inv.get('direction') == 'sale' else 'PURCHASE (money out)'}"
        f"{', category ' + inv['category'] if inv.get('category') else ''}",
        f"Number: {inv['invoice_number']}",
        f"Vendor: {inv['vendor_name']}  Customer: {inv['customer_name']}",
        f"Date: {inv['invoice_date']}  Due: {inv['due_date']}",
        f"Subtotal: {inv['subtotal']}  Tax: {inv['tax']}  Total: {inv['total']} {inv['currency'] or ''}",
        f"Summary: {inv['summary']}",
    ]
    if inv["line_items"]:
        lines.append("Line items:")
        lines += [
            f"  - {li['description']} [product: {li.get('product') or '-'}]: qty {li['quantity']} x {li['unit_price']} = {li['amount']}"
            for li in inv["line_items"]
        ]
    return Document(
        page_content="\n".join(lines),
        metadata={"invoice_id": inv["id"], "user_id": inv.get("user_id")},
    )


class InvoiceRAG:
    """Keeps an in-memory vector index in sync with the SQLite table."""

    def __init__(self):
        self._store: Optional[InMemoryVectorStore] = None
        self._indexed_ids: set[int] = set()
        # The Telegram bot and Flask can call ask() from several threads at once.
        self._lock = threading.Lock()

    def _sync(self) -> set[int]:
        """Index any new invoices; return the ids of all stored invoices."""
        invoices = database.all_invoices_with_items()
        current_ids = {inv["id"] for inv in invoices}
        if self._store is None or not self._indexed_ids <= current_ids:
            # First run, or invoices were deleted: rebuild from scratch.
            self._store = InMemoryVectorStore(
                GoogleGenerativeAIEmbeddings(model=config.GEMINI_EMBEDDING_MODEL)
            )
            self._indexed_ids = set()
        new = [inv for inv in invoices if inv["id"] not in self._indexed_ids]
        if new:
            self._store.add_documents(
                [invoice_to_document(inv) for inv in new],
                ids=[str(inv["id"]) for inv in new],
            )
            self._indexed_ids |= {inv["id"] for inv in new}
        return current_ids

    def ask(self, question: str, k: int = 6, user_id: Optional[str] = None) -> dict:
        """Answer from all invoices, or only from user_id's invoices when given."""
        with self._lock:
            stored = self._sync()
        if not stored:
            return {"answer": "No invoices have been processed yet.", "sources": []}
        user_stats = database.stats(user_id)
        if user_stats["invoice_count"] == 0:
            return {"answer": "No invoices have been processed yet.", "sources": []}
        owner_filter = None
        if user_id is not None:
            owner_filter = lambda d: d.metadata.get("user_id") == user_id  # noqa: E731
        with self._lock:
            docs = self._store.similarity_search(question, k=k, filter=owner_filter)
        chain = RAG_PROMPT | chat_model()
        result = chain.invoke(
            {
                "question": question,
                "stats": json.dumps(user_stats, indent=2),
                "insights": json.dumps(insights.snapshot(user_id), default=str),
                "context": "\n\n".join(d.page_content for d in docs),
            }
        )
        return {
            "answer": str(result.text),
            "sources": [d.metadata["invoice_id"] for d in docs],
        }


_rag: Optional[InvoiceRAG] = None


def get_rag() -> InvoiceRAG:
    global _rag
    if _rag is None:
        _rag = InvoiceRAG()
    return _rag
