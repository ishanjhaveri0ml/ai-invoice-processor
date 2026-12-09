"""Invoice storage on Postgres (e.g. Neon free tier) or local SQLite.

The backend comes from config.DATABASE_URL: a Postgres URL uses Postgres, otherwise the
SQLite file at INVOICE_DB_PATH is used. Every query function takes an optional user_id:
None means all invoices (admin view used by the Streamlit UI and Flask API), a value
limits the query to that owner's invoices (used by the Telegram bot).
"""
import logging
from contextlib import contextmanager
from datetime import date, datetime
from typing import Optional

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Connection, Engine

from . import config
from .llm import InvoiceData

log = logging.getLogger(__name__)

SQLITE_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS invoices (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        file_name      TEXT NOT NULL,
        source_type    TEXT NOT NULL,
        invoice_number TEXT,
        vendor_name    TEXT,
        customer_name  TEXT,
        invoice_date   TEXT,
        due_date       TEXT,
        currency       TEXT,
        subtotal       REAL,
        tax            REAL,
        total          REAL,
        summary        TEXT,
        raw_text       TEXT,
        user_id        TEXT,
        created_at     TEXT NOT NULL DEFAULT (datetime('now'))
    )""",
    """CREATE TABLE IF NOT EXISTS line_items (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        invoice_id  INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
        description TEXT,
        quantity    REAL,
        unit_price  REAL,
        amount      REAL
    )""",
]

POSTGRES_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS invoices (
        id             SERIAL PRIMARY KEY,
        file_name      TEXT NOT NULL,
        source_type    TEXT NOT NULL,
        invoice_number TEXT,
        vendor_name    TEXT,
        customer_name  TEXT,
        invoice_date   TEXT,
        due_date       TEXT,
        currency       TEXT,
        subtotal       DOUBLE PRECISION,
        tax            DOUBLE PRECISION,
        total          DOUBLE PRECISION,
        summary        TEXT,
        raw_text       TEXT,
        user_id        TEXT,
        created_at     TIMESTAMP NOT NULL DEFAULT (now() AT TIME ZONE 'utc')
    )""",
    """CREATE TABLE IF NOT EXISTS line_items (
        id          SERIAL PRIMARY KEY,
        invoice_id  INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
        description TEXT,
        quantity    DOUBLE PRECISION,
        unit_price  DOUBLE PRECISION,
        amount      DOUBLE PRECISION
    )""",
]

INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_invoices_vendor ON invoices(vendor_name)",
    "CREATE INDEX IF NOT EXISTS idx_invoices_date ON invoices(invoice_date)",
    "CREATE INDEX IF NOT EXISTS idx_invoices_user ON invoices(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_line_items_invoice ON line_items(invoice_id)",
]

SUMMARY_COLUMNS = (
    "id, file_name, source_type, invoice_number, vendor_name, customer_name, "
    "invoice_date, due_date, currency, subtotal, tax, total, summary, user_id, created_at"
)

_engine: Optional[Engine] = None


def _make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        engine = create_engine(url)

        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _record):
            dbapi_conn.execute("PRAGMA foreign_keys = ON")

        return engine
    # Neon autosuspends and drops idle connections: check before use, recycle often.
    return create_engine(url, pool_pre_ping=True, pool_recycle=300, pool_size=5, max_overflow=5)


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = _make_engine(config.DATABASE_URL)
    return _engine


def backend() -> str:
    """'postgresql' or 'sqlite'."""
    return get_engine().dialect.name


@contextmanager
def connect():
    """A connection inside a transaction (committed on success, rolled back on error)."""
    with get_engine().begin() as conn:
        yield conn


def _create_schema(conn: Connection) -> None:
    is_pg = conn.dialect.name == "postgresql"
    for stmt in POSTGRES_SCHEMA if is_pg else SQLITE_SCHEMA:
        conn.execute(text(stmt))
    # Databases created before per-user support lack the user_id column.
    cols = {c["name"] for c in inspect(conn).get_columns("invoices")}
    if "user_id" not in cols:
        conn.execute(text("ALTER TABLE invoices ADD COLUMN user_id TEXT"))
    for stmt in INDEXES:
        conn.execute(text(stmt))


def init_db() -> None:
    """Create tables. With DB_FALLBACK_TO_SQLITE, switch to SQLite if Postgres is unreachable."""
    global _engine
    try:
        with connect() as conn:
            _create_schema(conn)
    except Exception as e:
        if not config.DB_FALLBACK_TO_SQLITE or backend() == "sqlite":
            raise
        log.warning(
            "Could not reach DATABASE_URL (%s). FALLING BACK TO LOCAL SQLITE at %s. "
            "Invoices saved now will NOT be in your hosted database.",
            type(e).__name__, config.DB_PATH,
        )
        _engine.dispose()
        _engine = _make_engine(config.SQLITE_URL)
        with connect() as conn:
            _create_schema(conn)
    log.info("Invoice database: %s", backend())


def _clean(row) -> dict:
    """Row -> dict with dates as strings, so both backends return the same shape."""
    d = dict(row._mapping)
    for k, v in d.items():
        if isinstance(v, datetime):
            d[k] = v.isoformat(sep=" ", timespec="seconds")
        elif isinstance(v, date):
            d[k] = v.isoformat()
    return d


def _owner_clause(user_id: Optional[str], params: dict, prefix: str = "") -> str:
    if user_id is None:
        return ""
    params["uid"] = user_id
    return f"{prefix}user_id = :uid"


def save_invoice(
    file_name: str, source_type: str, raw_text: str, data: InvoiceData,
    user_id: Optional[str] = None,
) -> int:
    with connect() as conn:
        invoice_id = conn.execute(
            text(
                """INSERT INTO invoices (file_name, source_type, invoice_number, vendor_name,
                       customer_name, invoice_date, due_date, currency, subtotal, tax, total,
                       summary, raw_text, user_id)
                   VALUES (:file_name, :source_type, :invoice_number, :vendor_name,
                       :customer_name, :invoice_date, :due_date, :currency, :subtotal, :tax,
                       :total, :summary, :raw_text, :user_id)
                   RETURNING id"""
            ),
            {
                "file_name": file_name, "source_type": source_type,
                "invoice_number": data.invoice_number, "vendor_name": data.vendor_name,
                "customer_name": data.customer_name, "invoice_date": data.invoice_date,
                "due_date": data.due_date, "currency": data.currency,
                "subtotal": data.subtotal, "tax": data.tax, "total": data.total,
                "summary": data.summary, "raw_text": raw_text, "user_id": user_id,
            },
        ).scalar_one()
        if data.line_items:
            conn.execute(
                text(
                    "INSERT INTO line_items (invoice_id, description, quantity, unit_price, amount) "
                    "VALUES (:invoice_id, :description, :quantity, :unit_price, :amount)"
                ),
                [
                    {
                        "invoice_id": invoice_id, "description": li.description,
                        "quantity": li.quantity, "unit_price": li.unit_price, "amount": li.amount,
                    }
                    for li in data.line_items
                ],
            )
        return invoice_id


def list_invoices(
    vendor: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    user_id: Optional[str] = None,
) -> list[dict]:
    clauses, params = [], {"limit": limit, "offset": offset}
    if vendor:
        clauses.append("LOWER(vendor_name) LIKE LOWER(:vendor)")
        params["vendor"] = f"%{vendor}%"
    if date_from:
        clauses.append("invoice_date >= :date_from")
        params["date_from"] = date_from
    if date_to:
        clauses.append("invoice_date <= :date_to")
        params["date_to"] = date_to
    if user_id is not None:
        clauses.append(_owner_clause(user_id, params))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with connect() as conn:
        rows = conn.execute(
            text(
                f"SELECT {SUMMARY_COLUMNS} FROM invoices {where} "
                # NULL dates last on both backends.
                "ORDER BY (invoice_date IS NULL), invoice_date DESC, id DESC "
                "LIMIT :limit OFFSET :offset"
            ),
            params,
        ).fetchall()
    return [_clean(r) for r in rows]


def get_invoice(
    invoice_id: int, include_raw_text: bool = False, user_id: Optional[str] = None
) -> Optional[dict]:
    cols = SUMMARY_COLUMNS + (", raw_text" if include_raw_text else "")
    params = {"id": invoice_id}
    owner = _owner_clause(user_id, params, " AND ")
    with connect() as conn:
        row = conn.execute(
            text(f"SELECT {cols} FROM invoices WHERE id = :id{owner}"), params
        ).fetchone()
        if row is None:
            return None
        items = conn.execute(
            text(
                "SELECT description, quantity, unit_price, amount FROM line_items "
                "WHERE invoice_id = :id ORDER BY id"
            ),
            {"id": invoice_id},
        ).fetchall()
    invoice = _clean(row)
    invoice["line_items"] = [_clean(i) for i in items]
    return invoice


def delete_invoice(invoice_id: int, user_id: Optional[str] = None) -> bool:
    params = {"id": invoice_id}
    owner = _owner_clause(user_id, params, " AND ")
    with connect() as conn:
        return conn.execute(
            text(f"DELETE FROM invoices WHERE id = :id{owner}"), params
        ).rowcount > 0


def all_invoices_with_items(user_id: Optional[str] = None) -> list[dict]:
    """Every invoice with its line items, fetched in two queries."""
    params: dict = {}
    owner = _owner_clause(user_id, params, "WHERE ")
    with connect() as conn:
        invoices = [
            _clean(r)
            for r in conn.execute(
                text(f"SELECT {SUMMARY_COLUMNS} FROM invoices {owner} ORDER BY id"), params
            )
        ]
        items_owner = _owner_clause(user_id, params, "WHERE i.")
        items = conn.execute(
            text(
                "SELECT li.invoice_id, li.description, li.quantity, li.unit_price, li.amount "
                f"FROM line_items li JOIN invoices i ON i.id = li.invoice_id {items_owner} "
                "ORDER BY li.id"
            ),
            params,
        ).fetchall()
    by_invoice: dict[int, list[dict]] = {}
    for it in items:
        d = _clean(it)
        by_invoice.setdefault(d.pop("invoice_id"), []).append(d)
    for inv in invoices:
        inv["line_items"] = by_invoice.get(inv["id"], [])
    return invoices


def count_invoices_since(since: datetime) -> int:
    """Invoices processed at or after `since` (naive UTC, matching how created_at is stored)."""
    with connect() as conn:
        # SQLite stores created_at as 'YYYY-MM-DD HH:MM:SS' text, so compare as text there.
        value = since if conn.dialect.name == "postgresql" else since.strftime("%Y-%m-%d %H:%M:%S")
        return conn.execute(
            text("SELECT COUNT(*) FROM invoices WHERE created_at >= :since"), {"since": value}
        ).scalar_one()


def _round(rows: list[dict]) -> list[dict]:
    for r in rows:
        if r.get("total") is not None:
            r["total"] = round(float(r["total"]), 2)
    return rows


def stats(user_id: Optional[str] = None) -> dict:
    params: dict = {}
    where = _owner_clause(user_id, params, "WHERE ")
    and_owner = _owner_clause(user_id, params, " AND ")
    with connect() as conn:
        overall = _clean(
            conn.execute(
                text(
                    "SELECT COUNT(*) AS invoice_count, COUNT(DISTINCT vendor_name) AS vendor_count "
                    f"FROM invoices {where}"
                ),
                params,
            ).fetchone()
        )
        # SUM is rounded in Python: Postgres has no ROUND(double precision, int).
        by_currency = _round([
            _clean(r)
            for r in conn.execute(
                text(
                    "SELECT COALESCE(currency, 'UNKNOWN') AS currency, COUNT(*) AS invoices, "
                    f"SUM(total) AS total FROM invoices {where} "
                    "GROUP BY COALESCE(currency, 'UNKNOWN') "
                    "ORDER BY (SUM(total) IS NULL), SUM(total) DESC"
                ),
                params,
            )
        ])
        top_vendors = _round([
            _clean(r)
            for r in conn.execute(
                text(
                    "SELECT vendor_name, currency, COUNT(*) AS invoices, SUM(total) AS total "
                    f"FROM invoices WHERE vendor_name IS NOT NULL{and_owner} "
                    "GROUP BY vendor_name, currency "
                    "ORDER BY (SUM(total) IS NULL), SUM(total) DESC LIMIT 10"
                ),
                params,
            )
        ])
    return {**overall, "totals_by_currency": by_currency, "top_vendors": top_vendors}
