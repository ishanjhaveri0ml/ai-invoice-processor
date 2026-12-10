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

# One business name per user; the same SQL works on SQLite and Postgres.
USER_SETTINGS_TABLE = """CREATE TABLE IF NOT EXISTS user_settings (
    user_id       TEXT PRIMARY KEY,
    business_name TEXT
)"""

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
        direction      TEXT NOT NULL DEFAULT 'purchase',
        category       TEXT,
        created_at     TEXT NOT NULL DEFAULT (datetime('now'))
    )""",
    """CREATE TABLE IF NOT EXISTS line_items (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        invoice_id  INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
        description TEXT,
        product     TEXT,
        quantity    REAL,
        unit_price  REAL,
        amount      REAL
    )""",
    """CREATE TABLE IF NOT EXISTS marketing_budgets (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id  TEXT,
        product  TEXT NOT NULL,
        month    TEXT NOT NULL,
        amount   REAL NOT NULL,
        currency TEXT
    )""",
    USER_SETTINGS_TABLE,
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
        direction      TEXT NOT NULL DEFAULT 'purchase',
        category       TEXT,
        created_at     TIMESTAMP NOT NULL DEFAULT (now() AT TIME ZONE 'utc')
    )""",
    """CREATE TABLE IF NOT EXISTS line_items (
        id          SERIAL PRIMARY KEY,
        invoice_id  INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
        description TEXT,
        product     TEXT,
        quantity    DOUBLE PRECISION,
        unit_price  DOUBLE PRECISION,
        amount      DOUBLE PRECISION
    )""",
    """CREATE TABLE IF NOT EXISTS marketing_budgets (
        id       SERIAL PRIMARY KEY,
        user_id  TEXT,
        product  TEXT NOT NULL,
        month    TEXT NOT NULL,
        amount   DOUBLE PRECISION NOT NULL,
        currency TEXT
    )""",
    USER_SETTINGS_TABLE,
]

INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_invoices_vendor ON invoices(vendor_name)",
    "CREATE INDEX IF NOT EXISTS idx_invoices_date ON invoices(invoice_date)",
    "CREATE INDEX IF NOT EXISTS idx_invoices_user ON invoices(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_line_items_invoice ON line_items(invoice_id)",
    "CREATE INDEX IF NOT EXISTS idx_invoices_direction ON invoices(direction)",
    "CREATE INDEX IF NOT EXISTS idx_budgets_user_month ON marketing_budgets(user_id, month)",
]

SUMMARY_COLUMNS = (
    "id, file_name, source_type, invoice_number, vendor_name, customer_name, "
    "invoice_date, due_date, currency, subtotal, tax, total, summary, user_id, direction, "
    "category, created_at"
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
    # Databases created before insights lack the sale/purchase tag, category and product.
    if "direction" not in cols:
        conn.execute(text("ALTER TABLE invoices ADD COLUMN direction TEXT NOT NULL DEFAULT 'purchase'"))
    if "category" not in cols:
        conn.execute(text("ALTER TABLE invoices ADD COLUMN category TEXT"))
    if "product" not in {c["name"] for c in inspect(conn).get_columns("line_items")}:
        conn.execute(text("ALTER TABLE line_items ADD COLUMN product TEXT"))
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
                       summary, raw_text, user_id, direction, category)
                   VALUES (:file_name, :source_type, :invoice_number, :vendor_name,
                       :customer_name, :invoice_date, :due_date, :currency, :subtotal, :tax,
                       :total, :summary, :raw_text, :user_id, :direction, :category)
                   RETURNING id"""
            ),
            {
                "file_name": file_name, "source_type": source_type,
                "invoice_number": data.invoice_number, "vendor_name": data.vendor_name,
                "customer_name": data.customer_name, "invoice_date": data.invoice_date,
                "due_date": data.due_date, "currency": data.currency,
                "subtotal": data.subtotal, "tax": data.tax, "total": data.total,
                "summary": data.summary, "raw_text": raw_text, "user_id": user_id,
                "direction": data.direction or "purchase", "category": data.category,
            },
        ).scalar_one()
        if data.line_items:
            conn.execute(
                text(
                    "INSERT INTO line_items (invoice_id, description, product, quantity, unit_price, "
                    "amount) VALUES (:invoice_id, :description, :product, :quantity, "
                    ":unit_price, :amount)"
                ),
                [
                    {
                        "invoice_id": invoice_id, "description": li.description,
                        "product": li.product, "quantity": li.quantity, "unit_price": li.unit_price, "amount": li.amount,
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
                "SELECT description, product, quantity, unit_price, amount FROM line_items "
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
                "SELECT li.invoice_id, li.description, li.product, li.quantity, li.unit_price, li.amount "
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
    """Counts for all invoices; money totals split into spend (purchases) and sales."""
    params: dict = {}
    where = _owner_clause(user_id, params, "WHERE ")
    and_owner = _owner_clause(user_id, params, " AND ")

    def by_currency(conn, direction: str) -> list[dict]:
        # SUM is rounded in Python: Postgres has no ROUND(double precision, int).
        return _round([
            _clean(r)
            for r in conn.execute(
                text(
                    "SELECT COALESCE(currency, 'UNKNOWN') AS currency, COUNT(*) AS invoices, "
                    f"SUM(total) AS total FROM invoices WHERE direction = :dir{and_owner} "
                    "GROUP BY COALESCE(currency, 'UNKNOWN') "
                    "ORDER BY (SUM(total) IS NULL), SUM(total) DESC"
                ),
                {**params, "dir": direction},
            )
        ])

    def top_parties(conn, column: str, direction: str) -> list[dict]:
        return _round([
            _clean(r)
            for r in conn.execute(
                text(
                    f"SELECT {column}, currency, COUNT(*) AS invoices, SUM(total) AS total "
                    f"FROM invoices WHERE {column} IS NOT NULL AND direction = :dir{and_owner} "
                    f"GROUP BY {column}, currency "
                    "ORDER BY (SUM(total) IS NULL), SUM(total) DESC LIMIT 10"
                ),
                {**params, "dir": direction},
            )
        ])

    with connect() as conn:
        overall = _clean(
            conn.execute(
                text(
                    "SELECT COUNT(*) AS invoice_count, COUNT(DISTINCT vendor_name) AS vendor_count, "
                    "SUM(CASE WHEN direction = 'sale' THEN 1 ELSE 0 END) AS sales_count "
                    f"FROM invoices {where}"
                ),
                params,
            ).fetchone()
        )
        overall["sales_count"] = int(overall["sales_count"] or 0)
        return {
            **overall,
            "totals_by_currency": by_currency(conn, "purchase"),  # money spent
            "top_vendors": top_parties(conn, "vendor_name", "purchase"),
            "sales_by_currency": by_currency(conn, "sale"),  # money earned
            "top_customers": top_parties(conn, "customer_name", "sale"),
        }

def set_direction(invoice_id: int, direction: str, user_id: Optional[str] = None) -> bool:
    """Correct an invoice's sale/purchase tag."""
    if direction not in ("sale", "purchase"):
        raise ValueError("direction must be 'sale' or 'purchase'")
    params = {"id": invoice_id, "direction": direction}
    owner = _owner_clause(user_id, params, " AND ")
    with connect() as conn:
        return conn.execute(
            text(f"UPDATE invoices SET direction = :direction WHERE id = :id{owner}"), params
        ).rowcount > 0


def update_tags(invoice_id: int, direction: str, category: Optional[str],
                products: list[Optional[str]]) -> None:
    """Backfill: set tags on an old invoice; `products` follows its line items in id order."""
    with connect() as conn:
        conn.execute(
            text("UPDATE invoices SET direction = :d, category = :c WHERE id = :id"),
            {"d": direction, "c": category, "id": invoice_id},
        )
        ids = [r[0] for r in conn.execute(
            text("SELECT id FROM line_items WHERE invoice_id = :id ORDER BY id"), {"id": invoice_id}
        )]
        for li_id, product in zip(ids, products):
            conn.execute(text("UPDATE line_items SET product = :p WHERE id = :id"),
                         {"p": product, "id": li_id})


def untagged_invoices(limit: Optional[int] = None) -> list[dict]:
    """Invoices saved before insights existed, oldest first: a purchase without a category,
    or any invoice with a line item that has no product name yet."""
    sql = (
        "SELECT i.id, i.raw_text, i.vendor_name, i.customer_name, i.direction, i.category "
        "FROM invoices i WHERE (i.category IS NULL AND i.direction = 'purchase') OR EXISTS "
        "(SELECT 1 FROM line_items li WHERE li.invoice_id = i.id AND li.product IS NULL) "
        "ORDER BY i.id" + (" LIMIT :n" if limit else "")
    )
    with connect() as conn:
        rows = conn.execute(text(sql), {"n": limit}).fetchall()
        result = [_clean(r) for r in rows]
        for inv in result:
            inv["line_items"] = [r[0] for r in conn.execute(
                text("SELECT description FROM line_items WHERE invoice_id = :id ORDER BY id"),
                {"id": inv["id"]},
            )]
    return result


# ---- Marketing budgets ----------------------------------------------------------------

def set_budget(product: str, month: str, amount: float, currency: Optional[str] = None,
               user_id: Optional[str] = None) -> None:
    """Set (replace) the marketing budget for one product in one month ('YYYY-MM')."""
    product = product.strip()
    if not product:
        raise ValueError("product is required")
    datetime.strptime(month, "%Y-%m")  # raises ValueError on a bad month
    params = {"p": product, "m": month, "a": float(amount), "c": currency, "uid": user_id}
    owner = "user_id IS NULL" if user_id is None else "user_id = :uid"
    with connect() as conn:
        conn.execute(
            text("DELETE FROM marketing_budgets WHERE LOWER(product) = LOWER(:p) "
                 f"AND month = :m AND {owner}"),
            params,
        )
        conn.execute(
            text("INSERT INTO marketing_budgets (user_id, product, month, amount, currency) "
                 "VALUES (:uid, :p, :m, :a, :c)"),
            params,
        )


def list_budgets(user_id: Optional[str] = None) -> list[dict]:
    params: dict = {}
    where = _owner_clause(user_id, params, "WHERE ")
    with connect() as conn:
        rows = conn.execute(
            text("SELECT id, product, month, amount, currency FROM marketing_budgets "
                 f"{where} ORDER BY month DESC, product"),
            params,
        ).fetchall()
    return [_clean(r) for r in rows]


def delete_budget(budget_id: int, user_id: Optional[str] = None) -> bool:
    params = {"id": budget_id}
    owner = _owner_clause(user_id, params, " AND ")
    with connect() as conn:
        return conn.execute(
            text(f"DELETE FROM marketing_budgets WHERE id = :id{owner}"), params
        ).rowcount > 0


# ---- Per-user business name -----------------------------------------------------------
# Each user (e.g. each Telegram account) can store the business name printed on their
# invoices, so two businesses sharing one bot both get correct sale/purchase tags.
# Users without one fall back to MY_BUSINESS_NAME from .env.

def get_business_name(user_id: Optional[str]) -> Optional[str]:
    """The user's own business name, or None if they haven't set one."""
    if user_id is None:
        return None
    with connect() as conn:
        name = conn.execute(
            text("SELECT business_name FROM user_settings WHERE user_id = :uid"), {"uid": user_id}
        ).scalar_one_or_none()
    return name or None


def set_business_name(user_id: str, name: Optional[str]) -> None:
    """Save the user's business name; an empty name clears it (back to MY_BUSINESS_NAME)."""
    name = (name or "").strip()
    with connect() as conn:
        conn.execute(text("DELETE FROM user_settings WHERE user_id = :uid"), {"uid": user_id})
        if name:
            conn.execute(
                text("INSERT INTO user_settings (user_id, business_name) VALUES (:uid, :name)"),
                {"uid": user_id, "name": name},
            )


def retag_directions(user_id: str, business: Optional[str]) -> int:
    """Re-check sale/purchase on the user's saved invoices against `business` (no AI).
    Only invoices whose vendor or customer matches the name change. Returns how many changed."""
    from .llm import guess_direction

    with connect() as conn:
        rows = conn.execute(
            text("SELECT id, vendor_name, customer_name, direction FROM invoices WHERE user_id = :uid"),
            {"uid": user_id},
        ).fetchall()
        changed = 0
        for r in rows:
            new = guess_direction(r.vendor_name, r.customer_name, r.direction, business=business)
            if new != r.direction:
                conn.execute(text("UPDATE invoices SET direction = :d WHERE id = :id"),
                             {"d": new, "id": r.id})
                changed += 1
    return changed
