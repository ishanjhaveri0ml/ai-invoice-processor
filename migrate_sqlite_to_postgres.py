"""One-off copy of the local SQLite invoices into the Postgres database in DATABASE_URL.

Usage:  python migrate_sqlite_to_postgres.py [path/to/invoices.db]
Ids are kept. Invoices whose id already exists in Postgres are skipped, so the script is
safe to re-run.
"""
import sqlite3
import sys

from sqlalchemy import text

from invoice_processor import config, database

INVOICE_COLS = [
    "id", "file_name", "source_type", "invoice_number", "vendor_name", "customer_name",
    "invoice_date", "due_date", "currency", "subtotal", "tax", "total", "summary",
    "raw_text", "user_id", "created_at",
]
ITEM_COLS = ["invoice_id", "description", "quantity", "unit_price", "amount"]


def main() -> None:
    sqlite_path = sys.argv[1] if len(sys.argv) > 1 else config.DB_PATH
    if database.backend() != "postgresql":
        raise SystemExit("Set DATABASE_URL to your Neon Postgres connection string first.")

    src = sqlite3.connect(sqlite_path)
    src.row_factory = sqlite3.Row
    src_cols = {r["name"] for r in src.execute("PRAGMA table_info(invoices)")}
    cols = [c for c in INVOICE_COLS if c in src_cols]
    invoices = [dict(r) for r in src.execute(f"SELECT {', '.join(cols)} FROM invoices ORDER BY id")]
    items = [dict(r) for r in src.execute(f"SELECT {', '.join(ITEM_COLS)} FROM line_items ORDER BY id")]
    src.close()

    database.init_db()
    with database.connect() as conn:
        existing = {r[0] for r in conn.execute(text("SELECT id FROM invoices"))}
        new = [inv for inv in invoices if inv["id"] not in existing]
        new_ids = {inv["id"] for inv in new}
        if new:
            conn.execute(
                text(
                    f"INSERT INTO invoices ({', '.join(cols)}) "
                    f"VALUES ({', '.join(':' + c for c in cols)})"
                ),
                new,
            )
        new_items = [it for it in items if it["invoice_id"] in new_ids]
        if new_items:
            conn.execute(
                text(
                    f"INSERT INTO line_items ({', '.join(ITEM_COLS)}) "
                    f"VALUES ({', '.join(':' + c for c in ITEM_COLS)})"
                ),
                new_items,
            )
        # Explicit ids don't advance SERIAL sequences; move them past the copied rows.
        for table in ("invoices", "line_items"):
            conn.execute(
                text(
                    f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                    f"COALESCE((SELECT MAX(id) FROM {table}), 0) + 1, false)"
                )
            )
    print(
        f"Copied {len(new)} invoices and {len(new_items)} line items "
        f"({len(invoices) - len(new)} already present)."
    )


if __name__ == "__main__":
    main()
