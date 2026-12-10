"""Insights maths on a small fake dataset (no AI calls, no real data)."""
from datetime import date

import pandas as pd
import pytest

from invoice_processor import config, database, insights
from invoice_processor.llm import InvoiceData, LineItem, guess_direction


def inv(id, direction, total, month_day, vendor="Vendor", customer="Navkar Garments",
        category=None, number=None, items=(), currency="INR", due=None):
    return {
        "id": id, "vendor_name": vendor, "customer_name": customer, "invoice_number": number,
        "invoice_date": month_day, "due_date": due, "currency": currency, "total": total,
        "direction": direction, "category": category, "created_at": "2026-12-01 10:00:00",
        "line_items": [
            {"description": d, "product": p, "quantity": q, "unit_price": None, "amount": a}
            for d, p, q, a in items
        ],
    }


ROWS = [
    # Purchases (money out)
    inv(1, "purchase", 30000, "2026-10-05", vendor="Shah Textiles", category="Raw materials", number="ST-1"),
    inv(2, "purchase", 32000, "2026-11-05", vendor="Shah Textiles", category="Raw materials", number="ST-2"),
    inv(3, "purchase", 31000, "2026-11-20", vendor="Shah Textiles", category="Raw materials", number="ST-3"),
    inv(4, "purchase", 95000, "2026-12-05", vendor="Shah Textiles", category="Raw materials", number="ST-4"),
    inv(5, "purchase", 20000, "2026-12-01", vendor="City Estates", category="Rent", number="R-12",
        due="2026-12-15"),
    inv(6, "purchase", 20000, "2026-12-01", vendor="City Estates", category="Rent", number="R-12"),
    inv(7, "purchase", 6000, "2026-12-03", vendor="AdWorks", category="Marketing & ads",
        items=[("Instagram ads – Kurta campaign", "Instagram Ads", None, 6000)]),
    # Sales (money in), Navkar is the seller
    inv(8, "sale", 50000, "2026-12-10", vendor="Navkar Garments", customer="Shop A",
        items=[("Cotton Kurta (M)", "Kurta", 50, 40000), ("Silk Scarf", "Scarf", 20, 10000)]),
    inv(9, "sale", 24000, "2026-11-10", vendor="Navkar Garments", customer="Shop B",
        items=[("Cotton Kurta (L)", "kurta", 20, 16000), ("Denim Jacket", "Denim Jacket", 4, 8000)]),
]
BUDGETS = [
    {"id": 1, "product": "Kurta", "month": "2026-12", "amount": 4000, "currency": "INR"},
    {"id": 2, "product": "Scarf", "month": "2026-12", "amount": 5000, "currency": None},
    {"id": 3, "product": "Denim Jacket", "month": "2026-11", "amount": 10000, "currency": "INR"},
]


@pytest.fixture
def data():
    return insights.frames(ROWS, BUDGETS)


def test_main_currency(data):
    assert insights.main_currency(data[0]) == "INR"


def test_spend_ignores_sales(data):
    inv_df, _, _ = data
    cats = insights.spend_by_category(inv_df, "INR").set_index("category")["total"]
    assert cats["Raw materials"] == 188000
    assert cats["Rent"] == 40000
    assert cats["Marketing & ads"] == 6000
    assert cats.sum() == 234000  # the 74,000 of sales is not spending


def test_monthly_trend(data):
    trend = insights.monthly_trend(data[0], "INR").set_index("month")
    assert list(trend.index) == ["2026-10", "2026-11", "2026-12"]
    assert trend.loc["2026-12", "total"] == 95000 + 40000 + 6000
    assert trend.loc["2026-11", "change"] == pytest.approx(63000 / 30000 - 1)


def test_unusual_bills(data):
    flagged = insights.unusual_bills(data[0])
    reasons = dict(zip(flagged["id"], flagged["reason"]))
    assert "duplicate" in reasons[5] and "duplicate" in reasons[6]
    assert "usual" in reasons[4]  # 95,000 vs a usual ~31,000
    assert 1 not in reasons and 7 not in reasons


def test_upcoming_dues(data):
    due = insights.upcoming_dues(data[0], today=date(2026, 12, 10))
    assert list(due["id"]) == [5]
    assert due.iloc[0]["days_left"] == 5


def test_sales_by_product_groups_names(data):
    _, items, _ = data
    sales = insights.sales_by_product(items, "INR").set_index("product")
    # "Kurta" and "kurta" are one product
    assert sales.loc["Kurta", "revenue"] == 56000
    assert sales.loc["Kurta", "units"] == 70
    assert sales.index[0] == "Kurta"
    assert sales["share"].sum() == pytest.approx(1.0)


def test_product_returns(data):
    _, items, bud = data
    roi = insights.product_returns(items, bud, "INR").set_index("product")
    # Kurta: revenue 56,000; marketing = 4,000 budget + 6,000 ad bill = 10,000
    assert roi.loc["Kurta", "marketing"] == 10000
    assert roi.loc["Kurta", "roi"] == pytest.approx((56000 - 10000) / 10000)
    assert roi.loc["Kurta", "per_unit"] == pytest.approx(5.6)
    # Scarf: 10,000 revenue on 5,000 budget (currency left blank = main currency)
    assert roi.loc["Scarf", "roi"] == pytest.approx(1.0)
    # Denim: 8,000 revenue on 10,000 budget -> loses money
    assert roi.loc["Denim Jacket", "roi"] == pytest.approx(-0.2)
    assert list(roi.index[:3]) == ["Kurta", "Scarf", "Denim Jacket"]


def test_product_returns_month_filter(data):
    _, items, bud = data
    dec = insights.product_returns(items, bud, "INR", start="2026-12", end="2026-12").set_index("product")
    assert "Denim Jacket" not in dec.index
    assert dec.loc["Kurta", "revenue"] == 40000


def test_snapshot_is_json_friendly(data):
    import json
    snap = insights.snapshot(data=data)
    json.dumps(snap)
    assert snap["sales_invoices"] == 2 and snap["purchase_bills"] == 7
    assert snap["marketing_returns"][0]["product"] == "Kurta"


def test_empty_database():
    snap = insights.snapshot(data=insights.frames([], []))
    assert snap["invoice_count"] == 0


def test_guess_direction(monkeypatch):
    monkeypatch.setattr(config, "MY_BUSINESS_NAME", "Navkar Garments")
    assert guess_direction("NAVKAR GARMENTS PVT. LTD.", "Shop A") == "sale"
    assert guess_direction("Shah Textiles", "Navkar Garments") == "purchase"
    assert guess_direction("Someone", "Else", "sale") == "sale"
    assert guess_direction(None, None) == "purchase"
    monkeypatch.setattr(config, "MY_BUSINESS_NAME", "")
    assert guess_direction("Navkar", "x", None) == "purchase"


def test_database_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "_engine", database._make_engine(f"sqlite:///{tmp_path / 't.db'}"))
    database.init_db()
    data = InvoiceData(
        vendor_name="Navkar Garments", customer_name="Shop A", invoice_date="2026-12-10",
        currency="INR", total=500, direction="sale", category=None, summary="s",
        line_items=[LineItem(description="Kurta (M)", product="Kurta", quantity=1, amount=500)],
    )
    iid = database.save_invoice("a.pdf", "pdf", "text", data)
    got = database.get_invoice(iid)
    assert got["direction"] == "sale" and got["line_items"][0]["product"] == "Kurta"
    assert database.stats()["sales_by_currency"][0]["total"] == 500
    assert database.stats()["totals_by_currency"] == []

    database.set_budget("Kurta", "2026-12", 100, "INR")
    database.set_budget("kurta", "2026-12", 300, "INR")  # replaces, not adds
    assert [b["amount"] for b in database.list_budgets()] == [300]
    with pytest.raises(ValueError):
        database.set_budget("Kurta", "Dec 2026", 1)

    assert database.set_direction(iid, "purchase")
    assert database.get_invoice(iid)["direction"] == "purchase"


def test_backfill_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "_engine", database._make_engine(f"sqlite:///{tmp_path / 'b.db'}"))
    database.init_db()
    # An invoice saved by the old app: no category, no product names, default 'purchase'.
    with database.connect() as conn:
        conn.execute(database.text(
            "INSERT INTO invoices (id, file_name, source_type, vendor_name, customer_name, total) "
            "VALUES (1, 'old.pdf', 'pdf', 'Navkar Garments', 'Shop A', 900)"))
        conn.execute(database.text(
            "INSERT INTO line_items (invoice_id, description, amount) VALUES (1, 'Kurta (M)', 900)"))
    todo = database.untagged_invoices()
    assert [t["id"] for t in todo] == [1] and todo[0]["line_items"] == ["Kurta (M)"]

    monkeypatch.setattr(config, "MY_BUSINESS_NAME", "Navkar Garments")
    direction = guess_direction(todo[0]["vendor_name"], todo[0]["customer_name"], todo[0]["direction"])
    database.update_tags(1, direction, None, ["Kurta"])
    got = database.get_invoice(1)
    assert got["direction"] == "sale" and got["line_items"][0]["product"] == "Kurta"
    assert database.untagged_invoices() == []  # done: not asked again


def test_business_name_per_user(tmp_path, monkeypatch):
    """One invoice, two users sharing the app: the seller sees a sale, the buyer a purchase."""
    from langchain_core.runnables import RunnableLambda

    from invoice_processor import llm, pipeline

    monkeypatch.setattr(database, "_engine", database._make_engine(f"sqlite:///{tmp_path / 'u.db'}"))
    database.init_db()
    monkeypatch.setattr(config, "MY_BUSINESS_NAME", "")
    prompts = []

    def fake_gemini(prompt):  # stands in for the AI: no guess about direction
        prompts.append(prompt.to_string())
        return InvoiceData(
            vendor_name="Navkar Garments (Sample Co.)", customer_name="Shree Boutique (Sample Co.)",
            currency="INR", total=74340, category="Inventory", summary="s",
            line_items=[LineItem(description="Cotton Kurta (S, Indigo)", product="Cotton Kurta",
                                 quantity=60, amount=51000)],
        )

    monkeypatch.setattr(llm, "invoice_extractor", lambda: RunnableLambda(fake_gemini))
    csv = b"vendor,customer,total\nNavkar Garments,Shree Boutique,74340\n"

    assert database.get_business_name("tg:1") is None
    database.set_business_name("tg:1", " Navkar Garments ")
    database.set_business_name("tg:2", "Shree Boutique")
    assert database.get_business_name("tg:1") == "Navkar Garments"

    seller = pipeline.process_invoice("inv.csv", csv, user_id="tg:1")
    buyer = pipeline.process_invoice("inv.csv", csv, user_id="tg:2")
    nobody = pipeline.process_invoice("inv.csv", csv, user_id="tg:3")
    assert (seller["direction"], seller["category"]) == ("sale", None)
    assert (buyer["direction"], buyer["category"]) == ("purchase", "Inventory")
    assert nobody["direction"] == "purchase"  # no name set anywhere: the safe default
    assert "Our business: Navkar Garments" in prompts[0]  # the AI is told whose side we're on

    # Setting the name after uploading re-tags that user's saved invoices, and only theirs.
    assert database.retag_directions("tg:3", "Navkar Garments") == 1
    assert database.get_invoice(nobody["id"])["direction"] == "sale"
    assert database.get_invoice(buyer["id"])["direction"] == "purchase"

    database.set_business_name("tg:1", "")  # clearing falls back to MY_BUSINESS_NAME
    assert database.get_business_name("tg:1") is None
