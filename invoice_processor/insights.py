"""Business insights from stored invoices: spending, sales per product and marketing returns.

Everything here is plain pandas maths on the database, with no AI calls, except
`ai_tips()`, which makes one Gemini call and caches the answer per user per day.
Money is never added across currencies: each function works in one currency.
"""
import json
import logging
from datetime import date, timedelta
from typing import Optional

import pandas as pd

from . import database

log = logging.getLogger(__name__)

MARKETING = "Marketing & ads"


# --------------------------------------------------------------------------- loading

def load(user_id: Optional[str] = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(invoices, line items, budgets) as DataFrames, with a 'month' column ('YYYY-MM')."""
    rows = database.all_invoices_with_items(user_id)
    return frames(rows, database.list_budgets(user_id))


def frames(rows: list[dict], budgets: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the DataFrames from plain rows (split out so tests need no database)."""
    inv_cols = ["id", "vendor_name", "customer_name", "invoice_number", "invoice_date",
                "due_date", "currency", "total", "direction", "category", "created_at"]
    inv = pd.DataFrame([{k: r.get(k) for k in inv_cols} for r in rows], columns=inv_cols)
    items = pd.DataFrame(
        [{**li, "invoice_id": r["id"]} for r in rows for li in r.get("line_items", [])],
        columns=["invoice_id", "description", "product", "quantity", "unit_price", "amount"],
    )
    bud = pd.DataFrame(budgets, columns=["id", "product", "month", "amount", "currency"])

    inv["direction"] = inv["direction"].fillna("purchase")
    inv["category"] = inv["category"].fillna("Uncategorised")
    inv["total"] = pd.to_numeric(inv["total"], errors="coerce")
    inv["currency"] = inv["currency"].fillna("—")
    when = pd.to_datetime(inv["invoice_date"], errors="coerce").fillna(
        pd.to_datetime(inv["created_at"], errors="coerce")
    )
    inv["date"] = when
    inv["month"] = when.dt.strftime("%Y-%m")

    for col in ("quantity", "unit_price", "amount"):
        items[col] = pd.to_numeric(items[col], errors="coerce")
    # A line without an amount but with qty x price still counts.
    items["amount"] = items["amount"].fillna(items["quantity"] * items["unit_price"])
    items["product"] = items["product"].fillna(items["description"]).fillna("Unnamed").str.strip()
    items["key"] = items["product"].str.lower()
    items = items.merge(
        inv[["id", "direction", "category", "currency", "month"]],
        left_on="invoice_id", right_on="id", how="left",
    ).drop(columns="id")

    bud["amount"] = pd.to_numeric(bud["amount"], errors="coerce")
    bud["product"] = bud["product"].astype(str).str.strip()
    bud["key"] = bud["product"].str.lower()
    return inv, items, bud


def main_currency(inv: pd.DataFrame) -> Optional[str]:
    """The currency most invoices use; headline numbers are shown in it."""
    known = inv[inv["currency"] != "—"]["currency"]
    if known.empty:
        return None if inv.empty else "—"
    return known.value_counts().idxmax()


def months_between(inv: pd.DataFrame, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    """Invoices whose month is within [start, end] ('YYYY-MM'); None means open-ended."""
    out = inv
    if start:
        out = out[out["month"] >= start]
    if end:
        out = out[out["month"] <= end]
    return out


# --------------------------------------------------------------------------- spending

def _spend(inv: pd.DataFrame, currency: str) -> pd.DataFrame:
    return inv[(inv["direction"] == "purchase") & (inv["currency"] == currency)]


def spend_by_category(inv: pd.DataFrame, currency: str) -> pd.DataFrame:
    """category, total, invoices, share (0-1), biggest first."""
    df = _spend(inv, currency).dropna(subset=["total"])
    out = (df.groupby("category", as_index=False)
             .agg(total=("total", "sum"), invoices=("id", "count"))
             .sort_values("total", ascending=False, ignore_index=True))
    grand = out["total"].sum()
    out["share"] = out["total"] / grand if grand else 0.0
    return out


def monthly_trend(inv: pd.DataFrame, currency: str, direction: str = "purchase") -> pd.DataFrame:
    """month, total, change (fraction vs previous month; NaN for the first month)."""
    df = inv[(inv["direction"] == direction) & (inv["currency"] == currency)]
    out = (df.dropna(subset=["month", "total"])
             .groupby("month", as_index=False)["total"].sum()
             .sort_values("month", ignore_index=True))
    out["change"] = out["total"].pct_change()
    return out


def category_changes(inv: pd.DataFrame, currency: str) -> pd.DataFrame:
    """Spend per category in the latest month vs the month before: category, previous,
    latest, change (fraction). Only categories present in either month."""
    df = _spend(inv, currency).dropna(subset=["month", "total"])
    months = sorted(df["month"].unique())
    if len(months) < 2:
        return pd.DataFrame(columns=["category", "previous", "latest", "change"])
    prev_m, last_m = months[-2], months[-1]
    pivot = (df[df["month"].isin([prev_m, last_m])]
             .pivot_table(index="category", columns="month", values="total", aggfunc="sum")
             .reindex(columns=[prev_m, last_m])
             .fillna(0.0))
    out = pivot.reset_index().rename(columns={prev_m: "previous", last_m: "latest"})
    out.columns.name = None
    out["change"] = (out["latest"] - out["previous"]) / out["previous"].where(out["previous"] != 0)
    out.attrs["months"] = (prev_m, last_m)
    return out.sort_values("latest", ascending=False, ignore_index=True)


def unusual_bills(inv: pd.DataFrame, factor: float = 2.0) -> pd.DataFrame:
    """Bills worth a second look: possible duplicates (same vendor + invoice number, or same
    vendor + date + total) and bills over `factor` x that vendor's usual (median) amount.
    Columns: id, vendor_name, invoice_number, invoice_date, currency, total, reason."""
    df = inv[inv["direction"] == "purchase"].copy()
    found: list[dict] = []
    cols = ["id", "vendor_name", "invoice_number", "invoice_date", "currency", "total"]

    def add(rows: pd.DataFrame, reason: str) -> None:
        for r in rows[cols].to_dict("records"):
            found.append({**r, "reason": reason})

    df["vend"] = df["vendor_name"].fillna("").str.lower().str.strip()
    df["no"] = df["invoice_number"].fillna("").astype(str).str.lower().str.strip()
    known = df[df["vend"] != ""]

    numbered = known[known["no"] != ""]
    dup_no = numbered[numbered.duplicated(subset=["vend", "no"], keep=False)]
    add(dup_no, "Possible duplicate: same vendor and invoice number")

    dated = known.dropna(subset=["total", "invoice_date"])
    dup_amt = dated[dated.duplicated(subset=["vend", "invoice_date", "total"], keep=False)]
    add(dup_amt[~dup_amt["id"].isin(dup_no["id"])], "Possible duplicate: same vendor, date and amount")

    for _, group in known.dropna(subset=["total"]).groupby(["vend", "currency"]):
        if len(group) < 3:
            continue
        for idx, row in group.iterrows():
            others = group.drop(index=idx)["total"]
            usual = others.median()
            if usual > 0 and row["total"] > factor * usual:
                add(group.loc[[idx]], f"{row['total'] / usual:.1f}x this vendor's usual bill")
    out = pd.DataFrame(found, columns=cols + ["reason"])
    return out.drop_duplicates(subset=["id", "reason"], ignore_index=True)


def upcoming_dues(inv: pd.DataFrame, days: int = 14, today: Optional[date] = None) -> pd.DataFrame:
    """Purchase bills due from today to `days` ahead, plus overdue ones (due in the last 30 days)."""
    today = today or date.today()
    df = inv[inv["direction"] == "purchase"].copy()
    df["due"] = pd.to_datetime(df["due_date"], errors="coerce")
    lo, hi = pd.Timestamp(today - timedelta(days=30)), pd.Timestamp(today + timedelta(days=days))
    df = df[(df["due"] >= lo) & (df["due"] <= hi)].sort_values("due")
    df["days_left"] = (df["due"] - pd.Timestamp(today)).dt.days
    return df[["id", "vendor_name", "invoice_number", "due_date", "currency", "total", "days_left"]]


# --------------------------------------------------------------------------- sales

def _sales_items(items: pd.DataFrame, currency: str) -> pd.DataFrame:
    return items[(items["direction"] == "sale") & (items["currency"] == currency)]


def sales_by_product(items: pd.DataFrame, currency: str) -> pd.DataFrame:
    """product, units, revenue, invoices, avg_price, share — best seller first."""
    df = _sales_items(items, currency).dropna(subset=["amount"])
    if df.empty:
        return pd.DataFrame(columns=["product", "units", "revenue", "invoices", "avg_price", "share"])
    out = (df.groupby("key", as_index=False)
             .agg(product=("product", "first"), units=("quantity", "sum"),
                  revenue=("amount", "sum"), invoices=("invoice_id", "nunique")))
    out["avg_price"] = out["revenue"] / out["units"].where(out["units"] > 0)
    out["share"] = out["revenue"] / out["revenue"].sum()
    return (out.drop(columns="key")
               .sort_values("revenue", ascending=False, ignore_index=True))


def product_returns(items: pd.DataFrame, budgets: pd.DataFrame, currency: str,
                    start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """Marketing return per product over [start, end] months.

    revenue   = sales line items of that product
    marketing = budgets entered for the product + purchase lines in 'Marketing & ads' bills
                whose product name matches
    roi       = (revenue - marketing) / marketing   (NaN when no marketing)
    per_unit  = revenue earned per 1 unit of currency spent on marketing
    Ranked best ROI first; products with no marketing come last.
    """
    def in_range(df: pd.DataFrame) -> pd.DataFrame:
        if start:
            df = df[df["month"] >= start]
        if end:
            df = df[df["month"] <= end]
        return df

    sales = in_range(_sales_items(items, currency)).dropna(subset=["amount"])
    revenue = sales.groupby("key").agg(product=("product", "first"), revenue=("amount", "sum"),
                                       units=("quantity", "sum"))

    bud = budgets[budgets["currency"].fillna(currency) == currency]
    bud = in_range(bud).dropna(subset=["amount"])
    budget_spend = bud.groupby("key").agg(product=("product", "first"), budget=("amount", "sum"))

    ad_lines = items[(items["direction"] == "purchase") & (items["category"] == MARKETING)
                     & (items["currency"] == currency)]
    ad_lines = in_range(ad_lines).dropna(subset=["amount"]).copy()
    # An ad line belongs to a product when its product name matches, or when the product's
    # name appears in the line's text ("Instagram ads - Cotton Kurta campaign"). Longest
    # names are tried first so "Silk Saree Premium" beats "Silk Saree".
    known = sorted(set(revenue.index) | set(budget_spend.index), key=len, reverse=True)

    def owner(row) -> Optional[str]:
        if row["key"] in known:
            return row["key"]
        text = f"{row['description'] or ''} {row['product'] or ''}".lower()
        return next((k for k in known if k and k in text), None)

    if not ad_lines.empty:
        ad_lines["key"] = ad_lines.apply(owner, axis=1)
        ad_lines = ad_lines.dropna(subset=["key"])
        names = {**revenue["product"].to_dict(), **budget_spend["product"].to_dict()}
        ad_lines["product"] = ad_lines["key"].map(names)
    bill_spend = ad_lines.groupby("key").agg(product=("product", "first"), ad_bills=("amount", "sum"))

    out = (revenue.join(budget_spend.rename(columns={"product": "product_b"}), how="outer")
              .join(bill_spend.rename(columns={"product": "product_c"}), how="outer"))
    if out.empty:
        return pd.DataFrame(columns=["product", "revenue", "units", "budget", "ad_bills",
                                     "marketing", "profit_after_marketing", "roi", "per_unit"])
    out["product"] = out["product"].fillna(out.get("product_b")).fillna(out.get("product_c"))
    for col in ("revenue", "units", "budget", "ad_bills"):
        out[col] = out[col].fillna(0.0)
    out["marketing"] = out["budget"] + out["ad_bills"]
    out["profit_after_marketing"] = out["revenue"] - out["marketing"]
    has_mkt = out["marketing"] > 0
    out["roi"] = (out["profit_after_marketing"] / out["marketing"]).where(has_mkt)
    out["per_unit"] = (out["revenue"] / out["marketing"]).where(has_mkt)
    out = out.reset_index(drop=True)[["product", "revenue", "units", "budget", "ad_bills", "marketing",
                                      "profit_after_marketing", "roi", "per_unit"]]
    return out.sort_values(["roi", "revenue"], ascending=[False, False], na_position="last",
                           ignore_index=True)


# --------------------------------------------------------------------------- summary

def _records(df: pd.DataFrame, limit: int = 10) -> list[dict]:
    """JSON-friendly rows: NaN -> None, floats rounded."""
    out = []
    for r in df.head(limit).to_dict("records"):
        out.append({k: (None if isinstance(v, float) and pd.isna(v)
                        else round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    return out


def snapshot(user_id: Optional[str] = None, data=None) -> dict:
    """Every insight in one JSON-friendly dict, in the main currency. Used for AI tips,
    the Ask AI context, Telegram /insights and the API."""
    inv, items, bud = data if data is not None else load(user_id)
    ccy = main_currency(inv)
    if ccy is None:
        return {"currency": None, "invoice_count": 0}
    trend = monthly_trend(inv, ccy)
    sales_trend = monthly_trend(inv, ccy, "sale")
    changes = category_changes(inv, ccy)
    return {
        "currency": ccy,
        "invoice_count": int(len(inv)),
        "purchase_bills": int((inv["direction"] == "purchase").sum()),
        "sales_invoices": int((inv["direction"] == "sale").sum()),
        "spend_by_category": _records(spend_by_category(inv, ccy)),
        "monthly_spend": _records(trend.tail(6)),
        "monthly_sales": _records(sales_trend.tail(6)),
        "category_change_latest_month": {
            "months": list(changes.attrs.get("months", ())),
            "rows": _records(changes),
        },
        "unusual_bills": _records(unusual_bills(inv)),
        "due_soon": _records(upcoming_dues(inv).astype({"due_date": str})),
        "sales_by_product": _records(sales_by_product(items, ccy)),
        "marketing_returns": _records(product_returns(items, bud, ccy)),
        "other_currencies": sorted(c for c in inv["currency"].unique() if c not in (ccy, "—")),
    }


TIPS_PROMPT = (
    "You are a friendly small-business finance advisor. Below are numbers computed from the "
    "owner's invoices (currency {currency}; 'change' and 'share' are fractions, roi is "
    "(revenue - marketing) / marketing). Write 4 to 6 short, specific, practical tips in plain "
    "English for someone new to finance. Each tip is one bullet starting with a bold title, "
    "uses the real numbers (write ROI, shares and changes as percentages, e.g. roi 1.9 -> "
    "+190%), and says what to do. Cover spending trends, unusual or due bills, "
    "best and worst products, and marketing return if that data exists. Do not invent numbers; "
    "if there is too little data, say what to upload next.\n\nData:\n{data}"
)

_tips_cache: dict[tuple, str] = {}


def ai_tips(user_id: Optional[str] = None, snap: Optional[dict] = None) -> str:
    """One Gemini call turning the snapshot into tips. Cached per user per day and per data,
    so pressing the button again costs nothing on the free tier."""
    snap = snap if snap is not None else snapshot(user_id)
    if not snap.get("invoice_count"):
        return "Upload a few invoices first. Tips appear once there is data to look at."
    data = json.dumps(snap, default=str, ensure_ascii=False)
    key = (user_id, date.today().isoformat(), hash(data))
    if key not in _tips_cache:
        from .llm import chat_model  # imported here so the maths works without AI packages

        msg = chat_model().invoke(TIPS_PROMPT.format(currency=snap["currency"], data=data))
        content = str(msg.text)
        if len(_tips_cache) > 200:
            _tips_cache.clear()
        _tips_cache[key] = content.strip()
    return _tips_cache[key]
