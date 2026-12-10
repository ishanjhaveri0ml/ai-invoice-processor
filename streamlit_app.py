"""Streamlit UI: dashboard, invoice upload, record browser, business insights and an AI chat.

Run: streamlit run streamlit_app.py
"""
import html
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from invoice_processor import config, database, insights
from invoice_processor.llm import CATEGORIES
from invoice_processor.pipeline import process_invoice
from invoice_processor.rag import get_rag
from invoice_processor.text_extraction import SUPPORTED_EXTS

st.set_page_config(
    page_title="Invoice Intelligence",
    page_icon=":material/receipt_long:",
    layout="wide",
    initial_sidebar_state="expanded",
)
database.init_db()

# --------------------------------------------------------------------------- styling

ACCENT = "#2563EB"
MUTED = "#64748B"
BORDER = "#E2E8F0"

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select {{
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif !important;
}}
#MainMenu, footer, [data-testid="stDecoration"] {{ display: none; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
h1, h2, h3 {{ letter-spacing: -0.02em; }}

/* Page header */
.page-head {{ margin-bottom: 1.4rem; }}
.page-head h1 {{ font-size: 1.75rem; font-weight: 700; margin: 0; padding: 0; color: #0F172A; }}
.page-head p {{ color: {MUTED}; margin: .25rem 0 0; font-size: .95rem; }}

/* Section label */
.section-label {{
    font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em;
    color: {MUTED}; margin: 0 0 .6rem;
}}

/* KPI cards */
.kpi {{
    background: #FFFFFF; border: 1px solid {BORDER}; border-radius: 12px;
    padding: 1.1rem 1.25rem; height: 100%;
    box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
}}
.kpi .label {{ font-size: .75rem; font-weight: 600; color: {MUTED};
    text-transform: uppercase; letter-spacing: .05em; }}
.kpi .value {{ font-size: 1.65rem; font-weight: 700; color: #0F172A; margin-top: .35rem;
    line-height: 1.15; font-variant-numeric: tabular-nums; }}
.kpi .sub {{ font-size: .8rem; color: {MUTED}; margin-top: .3rem; }}

/* Bordered containers become white cards */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{
    background: #FFFFFF; border-radius: 12px;
}}

/* Field grid in invoice details */
.fields {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
    gap: 1rem 1.5rem; margin: .4rem 0 .2rem; }}
.fields .k {{ font-size: .72rem; font-weight: 600; color: {MUTED};
    text-transform: uppercase; letter-spacing: .05em; }}
.fields .v {{ font-size: .98rem; font-weight: 500; color: #0F172A; margin-top: .15rem;
    font-variant-numeric: tabular-nums; word-break: break-word; }}
.fields .v.total {{ font-size: 1.2rem; font-weight: 700; color: {ACCENT}; }}

/* Badges */
.badge {{ display: inline-block; padding: .12rem .55rem; border-radius: 999px;
    font-size: .72rem; font-weight: 600; letter-spacing: .03em; text-transform: uppercase;
    background: #EFF6FF; color: #1D4ED8; border: 1px solid #DBEAFE; margin-right: .35rem; }}
.badge.gray {{ background: #F1F5F9; color: #475569; border-color: {BORDER}; }}
.badge.sale {{ background: #F0FDF4; color: #15803D; border-color: #BBF7D0; }}
.badge.purchase {{ background: #FFF7ED; color: #C2410C; border-color: #FED7AA; }}

/* AI tips */
.tips {{ line-height: 1.65; color: #1E293B; }}

.doc-title {{ font-size: 1.2rem; font-weight: 700; color: #0F172A; margin: .1rem 0 .35rem; }}
.summary {{ color: #334155; line-height: 1.6; font-size: .95rem; margin-top: .6rem; }}

/* Sidebar status */
    color: #fff; display: grid; place-items: center; font-weight: 700; font-size: .95rem; }}
.status-row {{ display: flex; justify-content: space-between; font-size: .8rem;
    color: {MUTED}; padding: .25rem 0; }}
.status-row b {{ color: #0F172A; font-weight: 600; }}
.dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: #16A34A; margin-right: .4rem; vertical-align: middle; }}

/* Empty states */
.empty {{ text-align: center; padding: 2.5rem 1rem; color: {MUTED}; }}
.empty .t {{ font-weight: 600; color: #0F172A; font-size: 1.05rem; margin-bottom: .3rem; }}

/* Buttons */
.stButton > button, .stDownloadButton > button {{ border-radius: 8px; font-weight: 500; }}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- helpers

CURRENCY_SYMBOLS = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}
SOURCE_LABELS = {"pdf": "PDF", "image": "Image", "csv": "CSV"}
DIRECTION_LABELS = {"sale": "Sale · money in", "purchase": "Purchase · money out"}


def esc(value) -> str:
    return html.escape(str(value)) if value not in (None, "") else "—"


def money(amount, currency=None) -> str:
    if amount is None or pd.isna(amount):
        return "—"
    symbol = CURRENCY_SYMBOLS.get((currency or "").upper())
    return f"{symbol}{amount:,.2f}" if symbol else f"{amount:,.2f} {currency or ''}".strip()


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-head"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section(label: str) -> None:
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub or "&nbsp;"}</div></div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="empty"><div class="t">{title}</div><div>{body}</div></div>',
        unsafe_allow_html=True,
    )


def invoices_frame() -> pd.DataFrame:
    df = pd.DataFrame(database.list_invoices(limit=100_000))
    if df.empty:
        return df
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["currency"] = df["currency"].fillna("—")
    df["direction"] = df["direction"].fillna("purchase")
    return df


LINE_ITEM_COLUMNS = {
    "description": st.column_config.TextColumn("Description", width="large"),
    "product": st.column_config.TextColumn("Product"),
    "quantity": st.column_config.NumberColumn("Qty", format="%.2f"),
    "unit_price": st.column_config.NumberColumn("Unit price", format="%.2f"),
    "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
}


def invoice_card(inv: dict, show_raw: bool = False) -> None:
    """Full detail view of one invoice."""
    direction = inv.get("direction") or "purchase"
    badges = (
        f'<span class="badge {direction}">{DIRECTION_LABELS[direction]}</span>'
        f'<span class="badge">{SOURCE_LABELS.get(inv["source_type"], inv["source_type"])}</span>'
        f'<span class="badge gray">ID #{inv["id"]}</span>'
    )
    if inv.get("category"):
        badges += f'<span class="badge gray">{esc(inv["category"])}</span>'
    if inv.get("currency"):
        badges += f'<span class="badge gray">{esc(inv["currency"])}</span>'
    fields = [
        ("Invoice number", esc(inv["invoice_number"]), ""),
        ("Customer", esc(inv["customer_name"]), ""),
        ("Invoice date", esc(inv["invoice_date"]), ""),
        ("Due date", esc(inv["due_date"]), ""),
        ("Subtotal", money(inv["subtotal"], inv["currency"]), ""),
        ("Tax", money(inv["tax"], inv["currency"]), ""),
        ("Total", money(inv["total"], inv["currency"]), "total"),
    ]
    grid = "".join(
        f'<div><div class="k">{k}</div><div class="v {cls}">{v}</div></div>' for k, v, cls in fields
    )
    st.markdown(
        f'{badges}<div class="doc-title">{esc(inv["vendor_name"])}</div>'
        f'<div style="color:{MUTED};font-size:.85rem">{esc(inv["file_name"])}</div>'
        f'<div class="fields" style="margin-top:1rem">{grid}</div>',
        unsafe_allow_html=True,
    )
    if inv.get("summary"):
        st.markdown(f'<div class="summary">{esc(inv["summary"])}</div>', unsafe_allow_html=True)
    if inv["line_items"]:
        st.markdown("")
        section(f"Line items · {len(inv['line_items'])}")
        st.dataframe(
            pd.DataFrame(inv["line_items"]),
            column_config=LINE_ITEM_COLUMNS,
            width="stretch",
            hide_index=True,
        )
    if show_raw and inv.get("raw_text"):
        with st.expander("Extracted source text", icon=":material/description:"):
            st.code(inv["raw_text"], language=None, wrap_lines=True)


@st.cache_resource
def rag():
    return get_rag()


def demo_uploads_left() -> int:
    """Uploads still allowed today (UTC) in demo mode, shared by all visitors."""
    midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    return max(0, config.DEMO_DAILY_UPLOAD_LIMIT - database.count_invoices_since(midnight))


def direction_toggle(inv: dict) -> None:
    """One click to fix a wrong sale/purchase guess."""
    current = inv.get("direction") or "purchase"
    other = "purchase" if current == "sale" else "sale"
    if st.button(f"Wrong? Mark as {other}", icon=":material/swap_horiz:",
                 key=f"dir_{inv['id']}_{current}"):
        database.set_direction(inv["id"], other)
        inv["direction"] = other  # also updates the stored upload result
        st.rerun()


# --------------------------------------------------------------------------- pages


def dashboard_page() -> None:
    page_header("Dashboard", "Spend, sales, vendors and processing activity across all invoices.")
    df = invoices_frame()
    if df.empty:
        with st.container(border=True):
            empty_state("No invoices yet", "Upload your first invoice to see spend analytics here.")
            _, mid, _ = st.columns([2, 1, 2])
            mid.page_link(upload, label="Upload invoices", icon=":material/upload:")
        return

    # Money is never summed across currencies; headline figures use the main currency.
    main_ccy = df["currency"].value_counts().idxmax()
    other_ccys = df["currency"].nunique() - 1
    # "Spend" means bills we pay; sales invoices we issue are money coming in.
    purchases = df[df["direction"] != "sale"]
    sales = df[(df["direction"] == "sale") & (df["currency"] == main_ccy)]
    in_ccy = purchases[purchases["currency"] == main_ccy]

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Total spend", money(in_ccy["total"].sum(), main_ccy),
        f"{main_ccy} only · {other_ccys} other currenc{'y' if other_ccys == 1 else 'ies'}"
        if other_ccys else f"Across {len(in_ccy)} bills")
    kpi(c2, "Total sales", money(sales["total"].sum(), main_ccy) if len(sales) else "—",
        f"Across {len(sales)} sales invoices" if len(sales) else "No sales invoices yet")
    kpi(c3, "Invoices processed", f"{len(df):,}",
        f"{(df['created_at'] >= pd.Timestamp.now() - pd.Timedelta(days=7)).sum()} in the last 7 days")
    kpi(c4, "Vendors", f"{purchases['vendor_name'].nunique():,}", "Distinct suppliers")

    st.markdown("")
    left, right = st.columns([3, 2], gap="medium")

    with left, st.container(border=True):
        section(f"Monthly spend · {main_ccy}")
        dated = in_ccy.dropna(subset=["invoice_date", "total"])
        if dated.empty:
            empty_state("No dated invoices", "Invoice dates could not be read from these documents.")
        else:
            monthly = (
                dated.set_index("invoice_date")["total"].resample("MS").sum().reset_index()
            )
            chart = (
                alt.Chart(monthly)
                .mark_bar(color=ACCENT, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28)
                .encode(
                    x=alt.X("yearmonth(invoice_date):O", title=None,
                            axis=alt.Axis(labelAngle=0, format="%b %Y")),
                    y=alt.Y("total:Q", title=None, axis=alt.Axis(format="~s", grid=True)),
                    tooltip=[alt.Tooltip("yearmonth(invoice_date):T", title="Month"),
                             alt.Tooltip("total:Q", title="Spend", format=",.2f")],
                )
                .properties(height=280)
                .configure_view(strokeWidth=0)
                .configure_axis(labelColor=MUTED, domainColor=BORDER, gridColor="#F1F5F9",
                                tickColor=BORDER, labelFont="Inter")
            )
            st.altair_chart(chart, width="stretch")

    with right, st.container(border=True):
        section(f"Top vendors · {main_ccy}")
        vendors = (
            in_ccy.dropna(subset=["vendor_name"])
            .groupby("vendor_name", as_index=False)
            .agg(total=("total", "sum"), invoices=("id", "count"))
            .nlargest(6, "total")
        )
        chart = (
            alt.Chart(vendors)
            .mark_bar(color=ACCENT, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=18)
            .encode(
                y=alt.Y("vendor_name:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=180)),
                x=alt.X("total:Q", title=None, axis=alt.Axis(format="~s")),
                tooltip=[alt.Tooltip("vendor_name:N", title="Vendor"),
                         alt.Tooltip("total:Q", title="Spend", format=",.2f"),
                         alt.Tooltip("invoices:Q", title="Invoices")],
            )
            .properties(height=280)
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, domainColor=BORDER, gridColor="#F1F5F9",
                            tickColor=BORDER, labelFont="Inter")
        )
        st.altair_chart(chart, width="stretch")

    st.markdown("")
    with st.container(border=True):
        head, link = st.columns([4, 1])
        with head:
            section("Recent invoices")
        link.page_link(records, label="View all", icon=":material/arrow_forward:")
        recent = df.sort_values("created_at", ascending=False).head(6)
        st.dataframe(
            recent[["id", "vendor_name", "invoice_number", "invoice_date", "currency", "total",
                    "source_type"]],
            column_config=RECORD_COLUMNS,
            width="stretch",
            hide_index=True,
        )

    if other_ccys:
        with st.container(border=True):
            section("Totals by currency")
            st.dataframe(
                pd.DataFrame(database.stats()["totals_by_currency"]),
                column_config={
                    "currency": "Currency",
                    "invoices": "Invoices",
                    "total": st.column_config.NumberColumn("Total", format="%.2f"),
                },
                width="stretch",
                hide_index=True,
            )


RECORD_COLUMNS = {
    "id": st.column_config.NumberColumn("ID", format="#%d", width="small"),
    "vendor_name": st.column_config.TextColumn("Vendor", width="large"),
    "invoice_number": "Invoice no.",
    "customer_name": "Customer",
    "invoice_date": st.column_config.DateColumn("Invoice date", format="DD MMM YYYY"),
    "due_date": "Due date",
    "currency": st.column_config.TextColumn("Ccy", width="small"),
    "subtotal": st.column_config.NumberColumn("Subtotal", format="%.2f"),
    "tax": st.column_config.NumberColumn("Tax", format="%.2f"),
    "total": st.column_config.NumberColumn("Total", format="%.2f"),
    "source_type": st.column_config.TextColumn("Source", width="small"),
    "direction": st.column_config.TextColumn("Type", width="small"),
    "category": "Category",
    "file_name": "File",
    "created_at": st.column_config.DatetimeColumn("Processed", format="DD MMM YYYY, HH:mm"),
}


def upload_page() -> None:
    page_header("Upload invoices", "Extract vendor, amounts and line items from PDFs, images and CSVs.")
    main, side = st.columns([2, 1], gap="large")

    with side, st.container(border=True):
        section("How it works")
        st.markdown(
            "1. **Read** – text is pulled from PDFs; scans and images go through OCR.\n"
            "2. **Extract** – Gemini identifies the vendor, dates, totals and line items.\n"
            "3. **Store** – the invoice is saved and becomes searchable in *Ask AI*."
        )
        st.markdown("")
        section("Supported formats")
        st.markdown(
            "".join(f'<span class="badge gray">{e.lstrip(".")}</span>' for e in sorted(SUPPORTED_EXTS)),
            unsafe_allow_html=True,
        )
        st.caption(f"Model: {config.GEMINI_MODEL} (fallback {config.GEMINI_FALLBACK_MODEL})")

    with main:
        uploads_left = demo_uploads_left() if config.DEMO_MODE else None
        if uploads_left == 0:
            st.warning(
                "The public demo has reached today's upload limit, which protects the free AI quota. "
                "Please come back tomorrow, or explore the sample invoices and *Ask AI* in the meantime.",
                icon=":material/hourglass_top:",
            )
        elif uploads_left is not None:
            st.caption(f"Demo: {uploads_left} upload{'s' if uploads_left != 1 else ''} left today across all visitors.")
        with st.container(border=True):
            files = st.file_uploader(
                "Invoice files",
                type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTS)],
                accept_multiple_files=True,
                label_visibility="collapsed",
                key=f"uploader_{st.session_state.get('uploader_key', 0)}",
            )
            files = files or []
            if uploads_left is not None and len(files) > uploads_left:
                if uploads_left:
                    st.caption(f"Only the first {uploads_left} file{'s' if uploads_left != 1 else ''} will be processed today.")
                files = files[:uploads_left]
            n = len(files)
            if st.button(
                f"Process {n} file{'s' if n != 1 else ''}" if n else "Process files",
                type="primary",
                icon=":material/bolt:",
                disabled=not n,
                width="stretch",
            ):
                results, progress = [], st.progress(0.0, text="Starting…")
                for i, f in enumerate(files):
                    progress.progress(i / n, text=f"Processing {f.name} ({i + 1} of {n})")
                    try:
                        results.append(("ok", f.name, process_invoice(f.name, f.getvalue())))
                    except Exception as e:  # keep going with the remaining files
                        results.append(("error", f.name, str(e)))
                progress.empty()
                st.session_state["upload_results"] = results
                # Clear the uploader so the same files aren't processed twice by accident.
                st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
                st.rerun()

        results = st.session_state.get("upload_results")
        if results:
            ok = sum(1 for r in results if r[0] == "ok")
            st.markdown("")
            head, clear = st.columns([4, 1])
            with head:
                section(f"Results · {ok} of {len(results)} processed")
            if clear.button("Clear", icon=":material/close:", width="stretch"):
                del st.session_state["upload_results"]
                st.rerun()
            for status, name, payload in results:
                if status == "error":
                    st.error(f"**{name}** could not be processed: {payload}", icon=":material/error:")
                    continue
                with st.container(border=True):
                    invoice_card(payload)
                    direction_toggle(payload)


def records_page() -> None:
    page_header("Invoices", "Search, review and export every processed invoice.")
    df = invoices_frame()
    if df.empty:
        with st.container(border=True):
            empty_state("No invoices yet", "Processed invoices will be listed here.")
            _, mid, _ = st.columns([2, 1, 2])
            mid.page_link(upload, label="Upload invoices", icon=":material/upload:")
        return

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
        query = c1.text_input("Search", placeholder="Vendor, invoice no. or customer",
                              label_visibility="collapsed")
        dates = c2.date_input("Invoice date", value=(), format="DD/MM/YYYY",
                              label_visibility="collapsed")
        sources = c3.multiselect("Source", sorted(df["source_type"].unique()),
                                 placeholder="All sources", label_visibility="collapsed",
                                 format_func=lambda s: SOURCE_LABELS.get(s, s))
        currencies = c4.multiselect("Currency", sorted(df["currency"].unique()),
                                    placeholder="All currencies", label_visibility="collapsed")
        kinds = c5.multiselect("Type", ["purchase", "sale"], placeholder="Sales & purchases",
                               label_visibility="collapsed", format_func=lambda d: d.title())

    view = df
    if query:
        q = query.lower()
        view = view[
            view[["vendor_name", "invoice_number", "customer_name", "file_name"]]
            .fillna("").apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        ]
    if len(dates) >= 1:
        view = view[view["invoice_date"] >= pd.Timestamp(dates[0])]
    if len(dates) == 2:
        view = view[view["invoice_date"] <= pd.Timestamp(dates[1])]
    if sources:
        view = view[view["source_type"].isin(sources)]
    if currencies:
        view = view[view["currency"].isin(currencies)]
    if kinds:
        view = view[view["direction"].isin(kinds)]

    columns = ["id", "direction", "vendor_name", "invoice_number", "customer_name", "category",
               "invoice_date", "due_date", "currency", "subtotal", "tax", "total", "source_type",
               "created_at"]

    with st.container(border=True):
        head, dl = st.columns([4, 1])
        with head:
            section(f"{len(view):,} of {len(df):,} invoices · select a row for details")
        dl.download_button(
            "Export CSV",
            view[columns].to_csv(index=False).encode("utf-8"),
            file_name="invoices.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
        event = st.dataframe(
            view[columns],
            column_config=RECORD_COLUMNS,
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            height=min(420, 38 + 35 * max(len(view), 1)),
        )

    selected = event.selection.rows
    if not selected:
        return
    inv = database.get_invoice(int(view.iloc[selected[0]]["id"]), include_raw_text=True)
    st.markdown("")
    with st.container(border=True):
        invoice_card(inv, show_raw=True)
        direction_toggle(inv)
        if not config.DEMO_MODE:  # visitors to the public demo can't remove the sample data
            st.markdown("")
            if st.button("Delete invoice", icon=":material/delete:", key=f"del_{inv['id']}"):
                confirm_delete(inv["id"], inv["vendor_name"])


@st.dialog("Delete invoice")
def confirm_delete(invoice_id: int, vendor) -> None:
    st.write(f"Permanently delete invoice **#{invoice_id}** from **{vendor or 'unknown vendor'}**? "
             "This cannot be undone.")
    a, b = st.columns(2)
    if a.button("Cancel", width="stretch"):
        st.rerun()
    if b.button("Delete", type="primary", width="stretch"):
        database.delete_invoice(invoice_id)
        st.rerun()


SUGGESTIONS = [
    "Which vendor have we spent the most with?",
    "Which product gave the best return on marketing?",
    "What are we spending most on, by category?",
    "Summarise our spending this month.",
    "Which invoices are due soon?",
    "Which product sold the most this month?",
]


def ask_page() -> None:
    page_header("Ask AI", "Ask questions about your invoices in plain language.")
    history = st.session_state.setdefault("chat", [])

    if not history:
        with st.container(border=True):
            section("Try asking")
            cols = st.columns(2)
            for i, s in enumerate(SUGGESTIONS):
                if cols[i % 2].button(s, key=f"sugg_{i}", width="stretch"):
                    st.session_state["pending_question"] = s
                    st.rerun()
    else:
        _, clear = st.columns([5, 1])
        if clear.button("New chat", icon=":material/add_comment:", width="stretch"):
            st.session_state["chat"] = []
            st.rerun()

    for msg in history:
        with st.chat_message(msg["role"], avatar=":material/person:" if msg["role"] == "user"
                             else ":material/auto_awesome:"):
            st.markdown(msg["content"])
            if msg.get("sources"):
                st.caption("Sources: " + ", ".join(f"Invoice #{i}" for i in msg["sources"]))

    asked = st.session_state.get("questions_asked", 0)
    out_of_questions = config.DEMO_MODE and asked >= config.DEMO_SESSION_QUESTION_LIMIT
    if out_of_questions:
        st.info(
            f"You've used this demo's {config.DEMO_SESSION_QUESTION_LIMIT} questions for this session. "
            "The limit protects the free AI quota. Thanks for trying it!",
            icon=":material/info:",
        )
        st.session_state.pop("pending_question", None)
    question = st.chat_input("Ask about vendors, totals, due dates…", disabled=out_of_questions)
    question = question or st.session_state.pop("pending_question", None)
    if not question or out_of_questions:
        return
    st.session_state["questions_asked"] = asked + 1

    history.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        with st.spinner("Analysing invoices…"):
            try:
                result = rag().ask(question)
                reply = {"role": "assistant", "content": result["answer"],
                         "sources": result["sources"]}
            except Exception as e:
                reply = {"role": "assistant", "content": f"Sorry, the request failed: `{e}`"}
        st.markdown(reply["content"])
        if reply.get("sources"):
            st.caption("Sources: " + ", ".join(f"Invoice #{i}" for i in reply["sources"]))
    history.append(reply)


def styled(chart: alt.Chart, height: int = 280) -> alt.Chart:
    return (chart.properties(height=height)
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, domainColor=BORDER, gridColor="#F1F5F9",
                            tickColor=BORDER, labelFont="Inter")
            .configure_legend(labelFont="Inter", labelColor="#334155", titleColor=MUTED))


def pct(value) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:+.0%}"


def month_label(m: str) -> str:
    return pd.Timestamp(m + "-01").strftime("%b %Y")


COMPACT_COLUMNS = {
    "id": st.column_config.NumberColumn("ID", format="#%d", width="small"),
    "vendor_name": st.column_config.TextColumn("Vendor"),
    "total": st.column_config.NumberColumn("Total", format="%.2f"),
}


def insights_page() -> None:
    page_header("Insights", "Where your money goes, what sells, and which products earn back their marketing.")
    inv, items, bud = insights.load()
    if inv.empty:
        with st.container(border=True):
            empty_state("No invoices yet", "Upload bills you pay and invoices you send to see insights here.")
            _, mid, _ = st.columns([2, 1, 2])
            mid.page_link(upload, label="Upload invoices", icon=":material/upload:")
        return

    # Filters: currency (money is never added across currencies) and a month range.
    ccys = [c for c in inv["currency"].value_counts().index if c != "—"] or ["—"]
    months = sorted(m for m in inv["month"].dropna().unique())
    with st.container(border=True):
        f1, f2, f3 = st.columns([1, 1, 1])
        ccy = f1.selectbox("Currency", ccys, help="Totals are never mixed across currencies.")
        start = f2.selectbox("From", months, index=0, format_func=month_label) if months else None
        end_opts = [m for m in months if not start or m >= start]
        end = f3.selectbox("To", end_opts, index=len(end_opts) - 1, format_func=month_label) if end_opts else None
    inv_p = insights.months_between(inv, start, end)
    items_p = insights.months_between(items, start, end)

    tab_spend, tab_sales, tab_roi, tab_tips = st.tabs(
        [":material/payments: Spending", ":material/sell: Sales & products",
         ":material/campaign: Marketing returns", ":material/auto_awesome: AI tips"]
    )

    # ------------------------------------------------------------------ spending
    with tab_spend:
        cats = insights.spend_by_category(inv_p, ccy)
        trend = insights.monthly_trend(inv_p, ccy)
        last = trend.iloc[-1] if len(trend) else None
        c1, c2, c3 = st.columns(3)
        kpi(c1, "Spend in period", money(cats["total"].sum(), ccy), f"{int(cats['invoices'].sum())} bills")
        kpi(c2, "Biggest category", esc(cats.iloc[0]["category"]) if len(cats) else "—",
            f"{cats.iloc[0]['share']:.0%} of spend" if len(cats) else "")
        kpi(c3, f"Latest month · {month_label(last['month'])}" if last is not None else "Latest month",
            money(last["total"], ccy) if last is not None else "—",
            f"{pct(last['change'])} vs previous month" if last is not None and pd.notna(last["change"]) else "")
        st.markdown("")

        if cats.empty:
            empty_state("No bills in this period", "Upload bills you pay to see where the money goes.")
        else:
            left, right = st.columns([2, 3], gap="medium")
            with left, st.container(border=True):
                section("Spend by category")
                donut = alt.Chart(cats).mark_arc(innerRadius=60, stroke="#fff").encode(
                    theta=alt.Theta("total:Q"),
                    color=alt.Color("category:N", legend=alt.Legend(title=None, orient="bottom", columns=2)),
                    tooltip=[alt.Tooltip("category:N", title="Category"),
                             alt.Tooltip("total:Q", title="Spend", format=",.2f"),
                             alt.Tooltip("share:Q", title="Share", format=".0%")],
                )
                st.altair_chart(styled(donut, 300), width="stretch")
            with right, st.container(border=True):
                section(f"Monthly spend by category · {ccy}")
                by_month = (insights._spend(inv_p, ccy).dropna(subset=["month", "total"])
                            .groupby(["month", "category"], as_index=False)["total"].sum())
                bars = alt.Chart(by_month).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("total:Q", title=None, axis=alt.Axis(format="~s")),
                    color=alt.Color("category:N", legend=None),
                    tooltip=["month:O", "category:N", alt.Tooltip("total:Q", format=",.2f")],
                )
                st.altair_chart(styled(bars, 300), width="stretch")

        changes = insights.category_changes(inv_p, ccy)
        if len(changes):
            prev_m, last_m = changes.attrs["months"]
            with st.container(border=True):
                section(f"What changed · {month_label(last_m)} vs {month_label(prev_m)}")
                st.dataframe(changes, hide_index=True, width="stretch", column_config={
                    "category": "Category",
                    "previous": st.column_config.NumberColumn(month_label(prev_m), format="%.2f"),
                    "latest": st.column_config.NumberColumn(month_label(last_m), format="%.2f"),
                    "change": st.column_config.NumberColumn("Change", format="percent"),
                })

        a, b = st.columns(2, gap="medium")
        with a, st.container(border=True):
            section("Bills worth a second look")
            odd = insights.unusual_bills(inv_p)
            if odd.empty:
                st.caption("Nothing unusual: no likely duplicates or unusually large bills.")
            else:
                st.dataframe(odd[["id", "vendor_name", "total", "reason"]],
                             hide_index=True, width="stretch", column_config={
                                 **COMPACT_COLUMNS,
                                 "reason": st.column_config.TextColumn("Why", width="large"),
                             })
        with b, st.container(border=True):
            section("Due soon or overdue")
            due = insights.upcoming_dues(inv)
            if due.empty:
                st.caption("Nothing due in the next 14 days (reads the due date printed on each bill).")
            else:
                due = due.assign(when=due["days_left"].map(
                    lambda d: f"{-d} days overdue" if d < 0 else "today" if d == 0 else f"in {d} days"))
                st.dataframe(due[["id", "vendor_name", "total", "due_date", "when"]],
                             hide_index=True, width="stretch", column_config={
                                 **COMPACT_COLUMNS, "due_date": "Due date", "when": "When",
                             })

    # ------------------------------------------------------------------ sales
    with tab_sales:
        sales = insights.sales_by_product(items_p, ccy)
        if sales.empty:
            with st.container(border=True):
                empty_state(
                    "No sales invoices yet",
                    "Upload invoices that <b>you</b> send to customers. Anything where "
                    f"<b>{esc(config.MY_BUSINESS_NAME or 'your business')}</b> is the seller counts as a sale."
                    + ("" if config.MY_BUSINESS_NAME else
                       "<br>Tip: set MY_BUSINESS_NAME in your settings so sales are detected automatically."),
                )
        else:
            c1, c2, c3 = st.columns(3)
            kpi(c1, "Product sales · before tax", money(sales["revenue"].sum(), ccy),
                f"{int(inv_p[(inv_p['direction'] == 'sale') & (inv_p['currency'] == ccy)].shape[0])} sales invoices")
            kpi(c2, "Best seller", esc(sales.iloc[0]["product"]), f"{sales.iloc[0]['share']:.0%} of sales")
            kpi(c3, "Products sold", f"{len(sales):,}", f"{sales['units'].sum():,.0f} units")
            st.markdown("")
            left, right = st.columns([3, 2], gap="medium")
            with left, st.container(border=True):
                section(f"Revenue by product · {ccy}")
                top = sales.head(12)
                chart = alt.Chart(top).mark_bar(color="#16A34A", cornerRadiusTopRight=4,
                                                cornerRadiusBottomRight=4, size=18).encode(
                    y=alt.Y("product:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
                    x=alt.X("revenue:Q", title=None, axis=alt.Axis(format="~s")),
                    tooltip=[alt.Tooltip("product:N", title="Product"),
                             alt.Tooltip("revenue:Q", title="Revenue", format=",.2f"),
                             alt.Tooltip("units:Q", title="Units", format=",.0f")],
                )
                st.altair_chart(styled(chart, max(200, 32 * len(top))), width="stretch")
            with right, st.container(border=True):
                section(f"Monthly sales incl. tax · {ccy}")
                strend = insights.monthly_trend(inv_p, ccy, "sale")
                line = alt.Chart(strend).mark_line(point=True, color="#16A34A").encode(
                    x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("total:Q", title=None, axis=alt.Axis(format="~s")),
                    tooltip=["month:O", alt.Tooltip("total:Q", format=",.2f"),
                             alt.Tooltip("change:Q", title="vs prev.", format="+.0%")],
                )
                st.altair_chart(styled(line, max(200, 32 * len(top))), width="stretch")
            with st.container(border=True):
                section("All products")
                st.dataframe(sales, hide_index=True, width="stretch", column_config={
                    "product": "Product",
                    "units": st.column_config.NumberColumn("Units", format="%.0f"),
                    "revenue": st.column_config.NumberColumn("Revenue", format="%.2f"),
                    "invoices": "Invoices",
                    "avg_price": st.column_config.NumberColumn("Avg price", format="%.2f"),
                    "share": st.column_config.NumberColumn("Share", format="percent"),
                })

    # ------------------------------------------------------------------ marketing returns
    with tab_roi:
        budget_editor(items, ccy, months)
        roi = insights.product_returns(items, bud, ccy, start, end)
        with st.container(border=True):
            section(f"Return on marketing · {month_label(start) if start else ''} – {month_label(end) if end else ''}")
            st.caption("For every product: sales earned vs marketing spent on it (budgets you entered "
                       "plus ad bills naming that product). ROI = (sales − marketing) ÷ marketing.")
            ranked = roi.dropna(subset=["roi"])
            if ranked.empty:
                empty_state("Nothing to compare yet",
                            "Add a marketing budget for a product you sell (above) to see its return.")
            else:
                best = ranked.iloc[0]
                st.success(f"**{best['product']}** returns the most: every {money(1, ccy)} of marketing "
                           f"brought in {money(best['per_unit'], ccy)} of sales (ROI {best['roi']:+.0%}).",
                           icon=":material/emoji_events:")
                losers = ranked[ranked["roi"] < 0]
                if len(losers):
                    st.warning("Earning less than their marketing cost: "
                               + ", ".join(f"**{p}**" for p in losers["product"]), icon=":material/trending_down:")
                chart = alt.Chart(ranked).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4,
                                                   size=18).encode(
                    y=alt.Y("product:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
                    x=alt.X("roi:Q", title="ROI", axis=alt.Axis(format="%")),
                    color=alt.condition("datum.roi >= 0", alt.value("#16A34A"), alt.value("#DC2626")),
                    tooltip=[alt.Tooltip("product:N", title="Product"),
                             alt.Tooltip("revenue:Q", title="Sales", format=",.2f"),
                             alt.Tooltip("marketing:Q", title="Marketing", format=",.2f"),
                             alt.Tooltip("roi:Q", title="ROI", format="+.0%")],
                )
                st.altair_chart(styled(chart, max(160, 34 * len(ranked))), width="stretch")
            if len(roi):
                st.dataframe(roi, hide_index=True, width="stretch", column_config={
                    "product": "Product",
                    "revenue": st.column_config.NumberColumn("Sales", format="%.2f"),
                    "units": st.column_config.NumberColumn("Units", format="%.0f"),
                    "budget": st.column_config.NumberColumn("Budget entered", format="%.2f"),
                    "ad_bills": st.column_config.NumberColumn("Ad bills", format="%.2f"),
                    "marketing": st.column_config.NumberColumn("Marketing total", format="%.2f"),
                    "profit_after_marketing": st.column_config.NumberColumn("Sales − marketing", format="%.2f"),
                    "roi": st.column_config.NumberColumn("ROI", format="percent"),
                    "per_unit": st.column_config.NumberColumn(f"Sales per 1 {ccy}", format="%.2f"),
                })

    # ------------------------------------------------------------------ AI tips
    with tab_tips:
        tips_box()


def budget_editor(items: pd.DataFrame, ccy: str, months: list[str]) -> None:
    """Enter marketing budgets per product per month, by hand or from a CSV."""
    sold = sorted(items[items["direction"] == "sale"]["product"].dropna().unique(), key=str.lower)
    with st.container(border=True):
        section("Marketing budget")
        with st.form("budget", clear_on_submit=True, border=False):
            c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
            product = c1.selectbox("Product", sold, index=None, accept_new_options=True,
                                   placeholder="Choose or type a product")
            this_month = datetime.now().strftime("%Y-%m")
            month_opts = sorted(set(months) | {this_month}, reverse=True)
            month = c2.selectbox("Month", month_opts, format_func=month_label)
            amount = c3.number_input(f"Amount ({ccy})", min_value=0.0, step=500.0)
            c4.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            if c4.form_submit_button("Save", type="primary", width="stretch"):
                if not product or amount <= 0:
                    st.error("Pick a product and enter an amount above 0.")
                else:
                    database.set_budget(product, month, amount, None if ccy == "—" else ccy)
                    st.toast(f"Saved {money(amount, ccy)} for {product} in {month_label(month)}")
                    st.rerun()

        with st.expander("Upload budgets from a CSV", icon=":material/upload_file:"):
            st.caption("Columns: product, month (YYYY-MM), amount, and optionally currency. "
                       "A row for the same product and month replaces the old one.")
            up = st.file_uploader("Budget CSV", type=["csv"], label_visibility="collapsed")
            if up is not None and st.button("Import budgets", icon=":material/check:"):
                try:
                    rows = pd.read_csv(up)
                    rows.columns = [c.strip().lower() for c in rows.columns]
                    for r in rows.to_dict("records"):
                        cur = r.get("currency")
                        database.set_budget(str(r["product"]), str(r["month"]).strip()[:7],
                                            float(r["amount"]),
                                            cur if isinstance(cur, str) and cur else (None if ccy == "—" else ccy))
                    st.toast(f"Imported {len(rows)} budget rows")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not import that file: {e}")

        saved = pd.DataFrame(database.list_budgets())
        if not saved.empty:
            event = st.dataframe(
                saved[["id", "product", "month", "amount", "currency"]], hide_index=True, width="stretch",
                on_select="ignore" if config.DEMO_MODE else "rerun", selection_mode="single-row",
                column_config={"id": None, "product": "Product", "month": "Month",
                               "amount": st.column_config.NumberColumn("Budget", format="%.2f"),
                               "currency": "Ccy"},
            )
            chosen = [] if config.DEMO_MODE else event.selection.rows
            if chosen and st.button("Remove selected budget", icon=":material/delete:"):
                database.delete_budget(int(saved.iloc[chosen[0]]["id"]))
                st.rerun()


def tips_box() -> None:
    with st.container(border=True):
        section("AI tips")
        st.caption("Gemini reads the numbers on this page (not your documents) and suggests what to do. "
                   "One AI call, saved for the rest of the day.")
        asked = st.session_state.get("questions_asked", 0)
        out = config.DEMO_MODE and asked >= config.DEMO_SESSION_QUESTION_LIMIT
        if st.button("Get AI tips", type="primary", icon=":material/auto_awesome:", disabled=out):
            st.session_state["questions_asked"] = asked + 1
            with st.spinner("Reading your numbers…"):
                try:
                    st.session_state["ai_tips"] = insights.ai_tips()
                except Exception as e:
                    st.session_state["ai_tips"] = f"Sorry, the AI request failed: `{e}`"
        if out:
            st.info("You've used this demo's AI requests for this session.", icon=":material/info:")
        if st.session_state.get("ai_tips"):
            st.markdown(st.session_state["ai_tips"])


# --------------------------------------------------------------------------- navigation

dashboard = st.Page(dashboard_page, title="Dashboard", icon=":material/space_dashboard:",
                    url_path="dashboard", default=True)
upload = st.Page(upload_page, title="Upload", icon=":material/upload_file:", url_path="upload")
records = st.Page(records_page, title="Invoices", icon=":material/receipt_long:",
                  url_path="invoices")
ask = st.Page(ask_page, title="Ask AI", icon=":material/auto_awesome:", url_path="ask")
insights_pg = st.Page(insights_page, title="Insights", icon=":material/insights:", url_path="insights")

st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")

nav = st.navigation({"Overview": [dashboard], "Documents": [upload, records], "Analysis": [insights_pg, ask]})

with st.sidebar:
    st.divider()
    s = database.stats()
    st.markdown(
        f'<div class="status-row"><span><span class="dot"></span>System</span><b>Online</b></div>'
        f'<div class="status-row"><span>Invoices</span><b>{s["invoice_count"]:,}</b></div>'
        f'<div class="status-row"><span>Vendors</span><b>{s["vendor_count"]:,}</b></div>'
        f'<div class="status-row"><span>Model</span><b>{esc(config.GEMINI_MODEL)}</b></div>',
        unsafe_allow_html=True,
    )

if config.DEMO_MODE:
    st.info(
        "**Public demo.** It's pre-loaded with sample invoices. Please don't upload real or sensitive "
        "documents, because uploads are visible to other visitors. Daily usage is capped to protect "
        "the free AI quota.",
        icon=":material/science:",
    )

nav.run()
