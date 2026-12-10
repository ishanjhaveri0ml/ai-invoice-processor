"""Telegram bot: upload bills/invoices, ask questions, list/view/delete, stats and insights.

Run: python telegram_bot.py   (long polling; no public URL needed)
Each Telegram user only sees their own invoices (stored with user_id "tg:<telegram id>").
"""
import asyncio
import html
import logging
import re
from datetime import date
from functools import wraps
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from invoice_processor import config, database, insights
from invoice_processor.pipeline import process_invoice
from invoice_processor.rag import get_rag
from invoice_processor.text_extraction import SUPPORTED_EXTS, UnsupportedFileError

logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)  # don't log every poll (URL holds the token)
log = logging.getLogger("telegram_bot")

MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024  # Bot API download limit
MAX_MESSAGE_CHARS = 4000  # Telegram limit is 4096

HELP = (
    "<b>Invoice bot</b>\n\n"
    "📎 <b>Send a bill or invoice</b> as a photo, PDF, image file or CSV and I'll read it, "
    "summarise it and save it. For best OCR, send photos <i>as a file</i> (uncompressed).\n\n"
    "💬 <b>Ask anything</b> about your invoices in plain text, e.g. "
    "<i>How much did I spend with Acme this year?</i>\n\n"
    "<b>Commands</b>\n"
    "/list [vendor] – your latest invoices\n"
    "/invoice &lt;id&gt; – full details with line items\n"
    "/delete &lt;id&gt; – delete an invoice\n"
    "/stats – totals and top vendors\n"
    "/insights – spending by category, best products, marketing returns\n"
    "/tips – AI advice from your numbers (uses 1 AI request)\n"
    "/budget &lt;product&gt; &lt;amount&gt; [YYYY-MM] – set a marketing budget\n"
    "/sale &lt;id&gt; or /purchase &lt;id&gt; – fix whether an invoice is money in or out\n"
    "/business [name] – set your business name, so invoices you issue count as sales\n"
    "/help – this message"
)


def owner(update: Update) -> str:
    return f"tg:{update.effective_user.id}"


def e(value) -> str:
    return html.escape("—" if value is None or value == "" else str(value))


def money(amount, currency) -> str:
    if amount is None:
        return "—"
    return f"{amount:,.2f} {currency or ''}".strip()


def restricted(handler):
    """Only allow TELEGRAM_ALLOWED_USERS when that list is set."""

    @wraps(handler)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user = update.effective_user
        if config.TELEGRAM_ALLOWED_USERS and (user is None or user.id not in config.TELEGRAM_ALLOWED_USERS):
            log.info("Rejected user %s", user.id if user else None)
            if update.effective_message:
                await update.effective_message.reply_text(
                    f"Sorry, this bot is private. Your Telegram id is {user.id if user else '?'}."
                )
            return
        return await handler(update, context)

    return wrapper


async def keep_typing(chat, action=ChatAction.TYPING):
    """Show 'typing…' until cancelled (each chat action lasts ~5 s)."""
    try:
        while True:
            await chat.send_action(action)
            await asyncio.sleep(4)
    except asyncio.CancelledError:
        pass


async def run_blocking(chat, func, *args, **kwargs):
    """Run blocking OCR/LLM/DB work in a thread while showing a typing indicator."""
    typing = asyncio.create_task(keep_typing(chat))
    try:
        return await asyncio.to_thread(func, *args, **kwargs)
    finally:
        typing.cancel()


def split_message(text: str) -> list[str]:
    """Split on line breaks so each chunk fits in one Telegram message."""
    chunks, current = [], ""
    for line in text.split("\n"):
        while len(line) > MAX_MESSAGE_CHARS:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:MAX_MESSAGE_CHARS])
            line = line[MAX_MESSAGE_CHARS:]
        if len(current) + len(line) + 1 > MAX_MESSAGE_CHARS:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks or [""]


async def reply_long(update: Update, text: str, **kwargs) -> None:
    for chunk in split_message(text):
        await update.effective_message.reply_text(chunk, **kwargs)


def format_invoice(inv: dict, with_items: bool = False) -> str:
    lines = [
        f"🧾 <b>Invoice #{inv['id']}</b> · {e(inv['file_name'])}",
        ("🟢 <b>Sale</b> (money in)" if inv.get("direction") == "sale" else "🟠 <b>Purchase</b> (money out)")
        + (f" · {e(inv['category'])}" if inv.get("category") else ""),
        f"<b>Vendor:</b> {e(inv['vendor_name'])}",
        f"<b>Customer:</b> {e(inv['customer_name'])}",
        f"<b>Number:</b> {e(inv['invoice_number'])}",
        f"<b>Date:</b> {e(inv['invoice_date'])}   <b>Due:</b> {e(inv['due_date'])}",
        f"<b>Subtotal:</b> {e(money(inv['subtotal'], inv['currency']))}   "
        f"<b>Tax:</b> {e(money(inv['tax'], inv['currency']))}",
        f"<b>Total:</b> {e(money(inv['total'], inv['currency']))}",
        "",
        e(inv["summary"]),
    ]
    items = inv.get("line_items") or []
    if with_items and items:
        lines += ["", f"<b>Line items ({len(items)})</b>"]
        for li in items:
            qty = "" if li["quantity"] is None else f"{li['quantity']:g} × "
            unit = "" if li["unit_price"] is None else f"{li['unit_price']:,.2f} = "
            amount = "—" if li["amount"] is None else f"{li['amount']:,.2f}"
            lines.append(f"• {e(li['description'])}: {qty}{unit}{amount}")
    elif items:
        lines += ["", f"{len(items)} line items · /invoice {inv['id']} for details"]
    return "\n".join(lines)


def parse_id(context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        return None
    try:
        return int(context.args[0].lstrip("#"))
    except ValueError:
        return None


# ---------------------------------------------------------------- handlers


@restricted
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP, parse_mode=ParseMode.HTML)


async def handle_upload(update: Update, file_name: str, tg_file_getter) -> None:
    status = await update.message.reply_text(f"⏳ Processing {file_name}…")
    try:
        tg_file = await tg_file_getter()
        data = bytes(await tg_file.download_as_bytearray())
        inv = await run_blocking(update.effective_chat, process_invoice, file_name, data, owner(update))
    except UnsupportedFileError as ex:
        await status.edit_text(f"❌ {ex}")
        return
    except ValueError as ex:
        await status.edit_text(f"❌ Couldn't read that file: {ex}")
        return
    except Exception:
        log.exception("Processing %s failed", file_name)
        await status.edit_text(
            "❌ Something went wrong while processing (the free Gemini tier may be busy or out "
            "of quota). Please try again in a minute."
        )
        return
    await status.edit_text("✅ Saved\n\n" + format_invoice(inv), parse_mode=ParseMode.HTML)


@restricted
async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    photo = update.message.photo[-1]  # largest size
    await handle_upload(update, f"photo_{photo.file_unique_id}.jpg", photo.get_file)


@restricted
async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    doc = update.message.document
    name = doc.file_name or f"file_{doc.file_unique_id}"
    if Path(name).suffix.lower() not in SUPPORTED_EXTS:
        await update.message.reply_text(
            f"❌ Unsupported file type. Send one of: {', '.join(sorted(SUPPORTED_EXTS))}"
        )
        return
    if doc.file_size and doc.file_size > MAX_DOWNLOAD_BYTES:
        await update.message.reply_text("❌ That file is over Telegram's 20 MB bot download limit.")
        return
    await handle_upload(update, name, doc.get_file)


@restricted
async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    question = update.message.text.strip()
    try:
        result = await run_blocking(update.effective_chat, get_rag().ask, question, user_id=owner(update))
    except Exception:
        log.exception("RAG query failed")
        await update.message.reply_text(
            "❌ Couldn't answer right now (the free Gemini tier may be busy). Try again shortly."
        )
        return
    answer = result["answer"]
    if result["sources"]:
        answer += "\n\nSources: " + ", ".join(f"#{i}" for i in result["sources"])
    await reply_long(update, answer)


@restricted
async def cmd_list(update: Update, context: ContextTypes.DEFAULT_TYPE):
    vendor = " ".join(context.args) or None
    rows = await asyncio.to_thread(database.list_invoices, vendor=vendor, limit=10, user_id=owner(update))
    if not rows:
        await update.message.reply_text(
            "No invoices found." + ("" if vendor else " Send me a bill or invoice to get started.")
        )
        return
    lines = [f"<b>Your latest invoices{' for ' + e(vendor) if vendor else ''}</b>"]
    for r in rows:
        lines.append(
            f"#{r['id']} · {e(r['invoice_date'])} · {e(r['vendor_name'])} · "
            f"{e(money(r['total'], r['currency']))}"
        )
    lines.append("\n/invoice &lt;id&gt; for details")
    await reply_long(update, "\n".join(lines), parse_mode=ParseMode.HTML)


@restricted
async def cmd_invoice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    invoice_id = parse_id(context)
    if invoice_id is None:
        await update.message.reply_text("Usage: /invoice <id>  (see /list)")
        return
    inv = await asyncio.to_thread(database.get_invoice, invoice_id, user_id=owner(update))
    if inv is None:
        await update.message.reply_text(f"Invoice #{invoice_id} not found.")
        return
    await reply_long(update, format_invoice(inv, with_items=True), parse_mode=ParseMode.HTML)


@restricted
async def cmd_delete(update: Update, context: ContextTypes.DEFAULT_TYPE):
    invoice_id = parse_id(context)
    if invoice_id is None:
        await update.message.reply_text("Usage: /delete <id>  (see /list)")
        return
    inv = await asyncio.to_thread(database.get_invoice, invoice_id, user_id=owner(update))
    if inv is None:
        await update.message.reply_text(f"Invoice #{invoice_id} not found.")
        return
    keyboard = InlineKeyboardMarkup(
        [[
            InlineKeyboardButton("🗑 Delete", callback_data=f"del:{invoice_id}"),
            InlineKeyboardButton("Cancel", callback_data="cancel"),
        ]]
    )
    await update.message.reply_text(
        f"Delete invoice #{invoice_id} from {e(inv['vendor_name'])} "
        f"({e(money(inv['total'], inv['currency']))})?",
        reply_markup=keyboard,
        parse_mode=ParseMode.HTML,
    )


@restricted
async def on_delete_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    if query.data == "cancel":
        await query.edit_message_text("Cancelled.")
        return
    invoice_id = int(query.data.split(":", 1)[1])
    # owner() uses whoever pressed the button, so nobody can delete another user's invoice.
    deleted = await asyncio.to_thread(database.delete_invoice, invoice_id, user_id=owner(update))
    await query.edit_message_text(
        f"🗑 Invoice #{invoice_id} deleted." if deleted else f"Invoice #{invoice_id} not found."
    )


@restricted
async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    s = await asyncio.to_thread(database.stats, owner(update))
    if not s["invoice_count"]:
        await update.message.reply_text("No invoices yet. Send me a bill or invoice to get started.")
        return
    lines = [
        "<b>📊 Your invoices</b>",
        f"{s['invoice_count']} invoices from {s['vendor_count']} vendors",
        "",
        "<b>Totals by currency</b>",
    ]
    lines += [
        f"• {e(c['currency'])}: {e(money(c['total'], ''))} ({c['invoices']} invoices)"
        for c in s["totals_by_currency"]
    ]
    if s["top_vendors"]:
        lines += ["", "<b>Top vendors</b>"]
        lines += [
            f"• {e(v['vendor_name'])}: {e(money(v['total'], v['currency']))} ({v['invoices']})"
            for v in s["top_vendors"][:5]
        ]
    await reply_long(update, "\n".join(lines), parse_mode=ParseMode.HTML)


def format_insights(snap: dict) -> str:
    ccy = snap["currency"]
    lines = [f"<b>📈 Insights</b> ({e(ccy)})",
             f"{snap['purchase_bills']} bills paid · {snap['sales_invoices']} sales invoices"]
    if snap["spend_by_category"]:
        lines += ["", "<b>Where the money goes</b>"]
        lines += [f"• {e(c['category'])}: {e(money(c['total'], ccy))} ({c['share']:.0%})"
                  for c in snap["spend_by_category"][:6]]
    spend = snap["monthly_spend"]
    if len(spend) >= 2 and spend[-1]["change"] is not None:
        lines.append(f"Latest month {e(spend[-1]['month'])}: {e(money(spend[-1]['total'], ccy))} "
                     f"({spend[-1]['change']:+.0%} vs previous)")
    if snap["sales_by_product"]:
        lines += ["", "<b>Best-selling products</b>"]
        lines += [f"• {e(p['product'])}: {e(money(p['revenue'], ccy))}"
                  + (f" · {p['units']:g} units" if p.get("units") else "")
                  for p in snap["sales_by_product"][:5]]
    ranked = [r for r in snap["marketing_returns"] if r["roi"] is not None]
    if ranked:
        lines += ["", "<b>Return on marketing</b>"]
        lines += [f"• {e(r['product'])}: ROI {r['roi']:+.0%} "
                  f"({e(money(r['revenue'], ccy))} sales on {e(money(r['marketing'], ccy))} marketing)"
                  for r in ranked[:5]]
        lines.append(f"🏆 <b>{e(ranked[0]['product'])}</b> earns back the most.")
    if snap["unusual_bills"]:
        lines += ["", "<b>⚠️ Check these bills</b>"]
        lines += [f"• #{b['id']} {e(b['vendor_name'])}: {e(b['reason'])}" for b in snap["unusual_bills"][:5]]
    if snap["due_soon"]:
        lines += ["", "<b>⏰ Due soon</b>"]
        lines += [f"• #{d['id']} {e(d['vendor_name'])}: {e(money(d['total'], d['currency']))} "
                  f"due {e(d['due_date'])}" for d in snap["due_soon"][:5]]
    if snap["other_currencies"]:
        lines += ["", f"Other currencies not included: {e(', '.join(snap['other_currencies']))}"]
    lines += ["", "/tips for AI advice · /budget to add marketing spend"]
    return "\n".join(lines)


@restricted
async def cmd_insights(update: Update, context: ContextTypes.DEFAULT_TYPE):
    snap = await asyncio.to_thread(insights.snapshot, owner(update))
    if not snap.get("invoice_count"):
        await update.message.reply_text("No invoices yet. Send me a bill or invoice to get started.")
        return
    await reply_long(update, format_insights(snap), parse_mode=ParseMode.HTML)


@restricted
async def cmd_tips(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        tips = await run_blocking(update.effective_chat, insights.ai_tips, owner(update))
    except Exception as err:  # quota or network: say so instead of staying silent
        log.warning("AI tips failed: %s", err)
        tips = "Sorry, the AI is not available right now (the free daily limit may be used up). Try again later."
    await reply_long(update, tips)


BUDGET_USAGE = ("Usage: /budget &lt;product&gt; &lt;amount&gt; [YYYY-MM]\n"
                "e.g. <code>/budget Cotton Kurta 5000 2026-12</code> (month defaults to this month)")


@restricted
async def cmd_budget(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = list(context.args)
    month = date.today().strftime("%Y-%m")
    if args and re.fullmatch(r"\d{4}-\d{2}", args[-1]):
        month = args.pop()
    try:
        amount = float(args.pop().replace(",", "")) if args else None
    except ValueError:
        amount = None
    product = " ".join(args).strip()
    if not product or amount is None or amount <= 0:
        budgets = await asyncio.to_thread(database.list_budgets, owner(update))
        lines = [BUDGET_USAGE]
        if budgets:
            lines += ["", "<b>Your budgets</b>"]
            lines += [f"• {e(b['month'])} {e(b['product'])}: {e(money(b['amount'], b['currency']))}"
                      for b in budgets[:15]]
        await reply_long(update, "\n".join(lines), parse_mode=ParseMode.HTML)
        return
    try:
        await asyncio.to_thread(database.set_budget, product, month, amount, None, owner(update))
    except ValueError as err:
        await update.message.reply_text(f"Could not save that budget: {err}")
        return
    await update.message.reply_text(
        f"✅ Marketing budget for {product} in {month}: {amount:,.2f}. See /insights for its return."
    )


@restricted
async def cmd_direction(update: Update, context: ContextTypes.DEFAULT_TYPE):
    direction = "sale" if update.message.text.lstrip("/").lower().startswith("sale") else "purchase"
    invoice_id = parse_id(context)
    if invoice_id is None:
        await update.message.reply_text(f"Usage: /{direction} <invoice id>")
        return
    ok = await asyncio.to_thread(database.set_direction, invoice_id, direction, owner(update))
    await update.message.reply_text(
        f"Invoice #{invoice_id} is now a {direction}." if ok else f"Invoice #{invoice_id} not found."
    )


@restricted
async def cmd_business(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/business shows your name, /business <name> sets it, /business clear removes it."""
    user = owner(update)
    name = " ".join(context.args).strip()
    if not name:
        mine = await asyncio.to_thread(database.get_business_name, user)
        if mine:
            current = f"Your business: <b>{e(mine)}</b>"
        elif config.MY_BUSINESS_NAME:
            current = f"You haven't set one, so the default is used: <b>{e(config.MY_BUSINESS_NAME)}</b>"
        else:
            current = "You haven't set one, so every invoice counts as a purchase."
        await update.message.reply_text(
            current + "\n\nSet it to the name printed on invoices you send, e.g. "
            "<code>/business Navkar Garments</code>. Invoices where you're the seller then "
            "count as sales. <code>/business clear</code> removes it.",
            parse_mode=ParseMode.HTML,
        )
        return
    if name.lower() == "clear":
        name = ""
    await asyncio.to_thread(database.set_business_name, user, name)
    # Re-check saved invoices against the new name (free: a name match, no AI).
    changed = await asyncio.to_thread(database.retag_directions, user, name or None)
    head = f"✅ Your business is now <b>{e(name)}</b>." if name else "✅ Business name cleared."
    note = (f" {changed} saved invoice{'s' if changed != 1 else ''} changed between sale and purchase."
            if changed else "")
    await update.message.reply_text(head + note, parse_mode=ParseMode.HTML)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    log.error("Unhandled bot error", exc_info=context.error)


def main() -> None:
    if not config.TELEGRAM_BOT_TOKEN:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN in .env (create a bot with @BotFather).")
    database.init_db()
    if not config.TELEGRAM_ALLOWED_USERS:
        log.warning("TELEGRAM_ALLOWED_USERS is empty: anyone who finds the bot can use your Gemini quota.")

    # Concurrent updates so one slow invoice doesn't block other chats.
    app = Application.builder().token(config.TELEGRAM_BOT_TOKEN).concurrent_updates(4).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(CommandHandler("list", cmd_list))
    app.add_handler(CommandHandler("invoice", cmd_invoice))
    app.add_handler(CommandHandler("delete", cmd_delete))
    app.add_handler(CommandHandler("stats", cmd_stats))
    app.add_handler(CommandHandler("insights", cmd_insights))
    app.add_handler(CommandHandler("tips", cmd_tips))
    app.add_handler(CommandHandler("budget", cmd_budget))
    app.add_handler(CommandHandler(["sale", "purchase"], cmd_direction))
    app.add_handler(CommandHandler("business", cmd_business))
    app.add_handler(CallbackQueryHandler(on_delete_button, pattern=r"^(del:\d+|cancel)$"))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)

    log.info("Bot running (database: %s). Press Ctrl+C to stop.", database.backend())
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
