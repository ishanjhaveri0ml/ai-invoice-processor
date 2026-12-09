"""Telegram bot: upload bills/invoices, ask questions, list/view/delete, stats.

Run: python telegram_bot.py   (long polling; no public URL needed)
Each Telegram user only sees their own invoices (stored with user_id "tg:<telegram id>").
"""
import asyncio
import html
import logging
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

from invoice_processor import config, database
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
    app.add_handler(CallbackQueryHandler(on_delete_button, pattern=r"^(del:\d+|cancel)$"))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)

    log.info("Bot running (database: %s). Press Ctrl+C to stop.", database.backend())
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
