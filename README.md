# AI-Powered Invoice Processing System

**[Try the live demo](https://smart-invoice-ocr.streamlit.app/)** · [Project page](https://ishanjhaveri0ml.github.io/ai-invoice-processor/) · [Sample invoices to try](samples/)

> The live demo runs on free tiers with sample data only. It may take ~30 s to wake up, and daily usage is capped.

Extracts, summarizes and stores invoice data from **PDFs, images and CSVs** using OCR
(pytesseract), LangChain and Google Gemini (free tier). A RAG pipeline answers financial questions over
the stored invoices. Results live in **Neon Postgres** (free tier) or local SQLite. You can use
it from a **Telegram bot**, a **Streamlit UI** or a **Flask API**.

```
Telegram / Streamlit / Flask
        │ file
        ▼
text_extraction ─► llm (structured extraction + summary) ─► database (Neon Postgres | SQLite)
  PDF text layer / OCR                                         │
  image OCR                                    rag (embeddings + Gemini) ◄┘
  CSV
```

## Setup

1. Install Tesseract OCR (Windows: https://github.com/UB-Mannheim/tesseract/wiki).
2. Create a virtual environment and install the packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Get a free Gemini API key at https://aistudio.google.com/apikey.
4. Copy `.env.example` to `.env`, then fill in `GOOGLE_API_KEY` and, if Tesseract isn't on
   PATH, `TESSERACT_CMD`.

### Database: Neon Postgres (free) with SQLite fallback

1. Sign up at https://neon.tech (free plan: 0.5 GB). Create a project.
2. On the dashboard click **Connect** and copy the **pooled** connection string. It looks like
   `postgresql://user:pass@ep-xxx-pooler.region.aws.neon.tech/neondb?sslmode=require`.
3. Put it in `.env` as `DATABASE_URL=...`. The tables are created automatically on first run.
4. Optional: copy your existing local invoices into Neon with
   `python migrate_sqlite_to_postgres.py`. It is safe to re-run.

Rules:
- If `DATABASE_URL` is empty, the app uses the local SQLite file `INVOICE_DB_PATH`
  (`invoices.db`).
- If `DB_FALLBACK_TO_SQLITE=true` and Neon can't be reached at startup, the app logs a warning
  and uses SQLite for that run. Invoices saved during that run stay in the local file. Run the
  migration script later to copy them to Neon.
- Neon free projects suspend when idle. The first request after a pause can take a second or
  two while the project wakes up.

### Telegram bot

1. In Telegram, message **@BotFather** and send `/newbot`. Copy the token into `.env` as
   `TELEGRAM_BOT_TOKEN=...`.
2. Recommended: make the bot private. Put your numeric Telegram id in
   `TELEGRAM_ALLOWED_USERS`. If you're not on the list, the bot replies with your id.
   Otherwise anyone who finds the bot can use up your Gemini quota.
3. Run `python telegram_bot.py`. It uses long polling, so you don't need a public URL. Keep it
   running on your PC or on a small server.

In the bot:
- Send a bill or invoice as a **photo**, a **PDF**, an **image file** or a **CSV**. Photos sent
  "as file" OCR better because Telegram compresses normal photos.
- Ask any question in plain text, for example *"How much did I spend with Acme in March?"*.
- Commands: `/list [vendor]`, `/invoice <id>`, `/delete <id>`, `/stats`, `/help`.
- Each Telegram user sees only their own invoices. The Streamlit UI and Flask API show every
  invoice (admin view).

PDFs that have a text layer are read directly. Scanned pages are rendered with PyMuPDF and
OCR'd, so Poppler isn't needed.

## Free tier notes

- The free tier has per-minute and per-day request limits. Each processed invoice uses one
  model call. Each question uses one model call plus embedding calls for any invoices not yet
  indexed. Brief rate-limit errors are retried automatically.
- Free-tier models are often overloaded ("503 high demand"). When that happens the app
  switches to `GEMINI_FALLBACK_MODEL` (a lighter model) for that request.
- On the free tier Google may use prompts and responses to improve its products. Don't
  upload invoices containing sensitive data.
- If Google retires `gemini-3.8-flash` from the free tier, set `GEMINI_MODEL` in `.env` to
  a current free model listed at https://ai.google.dev/gemini-api/docs/models.

## Run

| Component | Command | URL |
|---|---|---|
| Streamlit UI | `streamlit run streamlit_app.py` | http://localhost:8501 |
| Flask API | `python api.py` | http://127.0.0.1:5000 |
| Telegram bot | `python telegram_bot.py` (or double-click `start_bot.bat` on Windows) | your bot in Telegram |

## Public demo mode

To host the Streamlit UI publicly (e.g. on Streamlit Community Cloud), set `DEMO_MODE=true`. Use a
**separate database** for it (for example a Neon branch that holds only sample data), because the web
UI shows every invoice. In demo mode:

- a notice asks visitors not to upload real documents
- the Delete button is hidden, so the sample data stays intact
- uploads are capped per day for all visitors (`DEMO_DAILY_UPLOAD_LIMIT`, default 20)
- questions are capped per browser session (`DEMO_SESSION_QUESTION_LIMIT`, default 10)

`packages.txt` installs Tesseract on Streamlit Community Cloud. The `samples/` folder has fictional
invoices (PDF, photo, CSV) to try the app with.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/invoices?vendor=&date_from=&date_to=&limit=&offset=` | List/filter invoices |
| GET | `/invoices/<id>?raw_text=true` | One invoice with its line items |
| POST | `/invoices` (multipart `file`) | Process and store a new invoice |
| DELETE | `/invoices/<id>` | Delete an invoice |
| GET | `/stats` | Counts, totals by currency, top vendors |
| POST | `/query` `{"question": "..."}` | RAG answer plus the source invoice ids |

```
curl -F "file=@invoice.pdf" http://127.0.0.1:5000/invoices
curl -X POST -H "Content-Type: application/json" -d "{\"question\":\"Total spend with Acme?\"}" http://127.0.0.1:5000/query
```

## Layout

```
invoice_processor/
  config.py           env settings
  text_extraction.py  PDF / image OCR / CSV -> text
  llm.py              Pydantic schema + LangChain structured extraction
  database.py         Postgres/SQLite schema and queries (SQLAlchemy Core)
  rag.py              vector index + Gemini answers over invoices
  pipeline.py         end-to-end process_invoice()
api.py                Flask API
streamlit_app.py      Streamlit UI
telegram_bot.py       Telegram bot (upload, ask, list/view/delete, stats)
migrate_sqlite_to_postgres.py   copy invoices.db into Neon
```
