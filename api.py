"""Flask REST API for querying (and optionally uploading) invoices.

Run: python api.py   (serves on http://127.0.0.1:5000)
"""
from flask import Flask, jsonify, request

from invoice_processor import database, insights
from invoice_processor.pipeline import process_invoice
from invoice_processor.rag import get_rag
from invoice_processor.text_extraction import UnsupportedFileError

app = Flask(__name__)
database.init_db()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/invoices")
def list_invoices():
    try:
        limit = min(int(request.args.get("limit", 100)), 1000)
        offset = int(request.args.get("offset", 0))
    except ValueError:
        return {"error": "limit and offset must be integers"}, 400
    return jsonify(
        database.list_invoices(
            vendor=request.args.get("vendor"),
            date_from=request.args.get("date_from"),
            date_to=request.args.get("date_to"),
            limit=limit,
            offset=offset,
        )
    )


@app.get("/invoices/<int:invoice_id>")
def get_invoice(invoice_id: int):
    include_raw = request.args.get("raw_text", "false").lower() == "true"
    invoice = database.get_invoice(invoice_id, include_raw_text=include_raw)
    if invoice is None:
        return {"error": "invoice not found"}, 404
    return jsonify(invoice)


@app.delete("/invoices/<int:invoice_id>")
def delete_invoice(invoice_id: int):
    if not database.delete_invoice(invoice_id):
        return {"error": "invoice not found"}, 404
    return "", 204


@app.post("/invoices")
def upload_invoice():
    file = request.files.get("file")
    if file is None or not file.filename:
        return {"error": "send the invoice as multipart form field 'file'"}, 400
    try:
        invoice = process_invoice(file.filename, file.read())
    except UnsupportedFileError as e:
        return {"error": str(e)}, 415
    except ValueError as e:
        return {"error": str(e)}, 422
    return jsonify(invoice), 201


@app.get("/stats")
def stats():
    return jsonify(database.stats())


@app.get("/insights")
def insights_view():
    """Spending by category, sales by product, marketing returns, unusual and due bills."""
    return jsonify(insights.snapshot())


@app.post("/budgets")
def add_budget():
    """JSON {product, month: 'YYYY-MM', amount, currency?} sets a marketing budget."""
    body = request.get_json(silent=True) or {}
    try:
        database.set_budget(str(body.get("product") or ""), str(body.get("month") or ""),
                            float(body["amount"]), body.get("currency"))
    except (KeyError, TypeError, ValueError) as e:
        return {"error": f"Need product, month (YYYY-MM) and amount: {e}"}, 400
    return {"ok": True}, 201


@app.post("/query")
def query():
    body = request.get_json(silent=True) or {}
    question = (body.get("question") or "").strip()
    if not question:
        return {"error": "JSON body must include 'question'"}, 400
    return jsonify(get_rag().ask(question))


if __name__ == "__main__":
    app.run(debug=False)
