"""Tag invoices saved before insights existed: sale or purchase, spending category, products.

Run:  python backfill_tags.py              (tags up to 10 invoices, then stops)
      python backfill_tags.py --limit 5    (fewer AI requests)
      python backfill_tags.py --no-ai      (free: names only, no categories)
      python backfill_tags.py --dry-run    (show what would change, save nothing)

Sale or purchase comes from MY_BUSINESS_NAME and needs no AI. Category and product names
use one request per invoice on the cheaper fallback model, so run it again on another day
if the free limit runs out. Already-tagged invoices are skipped, so re-running is safe.
"""
import argparse
import logging
from typing import Optional

from pydantic import BaseModel, Field

from invoice_processor import config, database
from invoice_processor.llm import Category, _gemini, guess_direction

logging.basicConfig(level=logging.WARNING)


class Tags(BaseModel):
    category: Optional[Category] = Field(
        None, description="Main spending category of the invoice (what the money is for)."
    )
    products: list[str] = Field(
        default_factory=list,
        description="One short normalised product name per line item, same order and count, "
        "without size, colour, SKU or batch details (e.g. 'Cotton Kurta (M, Indigo)' -> 'Cotton Kurta').",
    )


PROMPT = (
    "Tag this invoice. Our business is {business}. Line items, in order:\n{items}\n\n"
    "Invoice text (may be OCR noise):\n{text}"
)


def ai_tags(model, inv: dict) -> Tags:
    items = "\n".join(f"{i + 1}. {d}" for i, d in enumerate(inv["line_items"])) or "(none)"
    return model.invoke(PROMPT.format(
        business=config.MY_BUSINESS_NAME or "unknown", items=items,
        text=(inv.get("raw_text") or "")[:4000],  # a short excerpt keeps the request small
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=10, help="most AI requests this run (default 10)")
    parser.add_argument("--no-ai", action="store_true", help="no AI: use line descriptions as product names")
    parser.add_argument("--dry-run", action="store_true", help="print changes without saving")
    args = parser.parse_args()

    database.init_db()
    print(f"Database: {database.backend()}")
    if not config.MY_BUSINESS_NAME:
        print("Note: MY_BUSINESS_NAME is not set in .env, so every old invoice stays a purchase.")

    todo = database.untagged_invoices()
    if not todo:
        print("Nothing to do: every invoice is already tagged.")
        return
    print(f"{len(todo)} invoice(s) need tags.")

    model = None if args.no_ai else _gemini(config.GEMINI_FALLBACK_MODEL, 2).with_structured_output(Tags)
    used = 0
    for inv in todo:
        direction = guess_direction(inv["vendor_name"], inv["customer_name"], inv["direction"])
        category, products = inv["category"], list(inv["line_items"])
        if model is not None:
            if used >= args.limit:
                print(f"Stopped after {used} AI requests. Run again to tag the rest.")
                break
            used += 1
            try:
                tags = ai_tags(model, inv)
            except Exception as e:  # quota used up or network trouble: keep what we have
                print(f"#{inv['id']}: AI request failed ({type(e).__name__}). Run again later.")
                break
            category = category or tags.category or "Other"  # "Other" so it isn't asked again
            if len(tags.products) == len(products):
                products = tags.products
        if direction == "sale":
            category = None  # categories describe spending only
        print(f"#{inv['id']} {inv['vendor_name']}: {direction}, {category or '-'}, "
              f"products: {', '.join(products) or '-'}")
        if not args.dry_run:
            database.update_tags(inv["id"], direction, category, products)
    if args.dry_run:
        print("Dry run: nothing was saved.")


if __name__ == "__main__":
    main()
