"""Turn PDFs, images and CSVs into plain text for the LLM."""
import io
from pathlib import Path

import pandas as pd
import pytesseract
from PIL import Image

from . import config

if config.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SUPPORTED_EXTS = IMAGE_EXTS | {".pdf", ".csv"}


class UnsupportedFileError(ValueError):
    pass


def source_type(file_name: str) -> str:
    ext = Path(file_name).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext == ".csv":
        return "csv"
    if ext in IMAGE_EXTS:
        return "image"
    raise UnsupportedFileError(
        f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTS))}"
    )


def ocr_image(image: Image.Image) -> str:
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    return pytesseract.image_to_string(image)


def extract_from_image(data: bytes) -> str:
    return ocr_image(Image.open(io.BytesIO(data)))


def extract_from_pdf(data: bytes) -> str:
    """Use the PDF's text layer; OCR any page that has none (scanned pages)."""
    import fitz  # pymupdf

    pages = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            text = page.get_text().strip()
            if len(text) < config.MIN_PDF_TEXT_CHARS:
                pix = page.get_pixmap(dpi=300)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text = ocr_image(img).strip()
            pages.append(text)
    return "\n\n--- page break ---\n\n".join(pages)


def extract_from_csv(data: bytes) -> str:
    df = pd.read_csv(io.BytesIO(data))
    return df.to_csv(index=False)


def extract_text(file_name: str, data: bytes) -> tuple[str, str]:
    """Return (source_type, text) for an uploaded file."""
    kind = source_type(file_name)
    if kind == "pdf":
        text = extract_from_pdf(data)
    elif kind == "csv":
        text = extract_from_csv(data)
    else:
        text = extract_from_image(data)
    if not text.strip():
        raise ValueError(f"No text could be extracted from {file_name}")
    return kind, text
