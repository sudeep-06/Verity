"""Document loading (URL, PDF, TXT, Markdown) and chunking."""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

MAX_DOWNLOAD_BYTES = 60 * 1024 * 1024
USER_AGENT = "Mozilla/5.0 (compatible; VerityCorrectiveRAG/2.0)"


class IngestError(Exception):
    """Raised when a source cannot be loaded or has no usable text."""


@dataclass
class LoadedPage:
    page: int | None
    text: str


@dataclass
class LoadedDocument:
    title: str
    source: str
    kind: str  # "web" | "pdf" | "file"
    pages: list[LoadedPage] = field(default_factory=list)


@dataclass
class Chunk:
    index: int
    page: int | None
    text: str


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_HSPACE = re.compile(r"[ \t]+")


def clean_text(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HSPACE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, max_chars: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping chunks of at most about max_chars characters."""
    text = (text or "").strip()
    if not text:
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    overlap = max(0, min(overlap, max_chars - 1))

    units = [unit.strip() for unit in _SENTENCE_SPLIT.split(text) if unit and unit.strip()]

    # Break very long units (tables, OCR runs) into readable pieces.
    pieces: list[str] = []
    step = max(1, max_chars - overlap)
    for unit in units:
        if len(unit) <= max_chars:
            pieces.append(unit)
            continue
        start = 0
        while len(unit) - start > max_chars:
            pieces.append(unit[start : start + max_chars].strip())
            start += step
        rest = unit[start:].strip()
        if rest:
            pieces.append(rest)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
            continue
        candidate = f"{current} {piece}"
        if len(candidate) <= max_chars:
            current = candidate
            continue
        chunks.append(current)
        if overlap > 0:
            tail = current[-overlap:]
            space = tail.find(" ")
            if 0 <= space < len(tail) - 1:
                tail = tail[space + 1 :]
            current = f"{tail} {piece}".strip()
            if len(current) > max_chars:
                chunks.append(current[:max_chars].strip())
                current = current[max_chars:].strip()
        else:
            current = piece

    if current.strip():
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def chunk_document(
    document: LoadedDocument, max_chars: int = 800, overlap: int = 120
) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for page in document.pages:
        for piece in chunk_text(page.text, max_chars=max_chars, overlap=overlap):
            chunks.append(Chunk(index=index, page=page.page, text=piece))
            index += 1
    return chunks


def _title_from_url(url: str) -> str:
    try:
        parsed = urlparse(url)
        name = unquote(Path(parsed.path).name).strip()
    except Exception:  # noqa: BLE001
        name = ""
    if not name:
        name = (urlparse(url).netloc if "://" in url else "") or url
    return name[:120] or "Web document"


def _extract_pdf(data: bytes, fallback_title: str) -> tuple[str, list[tuple[int, str]]]:
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001 - library raises many types
        raise IngestError(f"Could not read the PDF: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        try:
            result = reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise IngestError("This PDF is password protected.") from exc
        if not result:
            raise IngestError("This PDF is password protected.")

    title = fallback_title
    try:
        meta_title = reader.metadata.title if reader.metadata else None
    except Exception:  # noqa: BLE001
        meta_title = None
    if meta_title and str(meta_title).strip():
        title = str(meta_title).strip()[:200]

    pages: list[tuple[int, str]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - skip unreadable pages
            raw = ""
        text = clean_text(raw)
        if text:
            pages.append((page_number, text))

    if not pages:
        raise IngestError(
            "No selectable text found in the PDF. Scanned PDFs need OCR before upload."
        )
    return title, pages


def html_to_document(html_text: str, source_url: str) -> LoadedDocument:
    """Extract the readable text and title from an HTML page."""
    soup = BeautifulSoup(html_text or "", "html.parser")
    title = source_url
    if soup.title is not None:
        title_text = " ".join(soup.title.get_text(" ", strip=True).split())
        if title_text:
            title = title_text[:200]
    for tag in soup(["script", "style", "noscript", "svg", "form", "nav", "footer", "header"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    text = clean_text(root.get_text("\n"))
    if not text:
        raise IngestError("No readable text could be extracted from the web page.")
    return LoadedDocument(
        title=title, source=source_url, kind="web", pages=[LoadedPage(page=None, text=text)]
    )


def load_url(url: str) -> LoadedDocument:
    """Download and parse a URL (HTML page or PDF)."""
    url = (url or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        raise IngestError("Enter a valid http:// or https:// URL.")
    try:
        response = requests.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
    except requests.RequestException as exc:
        raise IngestError(f"Could not download the URL: {exc}") from exc
    if response.status_code >= 400:
        raise IngestError(f"Could not download the URL (HTTP {response.status_code}).")

    content = response.content or b""
    if len(content) > MAX_DOWNLOAD_BYTES:
        raise IngestError("The document is too large to index (limit 60 MB).")
    if not content:
        raise IngestError("The URL returned an empty response.")

    headers = response.headers or {}
    content_type = str(headers.get("Content-Type") or "").lower() if hasattr(headers, "get") else ""
    clean_url = url.lower().split("?")[0]
    is_pdf = (
        "pdf" in content_type
        or clean_url.endswith(".pdf")
        or content[:4] == b"%PDF"
    )
    if is_pdf:
        title, pages = _extract_pdf(content, fallback_title=_title_from_url(url))
        return LoadedDocument(
            title=title,
            source=url,
            kind="pdf",
            pages=[LoadedPage(page=number, text=text) for number, text in pages],
        )

    raw_text = response.text if hasattr(response, "text") else content.decode("utf-8", errors="replace")
    head = (raw_text or "")[:3000].lower()
    looks_html = (
        "html" in content_type
        or "<!doctype html" in head
        or "<html" in head
        or "<body" in (raw_text or "")[:8000].lower()
    )
    if looks_html:
        return html_to_document(raw_text, url)
    text = clean_text(raw_text)
    if not text:
        raise IngestError("No text could be extracted from the URL.")
    return LoadedDocument(
        title=_title_from_url(url),
        source=url,
        kind="web",
        pages=[LoadedPage(page=None, text=text)],
    )


def load_uploaded(filename: str, data: bytes) -> LoadedDocument:
    """Parse an uploaded PDF, TXT or Markdown file held in memory."""
    filename = str(filename or "document")
    extension = os.path.splitext(filename)[1].lower()
    if not data:
        raise IngestError("The file is empty.")
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise IngestError("The file is too large to index (limit 60 MB).")

    if extension == ".pdf":
        title, pages = _extract_pdf(data, fallback_title=filename)
        return LoadedDocument(
            title=title or filename,
            source=filename,
            kind="pdf",
            pages=[LoadedPage(page=number, text=text) for number, text in pages],
        )
    if extension in (".txt", ".md", ".markdown"):
        text = clean_text(data.decode("utf-8", errors="replace"))
        if not text:
            raise IngestError("No text could be extracted from the file.")
        return LoadedDocument(
            title=filename, source=filename, kind="file", pages=[LoadedPage(page=None, text=text)]
        )
    raise IngestError("Unsupported file type. Upload a PDF, TXT or Markdown file.")
