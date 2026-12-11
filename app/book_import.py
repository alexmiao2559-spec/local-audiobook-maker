from __future__ import annotations

from pathlib import Path


SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".epub"}


class BookImportError(RuntimeError):
    pass


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise BookImportError(f"Unsupported file type: {ext}")
    if ext == ".txt":
        return _extract_txt(path)
    if ext == ".pdf":
        return _extract_pdf(path)
    if ext == ".docx":
        return _extract_docx(path)
    if ext == ".epub":
        return _extract_epub(path)
    raise BookImportError(f"Unsupported file type: {ext}")


def _extract_txt(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "big5"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise BookImportError("Could not decode text file. Try saving it as UTF-8.")


def _extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise BookImportError("pypdf is not installed.") from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
        else:
            pages.append(f"\n[Page {index}: no extractable text]\n")
    return "\n\n".join(pages)


def _extract_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise BookImportError("python-docx is not installed.") from exc

    doc = Document(str(path))
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _extract_epub(path: Path) -> str:
    try:
        import ebooklib
        from bs4 import BeautifulSoup
        from ebooklib import epub
    except ImportError as exc:
        raise BookImportError("ebooklib and beautifulsoup4 are required for EPUB files.") from exc

    book = epub.read_epub(str(path))
    sections: list[str] = []
    for item in book.get_items():
        if item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        soup = BeautifulSoup(item.get_content(), "html.parser")
        text = soup.get_text("\n")
        if text.strip():
            sections.append(text)
    return "\n\n".join(sections)
