from __future__ import annotations

import io
import re


def extract_from_pdf(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("缺少 pypdf，请运行 pip install -r requirements.txt") from exc

    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return clean_imported_text("\n".join(pages))


def extract_from_docx(file_bytes: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("缺少 python-docx，请运行 pip install -r requirements.txt") from exc

    document = Document(io.BytesIO(file_bytes))
    parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return clean_imported_text("\n".join(parts))


def extract_from_txt(file_bytes: bytes) -> str:
    for encoding in ("utf-8", "gb18030", "utf-16"):
        try:
            return clean_imported_text(file_bytes.decode(encoding))
        except UnicodeDecodeError:
            continue
    return clean_imported_text(file_bytes.decode("utf-8", errors="ignore"))


def extract_from_upload(filename: str, file_bytes: bytes) -> str:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "pdf":
        return extract_from_pdf(file_bytes)
    if suffix == "docx":
        return extract_from_docx(file_bytes)
    if suffix in {"txt", "md", "csv"}:
        return extract_from_txt(file_bytes)
    raise RuntimeError("暂不支持该文件类型，请上传 PDF、DOCX、TXT、MD 或 CSV 文件。")


def extract_from_url(url: str, timeout: int = 20) -> str:
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("缺少 requests/beautifulsoup4，请运行 pip install -r requirements.txt") from exc

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or response.encoding

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "form", "nav", "footer", "header"]):
        tag.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    main = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = [p.get_text(" ", strip=True) for p in main.find_all(["h1", "h2", "h3", "p", "li"])]
    text = "\n".join([title, *paragraphs])
    return clean_imported_text(text)


def clean_imported_text(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", str(text or ""))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
