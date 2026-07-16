"""Ingest document collections and review boundaries in compound PDFs."""
import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from io import BytesIO

from .io import member, read_json, write_json
from .model import Chunk, Page


@dataclass(frozen=True)
class Boundary:
    title: str
    start: int
    end: int
    confidence: float = 1.0


def load_pages(path: Path, source: str | None = None) -> list[Page]:
    source = source or path.name
    if path.suffix.lower() == ".txt":
        return [Page(source, 1, path.read_text(encoding="utf-8-sig"), path.stem)]
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        title = str((reader.metadata and reader.metadata.title) or path.stem)
        return [Page(source, i, page.extract_text() or "", title)
                for i, page in enumerate(reader.pages, 1)]
    raise ValueError("supported inputs: PDF or UTF-8 text")


def ingest(path: Path) -> list[Page]:
    if not path.exists():
        raise ValueError("document input does not exist")
    if path.is_file():
        pages = load_pages(path)
    else:
        pages = [page for item in sorted(path.rglob("*"))
                 if item.is_file() and not item.is_symlink() and item.suffix.lower() in {".pdf", ".txt"}
                 for page in load_pages(item, item.relative_to(path).as_posix())]
    if not any(page.text.strip() for page in pages):
        raise ValueError("no extractable text; scanned PDFs need OCR before indexing")
    return pages


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def parse_catalog(text: str) -> list[str]:
    """Accept numbered lists, title-only lines, and catalogue author markers."""
    titles = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+\s*[.)\-:]|[•*\-])\s*", "", line).strip()
        line = re.sub(r"^(?:title|כותרת)\s*:\s*", "", line, flags=re.I)
        line = re.split(r"\s+/\s+|\s+\|\s+|\s*;(?:author|מחבר)\s*:", line, maxsplit=1)[0]
        if line:
            titles.append(line.strip())
    return titles


def propose_boundaries(pages: list[Page], titles: list[str]) -> list[Boundary]:
    if not pages:
        raise ValueError("no pages to segment")
    if not titles:
        return [Boundary(pages[0].source, 1, len(pages), 0.0)]
    candidates = []
    next_page = 1
    for title in titles:
        scores = []
        target = fold(title)
        for page in pages[next_page - 1:]:
            lines = [fold(x.strip()) for x in page.text.splitlines() if x.strip()][:10]
            near = max((SequenceMatcher(None, target, line).ratio() for line in lines), default=0)
            scores.append((near, page.number))
        if not scores:
            break
        score, start = max(scores, key=lambda x: (x[0], -x[1]))
        if score < 0.55:
            continue
        candidates.append((title, start, score))
        next_page = start + 1
    if not candidates:
        return [Boundary(pages[0].source, 1, len(pages), 0.0)]
    return [Boundary(title, start, candidates[i + 1][1] - 1 if i + 1 < len(candidates) else len(pages), score)
            for i, (title, start, score) in enumerate(candidates)]


def validate_boundaries(rows: list[Boundary], n_pages: int) -> None:
    if not rows:
        raise ValueError("no boundaries supplied")
    previous_end = 0
    for row in rows:
        if not row.title.strip() or not (previous_end < row.start <= row.end <= n_pages):
            raise ValueError("boundaries must be ordered, valid, and non-overlapping")
        previous_end = row.end


def split_pdf(path: Path, approved: Path, out: Path) -> dict:
    from pypdf import PdfReader, PdfWriter

    rows = [Boundary(**row) for row in read_json(approved)]
    reader = PdfReader(path)
    validate_boundaries(rows, len(reader.pages))
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, row in enumerate(rows, 1):
        name = f"section-{i:03}.pdf"
        writer = PdfWriter()
        for j in range(row.start - 1, row.end):
            writer.add_page(reader.pages[j])
        with member(out, name).open("wb") as handle:
            writer.write(handle)
        entries.append({**asdict(row), "file": name})
    payload = {"schema": 1, "source": path.name, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "page_count": len(reader.pages), "sections": entries}
    write_json(out / "manifest.json", payload)
    return payload


def validate_manifest(path: Path) -> dict:
    from pypdf import PdfReader

    manifest = read_json(path)
    if manifest.get("schema") != 1:
        raise ValueError("unsupported manifest schema")
    rows = [Boundary(**{k: v for k, v in item.items() if k != "file"}) for item in manifest["sections"]]
    validate_boundaries(rows, manifest["page_count"])
    for row, spec in zip(rows, manifest["sections"]):
        pdf = member(path.parent, spec["file"])
        if not pdf.is_file() or len(PdfReader(pdf).pages) != row.end - row.start + 1:
            raise ValueError("manifest does not match the generated PDF sections")
    return manifest


def chunk_pages(pages: list[Page], size: int = 100, overlap: int = 16) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("chunk size must be positive and larger than overlap")
    result = []
    for page in pages:
        words = page.text.split()
        for offset in range(0, len(words), size - overlap):
            text = " ".join(words[offset:offset + size])
            digest = hashlib.sha256(f"{page.source}\0{page.number}\0{offset}\0{text}".encode()).hexdigest()[:20]
            result.append(Chunk(digest, page.source, page.number, text))
            if offset + size >= len(words):
                break
    return result


def extract_source_page(path: Path, page: int) -> bytes:
    """Return exactly the requested PDF page from an explicitly supplied original."""
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(path)
    if not 1 <= page <= len(reader.pages):
        raise ValueError("source page does not exist")
    output = BytesIO()
    writer = PdfWriter()
    writer.add_page(reader.pages[page - 1])
    writer.write(output)
    return output.getvalue()
