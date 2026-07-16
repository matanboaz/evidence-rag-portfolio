"""Collection management, indexing and export for CLI and UI callers."""
import re
from dataclasses import asdict
from pathlib import Path

from .ingest import chunk_pages, ingest
from .io import member, read_json, write_json
from .language import detect_language
from .model import Chunk, Embedder, Page
from .retrieval import SearchIndex


class Workspace:
    def __init__(self, root: Path):
        self.root = root

    def _file(self, collection: str, artifact: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", collection):
            raise ValueError("collection IDs must be 1-64 ASCII letters, numbers, underscores or hyphens")
        return member(self.root, f"collections/{collection}/{artifact}.json")

    def ingest(self, source: Path, collection: str, *, append: bool = False) -> dict:
        path = self._file(collection, "pages")
        current = [Page(**item) for item in read_json(path)] if append and path.is_file() else []
        incoming = ingest(source)
        known = {p.source for p in current}
        added = [page for page in incoming if page.source not in known]
        self._save_pages(collection, current + added)
        return {"pages": len(added), "sources": len({p.source for p in added}),
                "skipped": sorted({p.source for p in incoming} & known),
                "language_profiles": {name: asdict(detect_language("\n".join(p.text for p in added
                    if p.source == name))) for name in sorted({p.source for p in added})}}

    def _save_pages(self, collection: str, pages: list[Page]) -> None:
        write_json(self._file(collection, "pages"), [asdict(p) for p in pages])
        for suffix in ("chunks", "vectors"):
            self._file(collection, suffix).unlink(missing_ok=True)

    def index(self, collection: str, embedder: Embedder | None, *, size: int = 100, overlap: int = 16) -> int:
        pages = [Page(**row) for row in read_json(self._file(collection, "pages"))]
        chunks = chunk_pages(pages, size, overlap)
        SearchIndex(chunks, embedder, self._file(collection, "vectors"), collection)
        write_json(self._file(collection, "chunks"), [asdict(c) for c in chunks])
        return len(chunks)

    def searcher(self, collection: str, embedder: Embedder | None) -> SearchIndex:
        path = self._file(collection, "chunks")
        if not path.is_file():
            raise ValueError("collection is not indexed; run index first")
        return SearchIndex([Chunk(**row) for row in read_json(path)], embedder,
                           self._file(collection, "vectors"), collection)

    def sources(self, collection: str) -> list[str]:
        return sorted({row["source"] for row in read_json(self._file(collection, "pages"))})

    def metadata(self, collection: str, source: str) -> dict:
        pages = [row for row in read_json(self._file(collection, "pages")) if row["source"] == source]
        if not pages:
            raise ValueError("source not indexed in this collection")
        return {"source": source, "title": pages[0].get("title") or Path(source).stem,
                "pages": [row["number"] for row in pages],
                "language_profile": asdict(detect_language("\n".join(row["text"] for row in pages)))}

    def remove_source(self, collection: str, source: str, *, confirm: bool) -> None:
        if not confirm:
            raise ValueError("source removal requires confirmation; the original PDF/TXT is not touched")
        pages = [Page(**row) for row in read_json(self._file(collection, "pages"))]
        remaining = [page for page in pages if page.source != source]
        if len(remaining) == len(pages):
            raise ValueError("source not indexed in this collection")
        self._save_pages(collection, remaining)

    def add_history(self, collection: str, record: dict) -> None:
        path = self._file(collection, "history")
        write_json(path, [record] + (read_json(path) if path.is_file() else []))

    def history(self, collection: str) -> list[dict]:
        path = self._file(collection, "history")
        return read_json(path) if path.is_file() else []

    def remove_history(self, collection: str, index: int | None, *, confirm: bool) -> None:
        if not confirm:
            raise ValueError("history removal requires confirmation")
        rows = self.history(collection)
        if index is not None and not 1 <= index <= len(rows):
            raise ValueError("history entry does not exist")
        if index is not None:
            del rows[index - 1]
        write_json(self._file(collection, "history"), rows if index is not None else [])
