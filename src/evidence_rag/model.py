"""Portable data records and small contracts for adapters."""
from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class Page:
    source: str
    number: int
    text: str
    title: str = ""


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    collection: str = "corpus"


class Embedder(Protocol):
    identity: str

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def rank(self, query: str, candidates: Sequence[Hit]) -> list[Hit]: ...


class Generator(Protocol):
    identity: str

    def generate(self, prompt: str) -> dict: ...
