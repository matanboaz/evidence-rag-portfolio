"""Search baselines, rank fusion and optional local model adapters."""
import hashlib
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .io import write_json
from .language import detect_language, search_tokens
from .model import Chunk, Embedder, Hit, Reranker


def tokens(text: str) -> list[str]:
    return search_tokens(text)


def normalized(vector: Sequence[float]) -> list[float]:
    denom = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / denom for x in vector]


class HashEmbedder:
    """Keyless CPU baseline. Character n-grams are not neural embeddings."""
    identity = "char-ngram-hash-v2:512"

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        rows = []
        for text in texts:
            vector = [0.0] * 512
            for word in tokens(text):
                bounded = f"^{word}$"
                for width in (2, 3, 4):
                    for i in range(len(bounded) - width + 1):
                        feature = bounded[i:i + width].encode()
                        digest = hashlib.blake2s(feature, digest_size=2).digest()
                        key = int.from_bytes(digest, "big")
                        vector[key % len(vector)] += -1.0 if key & 512 else 1.0
            rows.append(normalized(vector))
        return rows


def _local_asset(path: Path) -> tuple[str, str]:
    path = path.resolve()
    files = [p for p in sorted(path.rglob("*")) if p.is_file() and not p.is_symlink()]
    if not path.is_dir() or not files:
        raise ValueError("provide a populated local model directory")
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(path).as_posix().encode())
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return str(path), digest.hexdigest()


class LocalSentenceEmbedder:
    def __init__(self, path: Path):
        from sentence_transformers import SentenceTransformer

        location, fingerprint = _local_asset(path)
        self.identity = "local-sentence-transformer:" + fingerprint
        self.model = SentenceTransformer(location, local_files_only=True, trust_remote_code=False)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return self.model.encode(list(texts), normalize_embeddings=True).tolist()


class LocalCrossEncoder:
    def __init__(self, path: Path):
        from sentence_transformers import CrossEncoder

        location, _ = _local_asset(path)
        self.model = CrossEncoder(location, local_files_only=True, trust_remote_code=False)

    def rank(self, query: str, candidates: Sequence[Hit]) -> list[Hit]:
        scores = self.model.predict([(query, x.chunk.text) for x in candidates])
        return sorted((Hit(hit.chunk, float(score), hit.collection)
                       for hit, score in zip(candidates, scores)), key=lambda hit: (-hit.score, hit.chunk.id))


class TokenCoverageReranker:
    """Deterministic lexical reranking fallback, not a cross-encoder."""
    def rank(self, query: str, candidates: Sequence[Hit]) -> list[Hit]:
        wanted = set(tokens(query))
        def score(hit: Hit) -> float:
            words = set(tokens(hit.chunk.text))
            return len(wanted & words) / max(1, len(wanted))
        return sorted(candidates, key=lambda hit: (-score(hit), -hit.score, hit.chunk.id))


def reciprocal_rank_fusion(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (item, _) in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class SearchIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None,
                 cache: Path | None = None, collection: str = "corpus"):
        import json

        if not chunks:
            raise ValueError("index has no text chunks")
        self.chunks = {c.id: c for c in chunks}
        if len(self.chunks) != len(chunks):
            raise ValueError("duplicate chunk IDs")
        inputs = {}
        for chunk in chunks:
            inputs.setdefault(chunk.source, []).append(chunk.text)
        self.languages = {source: detect_language("\n".join(parts)) for source, parts in inputs.items()}
        self.term_counts = [Counter(search_tokens(c.text, self.languages[c.source])) for c in chunks]
        self.doc_freq = Counter(word for counts in self.term_counts for word in counts)
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.embedder = embedder if embedder is not None else HashEmbedder()
        self.collection = collection
        fingerprint = hashlib.sha256(json.dumps([asdict(c) for c in chunks], ensure_ascii=False).encode()).hexdigest()
        key = {"schema": 1, "fingerprint": fingerprint, "embedding": self.embedder.identity}
        state = None
        if cache and cache.exists():
            try:
                state = json.loads(cache.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state = None
        vectors = state.get("vectors", []) if isinstance(state, dict) and state.get("key") == key else []
        if len(vectors) != len(chunks) or not all(isinstance(v, list) and v for v in vectors):
            vectors = self.embedder.encode([c.text for c in chunks])
            if cache:
                write_json(cache, {"key": key, "vectors": vectors})
        self.vectors = vectors

    def _lexical(self, query: str) -> list[tuple[str, float]]:
        counts = Counter(search_tokens(query, detect_language(query)))
        n = len(self.chunks)
        avg = sum(self.lengths) / n or 1
        output = []
        for ident, doc, length in zip(self.chunks, self.term_counts, self.lengths):
            score = 0.0
            for word in counts:
                if not doc[word]:
                    continue
                df = self.doc_freq[word]
                idf = math.log1p((n - df + 0.5) / (df + 0.5))
                value = doc[word]
                score += idf * value * 2.5 / (value + 1.5 * (0.25 + 0.75 * length / avg))
            if score > 0:
                output.append((ident, score))
        return sorted(output, key=lambda pair: (-pair[1], pair[0]))

    def _dense(self, query: str, minimum: float) -> list[tuple[str, float]]:
        q = self.embedder.encode([query])[0]
        if any(len(vector) != len(q) for vector in self.vectors):
            raise ValueError("vector dimensions changed; rebuild the index")
        return sorted(((ident, score) for ident, vector in zip(self.chunks, self.vectors)
                       if (score := sum(a * b for a, b in zip(q, vector))) >= minimum),
                      key=lambda pair: (-pair[1], pair[0]))

    def search(self, query: str, *, method: str = "hybrid", top_k: int = 5, pool: int = 20,
               minimum: float = 0.15, reranker: Reranker | None = None) -> list[Hit]:
        if not query.strip() or top_k <= 0 or pool < top_k:
            raise ValueError("provide a query and 0 < top-k <= pool")
        if method == "lexical":
            ranking = self._lexical(query)[:pool]
        elif method == "dense":
            ranking = self._dense(query, minimum)[:pool]
        elif method == "hybrid":
            ranking = reciprocal_rank_fusion([self._lexical(query)[:pool], self._dense(query, minimum)[:pool]])
        else:
            raise ValueError("unknown retrieval method")
        hits = [Hit(self.chunks[ident], score, self.collection) for ident, score in ranking[:pool]]
        return (reranker.rank(query, hits) if reranker and hits else hits)[:top_k]
