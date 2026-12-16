# Evidence RAG: multilingual retrieval you can inspect

Search the **same corpus in Hebrew, English, and a mix of the two**, see the exact passages behind a result, and measure where retrieval fails. Evidence RAG grew out of a university project for studying long PDF collections. It takes your own PDF or UTF-8 text instead of bundling the university corpus.

The original university project started in July 2026. This separate portfolio edition adds a reproducible multilingual demo and retrieval benchmark. No original university data is included.

The included example is invented. The default demo runs on CPU with no model account or API key. It displays excerpts, not LLM-generated or translated answers. Optional local and explicitly enabled online models generate cited answers from selected passages.

![Mixed-language demo](docs/images/demo-mixed.png)

## Run the bilingual demo

```console
python -m pip install .
python -m evidence_rag demo --output-dir work/demo
```

| Query | Result in the included run |
| --- | --- |
| `When does the river gauge trigger a flood alert?` | The English source passage describes two consecutive readings above the threshold. |
| `מתי נשלחת התראה על הצפה בנחל?` | The Hebrew source passage gives the corresponding rule, in Hebrew. |
| `לפי המסמך, when does the technician turn on quiet mode during calibration?` | A single mixed-language source describes using quiet mode only during calibration. |

All three questions query a single index. `answers.json` records source and page for each excerpt; `benchmark.json` records methods, per-language counts, latency, and failed queries. Use `--help` on any command. From a checked-out source tree, the optional local GUI starts with `python -m pip install ".[ui]"`, then `python -m streamlit run src/evidence_rag/ui.py`.

| English demo | Hebrew demo |
| --- | --- |
| ![English demo](docs/images/demo-en.png) | ![Hebrew demo](docs/images/demo-he.png) |

## What the benchmark shows

This is a **tiny synthetic smoke benchmark**, not a quality claim about production data. Results below are **Recall@3 / MRR@3** on four questions per language, one per cross-language direction, and one mixed-language question:

* **Keyless CPU baseline** (hashed character n-grams + token-coverage reranker): handles same-language surface matches (`1.00 / 1.00`), but fails completely on cross-language queries (`0.00 / 0.00`).
* **Offline neural run** (local multilingual MiniLM embedder + mMARCO cross-encoder): recovers cross-language evidence (`1.00` Recall@3), while exposing how reciprocal rank fusion (RRF) can suppress a strong dense hit when BM25 scores zero.

### 1. Keyless CPU run ([`demo/benchmark-keyless.json`](demo/benchmark-keyless.json))

| Method | English (4) | Hebrew (4) | English → Hebrew (1) | Hebrew → English (1) | Hebrew + English in one text (1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |
| Dense hash baseline | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |
| Hybrid RRF | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |
| Hybrid + token rerank | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |

### 2. Offline neural run ([`demo/benchmark-neural.json`](demo/benchmark-neural.json))

| Method | English (4) | Hebrew (4) | English → Hebrew (1) | Hebrew → English (1) | Hebrew + English in one text (1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |
| Multilingual dense | 1.00 / 0.63 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.50 | 1.00 / 1.00 |
| Hybrid RRF | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 1.00 / 0.50 | 1.00 / 1.00 |
| Hybrid + cross-encoder | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.50 | 1.00 / 0.50 | 1.00 / 1.00 |

> Both tables measure retrieval, not live answer generation. No hosted model API was called; cross-language misses and false positives on an unsupported question are preserved in the recorded JSON artifacts.

## Architecture and data path

```mermaid
flowchart LR
    A[PDF / UTF-8 TXT] --> B[Pages & Reviewable Chunks]
    B --> C[Language Detection & Normalization]
    C --> D1[BM25 Lexical Index]
    C --> D2[Dense Vector Cache<br/>Model-Fingerprinted]
    D1 & D2 --> E[Reciprocal Rank Fusion]
    E --> F[Optional Reranker]
    F --> G[Ranked Evidence & Cited Answer]
```

* **Language & normalization:** Language is detected per document and query (`single-language`, `mixed`, or `undetermined` with script evidence). Normalization preserves Unicode, folds Hebrew vocalization marks (niqqud) for search, and adds character bigrams for unspaced CJK text. Retrieval language and answer language are independent.
* **Reproducibility & adapters:** Corpus edits invalidate cached vectors, and switching local embedding models updates the cache fingerprint. Providers are thin adapters (`keyless`, `loopback`, or explicitly enabled hosted modes), while tokenization, scoring, and rank fusion remain pure functions.

## Point it at your own files

```console
python -m evidence_rag ingest --input my-documents --workspace work/search
python -m evidence_rag index --workspace work/search
python -m evidence_rag ask --workspace work/search --query "What does the evidence say?" --output work/answer.json
```

For experiments with a predownloaded model, pass `--embedding-model-dir` and optionally `--reranker-model-dir` to `demo` or other relevant commands.

## Documentation

| Document | Focus |
| --- | --- |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Implementation details, retrieval and evidence rules, configuration, and verification |
| [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md) | Repeatable failure taxonomy with measured examples and diagnostic next checks |
| [`docs/evaluation.md`](docs/evaluation.md) | Evaluation methodology, benchmark limitations, and cross-platform CI scope |
| [`docs/providers.md`](docs/providers.md) | Explicit keyless, loopback, and hosted provider modes; data privacy boundaries |
| [`docs/cli.md`](docs/cli.md) | CLI reference, human boundary review, separate collections, batching, and exports |