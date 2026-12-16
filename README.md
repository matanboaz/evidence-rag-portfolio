# Evidence RAG: multilingual retrieval you can inspect

Search the **same corpus in Hebrew, English, and a mix of the two**, see the exact passages behind a result, and measure where retrieval fails. Evidence RAG grew out of a university project for studying long PDF collections. It takes your own PDF or UTF-8 text instead of bundling the university corpus.

The original university project started in July 2026. This separate portfolio edition adds a reproducible multilingual demo and retrieval benchmark. No original university data is included.

The included example is invented. The default demo runs on CPU with no model account or API key. It displays excerpts, not LLM-generated or translated answers. Optional local and explicitly enabled online models generate cited answers from selected passages.

## Run the bilingual demo

```console
python -m pip install .
python -m evidence_rag demo --output-dir work/demo
```

| Query | Result in the included run |
|---|---|
| `When does the river gauge trigger a flood alert?` | The English source passage describes two consecutive readings above the threshold. |
| `מתי נשלחת התראה על הצפה בנחל?` | The Hebrew source passage gives the corresponding rule, in Hebrew. |
| `לפי המסמך, when does the technician turn on quiet mode during calibration?` | A single mixed-language source describes using quiet mode only during calibration. |

All three questions use a single index. Preview the [English demo](docs/images/demo-en.png), the [Hebrew demo](docs/images/demo-he.png), or the [mixed-language demo](docs/images/demo-mixed.png). `answers.json` includes source and page for each excerpt; `benchmark.json` includes methods, per-language counts, latency and failed queries. Use `--help` on any command. From a checked-out source tree, the optional local GUI starts with `python -m pip install ".[ui]"`, then `python -m streamlit run src/evidence_rag/ui.py`.

## What the benchmark shows

This is a **tiny synthetic smoke benchmark**, not a quality claim about production data. These figures are from the keyless CPU run: the dense baseline uses hashed character n-grams; the reranker uses token coverage. Neither is a neural model. Results in this table are Recall@3 / MRR@3 on four questions per language one per cross-language direction, and one mixed-language question.

| Method | English (4) | Hebrew (4) | English → Hebrew (1) | Hebrew → English (1) | Hebrew + English in one text (1) |
|---|---:|---:|---:|---:|---:|
| BM25 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |
| Dense hash baseline | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |
| Hybrid RRF | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |
| Hybrid + token rerank | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |

There is no reason to prefer a more complex method on the strength of these results. Shared-language surface matches and genuine cross-language retrieval are different tests. Cross-language misses and false positives on an unsupported question are kept in the [recorded results](demo/benchmark-keyless.json). We repeated this on the same questions with a local multilingual MiniLM embedder and mMARCO cross-encoder. Here is the offline neural result; exact model revisions and latencies are in [the recorded neural run](demo/benchmark-neural.json).

| Method | English (4) | Hebrew (4) | English → Hebrew (1) | Hebrew → English (1) | Hebrew + English in one text (1) |
|---|---:|---:|---:|---:|---:|
| BM25 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.00 / 1.00 |
| Multilingual dense | 1.00 / 0.63 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.50 | 1.00 / 1.00 |
| Hybrid RRF | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 1.00 / 0.50 | 1.00 / 1.00 |
| Hybrid + cross-encoder | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.50 | 1.00 / 0.50 | 1.00 / 1.00 |

The neural methods retrieved more cross-language evidence here, but fusion hid one dense result, and the reranker then restored it at a lower rank than dense alone. There is no universal winner. Both tables measure retrieval, not live answer generation. No hosted model API was called.

## Point it at your own files

```console
python -m evidence_rag ingest --input my-documents --workspace work/search
python -m evidence_rag index --workspace work/search
python -m evidence_rag ask --workspace work/search --query "What does the evidence say?" --output work/answer.json
```

Language is detected for each document and question. Reports distinguish `single-language`, `mixed` and `undetermined`, with script evidence for short or ambiguous text. Normalization preserves Unicode, folds Hebrew vocalization marks for search, and includes character bigrams for unspaced CJK text. Other languages are **supported when your selected models support them, but not measured** by this benchmark. Language detection is best-effort: code-switching within the same script and short input can be ambiguous. Retrieval language and the desired answer language are independent.

The data path is `PDF/TXT → pages → chunks → ranked evidence → answer with source citations`. BM25 and dense rankings fuse by reciprocal rank. Corpus changes invalidate cached vectors; a different local embedding model has a different fingerprint. Providers are adapters, while tokenization, scoring and rank fusion are ordinary functions. For experiments with a predownloaded model, pass `--embedding-model-dir` and optionally `--reranker-model-dir` to `demo` or other relevant commands.

- [CLI reference and advanced workflows](docs/cli.md): segmentation and human review, separate collections, batch, comparison, exports and local history.
- [Providers and local data](docs/providers.md): explicit keyless, loopback and hosted modes; what leaves your machine.
- [Evaluation and verification](docs/evaluation.md): methodology, the benchmark's limits and what the cross-platform workflow actually checks.
- [Error analysis](ERROR_ANALYSIS.md): a repeatable failure taxonomy with measured examples and next checks.
- [Architecture](ARCHITECTURE.md): implementation, retrieval and evidence rules, configuration, and verification.
