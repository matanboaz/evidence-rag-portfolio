# Architecture: Evidence RAG

Evidence RAG indexes a user-supplied collection of text-bearing PDFs and UTF-8 text. It retrieves passages, shows their source, and optionally asks a language model to answer from them. The CLI and small Streamlit UI use the same Python components. The keyless demo uses invented documents; it is not a hosted service and does not need a model account.

```text
PDF / TXT → pages → chunks → BM25 and/or dense search → optional reranker
                                                     → source-labeled evidence
                                                     → excerpt or cited answer
```

## Ingestion and the index

- `ingest.py` extracts PDF text with `pypdf`; it keeps one-based source pages. Plain text becomes a one-page source. Scanned PDFs need OCR before ingestion. For compound PDFs, an optional title catalog proposes boundaries that the user can edit and approve. A separate command splits approved ranges and writes a manifest that can be checked or regenerated.
- The workspace stores pages, chunk records and cached embeddings as local JSON. Chunking defaults to 100 words with 16 words of overlap, within one page. Source, page, offset and content contribute to the chunk identifier. An ingest update or removal invalidates the existing index; a content fingerprint and embedding identity protect reuse of the vector cache.
- `language.py` reports document and query language profiles from Unicode script evidence and conservative `langdetect` guesses. It distinguishes single-language, mixed and undetermined. Normalization folds Hebrew vocalization for search, keeps other Unicode text, and includes character bigrams for unspaced CJK text. Short inputs or code-switching within one script can be ambiguous. Hebrew, English and their mix were evaluated; other languages are not measured and depend on the selected models.

**Storage distinction:** the July prototype used Chroma. The current edition does not use a vector database or approximate nearest-neighbor index. `SearchIndex` loads the local vectors and scans them with dot products over normalized vectors, equivalent to cosine similarity. The index is simple to inspect and appropriate for the sample workload; it is not meant for a large production corpus.

## Retrieval and ranking

1. **Candidate generation.** The lexical branch computes BM25 over normalized tokens. The dense branch compares query and chunk vectors. The default demo vectorizer is a deterministic character n-gram hash, not a neural embedder. `--embedding-model-dir` loads a local Sentence Transformers model. The recorded neural evaluation used multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, at the revision recorded with the results.
2. **Fusion and optional reranking.** Hybrid mode combines lexical and dense ranks with reciprocal rank fusion (RRF); it does not compare their raw scores. The second stage is optional: `--reranker-model-dir` reranks the fused pool with a local cross-encoder. The recorded neural run used `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. The separate keyless benchmark has a token-coverage reranker, which is not the cross-encoder. By default a normal query returns 5 passages from a candidate pool of up to 20. The default cosine threshold is 0.15 for the **dense branch**, not a universal confidence or answerability score. Positive BM25 hits can still enter the hybrid result.

## Answers, sources, and abstention

- Demo mode returns labeled excerpts verbatim and does not generate or translate an answer. Local and online modes send selected passages with short source labels to an OpenAI-compatible model; the requested JSON has an answer state, answer text and citations. Corpus, batch and question guidelines are optional; the most specific non-empty level wins. A model can retry once on a missed word budget, after which the result warns rather than guaranteeing its length.
- For a model answer, the code validates that a cited label was in the evidence sent and that the quotation occurs verbatim in that passage. It then returns the real collection, file and page. An answer with no valid citation is withheld. Compare/combine modes also require evidence and valid citations from both collections. An empty search result, an explicit model abstention or a failed citation check returns `insufficient_evidence`. A malformed provider response is reported as an error, not a made-up answer.
- Exact-quote checks do not prove that a claim follows from the cited text, and a positive retrieval score does not establish that an answer exists. The recorded unsupported Hebrew question demonstrates a false positive. See [error analysis](ERROR_ANALYSIS.md) for distinguishing ingestion losses, ranking misses, generator errors and unanswerable prompts.

## Modes and configuration

| Mode | Runtime behavior |
|---|---|
| `demo` | Local, keyless retrieval and extractive answers. The `demo` command generates the invented fixture and records answers and retrieval metrics. |
| `local` | An installed model served at a loopback HTTP(S) endpoint using the OpenAI chat-completions protocol. No automatic fallback to a hosted provider. Optional embedding and reranking models load from explicit local directories. |
| `online` | An explicitly enabled HTTPS provider. Uses `--enable-online`, a base URL and model name, and a token supplied through an environment variable; retrieved excerpts go to that provider. No live hosted test has been performed. |

Input and index paths (`--input`, `--workspace`, `--collection`) are explicit. CLI flags configure retrieval mode, `--top-k`, `--pool`, `--min-similarity`, chunk size/overlap, model directories, `--language`, provider endpoint and word budget. [CLI reference](docs/cli.md) and [provider setup](docs/providers.md) give the commands. A local Qwen smoke test reached the model, but its answer lacked a citation and was correctly withheld; this validates the transport and rejection behavior, not local generation quality.

## Evaluation and verification

The invented fixture has nine documents, including one that switches between Hebrew and English within the same text. The labeled retrieval set contains four English queries, four Hebrew queries, two cross-language queries, and one mixed-language query. Two additional unanswerable probes check abstention separately. Each retrieval query has one labeled evidence source. Methods are compared on the same inputs using Recall@3, truncated MRR@3, and median query latency after the index is built; the recordings keep query failures and the exact neural model revisions. This small set is a smoke benchmark, not a representative or statistically powered evaluation.

- [Keyless recorded results](demo/benchmark-keyless.json) and [offline neural results](demo/benchmark-neural.json)
- [Evaluation notes](docs/evaluation.md) and [error analysis](ERROR_ANALYSIS.md)
- [Cross-platform workflow](.github/workflows/verify.yml): on Linux, macOS and Windows with Python 3.11, installs the package, checks lint, runs the unit and integration tests, and executes the keyless bilingual CLI demo. Provider contract tests mock the remote transport; CI does not make paid model calls or need provider tokens.
