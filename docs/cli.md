# CLI and advanced features

The examples here use the same Python commands in PowerShell, cmd, and a Unix terminal. Quote a path if it has spaces. All commands accept `--help`. For Python virtual environments, call your environment's Python executable or activate it first. If Windows installs `py` instead of `python`, use `py -3.11 -m` in the same examples.

## Build or update a collection

```console
python -m evidence_rag ingest --workspace work --collection reference --input "my folder"
python -m evidence_rag ingest --workspace work --collection reference --input another.pdf --append
python -m evidence_rag index --workspace work --collection reference --chunk-size 100 --overlap 16
python -m evidence_rag sources --workspace work --collection reference
python -m evidence_rag search --workspace work --collection reference --query "exact wording" --retrieval lexical --top-k 4
```

Appending skips source names already in that collection and reports what it skipped. Ingest and `metadata` report best-effort document language profiles. `ask`, `compare` and `batch` include a query language profile; `--language` sets the desired output language independently. A replace ingest intentionally rebuilds from the specified input. `remove-source --collection reference --source another.pdf --yes` removes only the workspace record, not the original file, and requires reindexing. Common retrieval flags are `--retrieval`, `--top-k`, `--pool`, `--min-similarity`, `--embedding-model-dir`, `--reranker-model-dir`, and `--token-rerank`.

## Review and split a compound PDF

```console
python -m evidence_rag boundaries --input book.pdf --catalog optional-titles.txt --output work/boundaries.json
python -m evidence_rag split --input book.pdf --approved work/boundaries.json --output-dir work/sections
python -m evidence_rag manifest --input work/sections/manifest.json
python -m evidence_rag manifest --input work/sections/manifest.json --regenerate-from book.pdf --output-dir work/regenerated
```

The catalog accepts one title per line with optional list numbering, `Title:` markers, or a spaced `title / author` separator. Open the proposed boundary JSON and correct titles and page ranges yourself before running `split`. Pages are one-based. Ranges must be ordered and nonoverlapping; inspect any gaps. Without a catalog, the default proposal is a single full-PDF section. The split manifest records its source PDF hash and each section's original page range; citations from separately reingested split PDFs are relative to their section's file. For original-document page citations, index the original PDF directly.

## Compare a newly added document, or run a batch

```console
python -m evidence_rag ingest --workspace work --collection primary --input new-article.pdf
python -m evidence_rag index --workspace work --collection primary
python -m evidence_rag compare --workspace work --collection primary --reference reference --strategy compare --query "Where do the accounts diverge?"
python -m evidence_rag batch --workspace work --collection primary --strategy primary-only --input batch.json --output work/batch-output.json
python -m evidence_rag export --workspace work --input work/batch-output.json --output work/export.json
```

`primary-only` uses just the new collection. `compare` asks a configured model to contrast the primary and background evidence; `combine` asks it to synthesize both with attribution. Keyless mode gives labeled source excerpts rather than an LLM-written comparison. Relative indexes stay separate. If one side has no evidence, the two-source answer abstains. A batch file uses `{"queries":[{"query":"…","guideline":"…","word_budget":30}]}`. Optional guidelines take precedence in this order: question, batch, corpus. Response language and word budget are flags; if a live model misses the budget after one retry, the output warns rather than concealing it.

## Keep or clear local history

`ask`, `compare` and `batch` save no history unless `--save-history` is set. Then `history --entry 1` reopens the most recent result; add `--remove --yes` to remove it or use `history --clear --yes` to clear the collection's history. `export --history --output work/history.json` exports a copy. Workspace data can include retrieved passages, so choose where you store and share it.

## Inspect a document without a model

Use `sources` to identify indexed source files, `metadata --source FILE` to see a title and page list without an LLM, and `search` to inspect ranked passages. To open just the cited page: `python -m evidence_rag source-page --input original.pdf --page 3 --output work/page-3.pdf`. `ask --mode demo` returns an extract with citations; it is not an inference endpoint. The GUI covers the demo and direct Q&A with expandable source passages and JSON export. This CLI covers advanced operations; a source page reference can also be checked directly in the original PDF with any PDF viewer.
