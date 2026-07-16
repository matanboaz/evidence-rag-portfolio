"""Cross-platform CLI; use `python -m evidence_rag --help` on any shell."""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .answer import answer, resolve_guidelines
from .ingest import extract_source_page, load_pages, parse_catalog, propose_boundaries, split_pdf, validate_manifest
from .io import read_json, write_json
from .providers import get_generator
from .retrieval import LocalCrossEncoder, LocalSentenceEmbedder, TokenCoverageReranker
from .workspace import Workspace


def emit(data, output: Path | None = None) -> None:
    if output:
        write_json(output, data)
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(data, ensure_ascii=False, indent=2))


def add_workspace(parser):
    parser.add_argument("--workspace", type=Path, default=Path("work"))
    parser.add_argument("--collection", default="corpus")


def add_embedder(parser):
    parser.add_argument("--embedding-model-dir", type=Path, help="local Sentence Transformers model directory")


def add_search(parser):
    add_embedder(parser)
    parser.add_argument("--retrieval", choices=("lexical", "dense", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--pool", type=int, default=20)
    parser.add_argument("--min-similarity", type=float, default=0.15)
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--reranker-model-dir", type=Path, help="local multilingual cross-encoder directory")
    order.add_argument("--token-rerank", action="store_true", help="deterministic CPU comparison, not neural")


def add_answer(parser):
    add_search(parser)
    parser.add_argument("--mode", choices=("demo", "local", "online"), default="demo")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--token-env")
    parser.add_argument("--enable-online", action="store_true")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--word-budget", type=int, default=0)
    parser.add_argument("--corpus-guideline", default="")
    parser.add_argument("--batch-guideline", default="")
    parser.add_argument("--guideline", default="")
    parser.add_argument("--save-history", action="store_true")
    parser.add_argument("--output", type=Path)


def parser():
    cli = argparse.ArgumentParser(prog="evidence-rag")
    sub = cli.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("demo", help="run the invented bilingual portfolio example and benchmark")
    p.add_argument("--output-dir", type=Path, default=Path("work") / "demo")
    add_embedder(p)
    p.add_argument("--reranker-model-dir", type=Path)
    p = sub.add_parser("ingest", help="load PDF/TXT files into a named collection")
    add_workspace(p)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--append", action="store_true", help="skip source names already in the collection")
    p = sub.add_parser("boundaries", help="write proposed PDF split boundaries for manual review")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--catalog", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("split", help="split a PDF after you approve/edit the boundary file")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--approved", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p = sub.add_parser("manifest", help="validate or regenerate split PDF artifacts")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--regenerate-from", type=Path, help="original PDF; must match the manifest hash")
    p.add_argument("--output-dir", type=Path, help="separate folder for regenerated output")
    p = sub.add_parser("index", help="build chunk registry and searchable representation")
    add_workspace(p)
    add_embedder(p)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--overlap", type=int, default=16)
    p = sub.add_parser("search", help="inspect the passages returned for a query")
    add_workspace(p)
    add_search(p)
    p.add_argument("--query", required=True)
    p.add_argument("--output", type=Path)
    for name in ("ask", "compare", "batch"):
        p = sub.add_parser(name, help=f"run {name} against indexed inputs")
        add_workspace(p)
        add_answer(p)
        if name == "batch":
            p.add_argument("--input", type=Path, required=True)
        else:
            p.add_argument("--query", required=True)
        if name != "ask":
            p.add_argument("--reference")
            p.add_argument("--strategy", choices=("primary-only", "compare", "combine"),
                           default="compare" if name == "compare" else "primary-only")
    p = sub.add_parser("export", help="export an answer/batch file or opt-in local history")
    add_workspace(p)
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument("--input", type=Path)
    select.add_argument("--history", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("sources", help="list collection sources")
    add_workspace(p)
    p = sub.add_parser("metadata", help="read a document title and page list without a model")
    add_workspace(p)
    p.add_argument("--source", required=True)
    p = sub.add_parser("source-page", help="extract a cited page from an original PDF you supply")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--page", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("remove-source", help="remove from an index without altering original input")
    add_workspace(p)
    p.add_argument("--source", required=True)
    p.add_argument("--yes", action="store_true")
    p = sub.add_parser("history", help="list, reopen or remove opt-in local history")
    add_workspace(p)
    p.add_argument("--entry", type=int)
    p.add_argument("--remove", action="store_true")
    p.add_argument("--clear", action="store_true")
    p.add_argument("--yes", action="store_true")
    return cli


def run(a):
    import hashlib
    from tempfile import TemporaryDirectory

    cmd = a.cmd
    if cmd == "demo":
        from .demo import run_demo

        embedder = LocalSentenceEmbedder(a.embedding_model_dir) if a.embedding_model_dir else None
        reranker = LocalCrossEncoder(a.reranker_model_dir) if a.reranker_model_dir else None
        return emit(run_demo(a.output_dir, embedder, reranker))
    if cmd == "boundaries":
        titles = parse_catalog(a.catalog.read_text(encoding="utf-8-sig")) if a.catalog else []
        return emit([asdict(b) for b in propose_boundaries(load_pages(a.input), titles)], a.output)
    if cmd == "split":
        return emit(split_pdf(a.input, a.approved, a.output_dir))
    if cmd == "manifest":
        if not a.regenerate_from:
            return emit(validate_manifest(a.input))
        if not a.output_dir or a.output_dir.resolve() == a.input.parent.resolve():
            raise ValueError("specify a separate --output-dir to regenerate artifacts")
        plan = read_json(a.input)
        if plan.get("source_sha256") != hashlib.sha256(a.regenerate_from.read_bytes()).hexdigest():
            raise ValueError("original PDF does not match manifest")
        with TemporaryDirectory() as folder:
            reviewed = Path(folder) / "boundaries.json"
            write_json(reviewed, [{k: v for k, v in row.items() if k != "file"} for row in plan["sections"]])
            return emit(split_pdf(a.regenerate_from, reviewed, a.output_dir))
    if cmd == "source-page":
        if a.output.resolve() == a.input.resolve():
            raise ValueError("output must not overwrite the original PDF")
        data = extract_source_page(a.input, a.page)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_bytes(data)
        return None
    w = Workspace(a.workspace)
    c = a.collection
    if cmd == "ingest":
        return emit(w.ingest(a.input, c, append=a.append))
    if cmd == "export":
        return emit(w.history(c) if a.history else read_json(a.input), a.output)
    if cmd == "sources":
        return emit(w.sources(c))
    if cmd == "metadata":
        return emit(w.metadata(c, a.source))
    if cmd == "remove-source":
        w.remove_source(c, a.source, confirm=a.yes)
        return emit({"removed": a.source, "reindex_required": True})
    if cmd == "history":
        if a.clear and a.entry is not None:
            raise ValueError("choose an entry or --clear")
        if a.remove or a.clear:
            if a.remove and a.entry is None:
                raise ValueError("provide --entry N or use --clear")
            w.remove_history(c, None if a.clear else a.entry, confirm=a.yes)
        rows = w.history(c)
        if a.entry is not None and not a.remove:
            if not 1 <= a.entry <= len(rows):
                raise ValueError("history entry does not exist")
            return emit(rows[a.entry - 1])
        return emit(rows)
    embedder = LocalSentenceEmbedder(a.embedding_model_dir) if a.embedding_model_dir else None
    if cmd == "index":
        return emit({"chunks": w.index(c, embedder, size=a.chunk_size, overlap=a.overlap)})
    ranker = LocalCrossEncoder(a.reranker_model_dir) if a.reranker_model_dir else (
        TokenCoverageReranker() if a.token_rerank else None)
    primary = w.searcher(c, embedder)
    search_options = dict(method=a.retrieval, top_k=a.top_k, pool=a.pool, minimum=a.min_similarity, reranker=ranker)
    if cmd == "search":
        return emit([asdict(x) for x in primary.search(a.query, **search_options)], a.output)
    strategy = getattr(a, "strategy", "primary-only")
    if strategy != "primary-only" and (not a.reference or a.reference == c):
        raise ValueError("comparison requires a distinct --reference collection")
    ref = w.searcher(a.reference, embedder) if strategy != "primary-only" else None
    generator = get_generator(a.mode, a.base_url, a.model, a.token_env, a.enable_online)

    def resolve(item):
        query = item["query"]
        hits = primary.search(query, **search_options)
        if ref:
            hits += ref.search(query, **search_options)
        guideline = resolve_guidelines(a.corpus_guideline, a.batch_guideline, item.get("guideline", a.guideline))
        result = answer(query, hits, generator, language=a.language, guideline=guideline,
                        word_budget=int(item.get("word_budget", item.get("budget", a.word_budget))),
                        mode="single" if ref is None else strategy, require_both=ref is not None)
        if a.save_history:
            w.add_history(c, result)
        return result

    if cmd == "batch":
        data = read_json(a.input)
        items = data.get("queries") if isinstance(data, dict) else None
        if not isinstance(items, list) or not items or not all(isinstance(x, dict) and
                isinstance(x.get("query"), str) and x["query"].strip() for x in items):
            raise ValueError("batch input must contain a nonempty queries array of query objects")
        return emit({"results": [resolve(x) for x in items]}, a.output)
    return emit(resolve({"query": a.query}), a.output)


def main(argv=None):
    options = parser().parse_args(argv)
    try:
        run(options)
    except (ValueError, RuntimeError, ImportError, KeyError, TypeError, OSError) as exc:
        if isinstance(exc, OSError):
            print("Error: input/output is missing or inaccessible", file=sys.stderr)
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0
