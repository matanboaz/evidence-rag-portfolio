import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter

from evidence_rag.answer import answer, resolve_guidelines
from evidence_rag.demo import prepare_demo, run_demo
from evidence_rag.ingest import Boundary, chunk_pages, parse_catalog, split_pdf, validate_manifest
from evidence_rag.io import member, read_json, write_json
from evidence_rag.language import detect_language, search_tokens
from evidence_rag.model import Chunk, Hit, Page
from evidence_rag.providers import HTTPGenerator, get_generator
from evidence_rag.retrieval import SearchIndex, reciprocal_rank_fusion
from evidence_rag.workspace import Workspace


class IngestTests(unittest.TestCase):
    def test_catalog_mixed_formats(self):
        self.assertEqual(parse_catalog("1. First / Author\n* כותרת: מסמך\n3) Last | Writer"),
                         ["First", "מסמך", "Last"])

    def test_chunk_portable_ids_and_page(self):
        pages = [Page("sample.txt", 7, "one two שלוש four five")]
        rows = chunk_pages(pages, 3, 1)
        self.assertEqual([row.page for row in rows], [7, 7])
        self.assertEqual(rows, chunk_pages(pages, 3, 1))
        self.assertEqual(len(set(row.id for row in rows)), 2)

    def test_split_validate_and_regenerate_via_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "input.pdf"
            writer = PdfWriter()
            for _ in range(2):
                writer.add_blank_page(300, 400)
            writer.write(pdf)
            plan = root / "plan.json"
            write_json(plan, [asdict(Boundary("פרק", 1, 1)), asdict(Boundary("Chapter", 2, 2))])
            split_pdf(pdf, plan, root / "split")
            manifest = root / "split" / "manifest.json"
            self.assertEqual(len(validate_manifest(manifest)["sections"]), 2)
            from pypdf import PdfReader

            one_page = root / "source-page.pdf"
            run_cli("source-page", "--input", pdf, "--page", "2", "--output", one_page)
            self.assertEqual(len(PdfReader(one_page).pages), 1)
            run_cli("manifest", "--input", manifest, "--regenerate-from", pdf,
                    "--output-dir", root / "regenerated")
            self.assertEqual(validate_manifest(root / "regenerated" / "manifest.json")["page_count"], 2)
            write_json(plan, [asdict(Boundary("overlap", 1, 2)), asdict(Boundary("invalid", 2, 2))])
            with self.assertRaises(ValueError):
                split_pdf(pdf, plan, root / "invalid")
            with self.assertRaises(ValueError):
                member(root, "../outside")


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.hits = [Hit(Chunk("x1", "text.txt", 1, "A tree grows in daylight."), 1.0)]

    def test_local_rejects_remote_and_no_auto(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            get_generator("local", "https://example.invalid/v1", "test", None, False)
        with self.assertRaisesRegex(ValueError, "online mode"):
            get_generator("online", "https://example.invalid/v1", "test", None, False)
        self.assertIsNone(get_generator("demo", "https://example.invalid/v1", "test", None, False))

    @patch.object(HTTPGenerator, "_post")
    def test_both_provider_contracts_without_network(self, transport):
        transport.return_value = {"status": "answered", "answer": "A tree grows in daylight.",
                                  "citations": [{"key": "S1", "quote": "grows in daylight"}]}
        for mode, location in (("local", "http://127.0.0.1:9000/v1"),
                               ("online", "https://example.invalid/v1")):
            gen = get_generator(mode, location, "example", None, True)
            result = answer("What grows?", self.hits, gen)
            self.assertEqual(result["status"], "answered")
            self.assertEqual(result["citations"][0]["source"], "text.txt")
        self.assertEqual(transport.call_count, 2)

    @patch.object(HTTPGenerator, "_post")
    def test_fabricated_source_abstains(self, transport):
        transport.return_value = {"status": "answered", "answer": "False",
                                  "citations": [{"key": "S1", "quote": "moonlight"}]}
        gen = get_generator("local", None, "test", None, False)
        self.assertEqual(answer("What grows?", self.hits, gen)["status"], "insufficient_evidence")
        self.assertEqual(answer("What grows?", [], gen)["status"], "insufficient_evidence")
        self.assertEqual(transport.call_count, 1)

    def test_guideline_precedence(self):
        self.assertEqual(resolve_guidelines("A", "B", "C"), ("question", "C"))
        self.assertEqual(resolve_guidelines("A", "B", ""), ("batch", "B"))

    @patch.dict(os.environ, {}, clear=True)
    def test_online_requires_token_before_network(self):
        online = get_generator("online", "https://example.invalid/v1", "test", "TEST_TOKEN", True)
        with self.assertRaisesRegex(ValueError, "token is missing"):
            online.generate("this never leaves the test")


class LanguageTests(unittest.TestCase):
    def test_mixed_mono_unknown_and_your_own_language(self):
        self.assertEqual(detect_language("בדיקה קצרה The technician verifies the green status light before testing.").classification,
                         "mixed")
        self.assertEqual(detect_language("רק טקסט בשפה העברית").languages, ("he",))
        self.assertEqual(detect_language("Test").classification, "undetermined")
        self.assertEqual(detect_language("この文書では日本語と漢字を一緒に使います。").languages, ("ja",))
        self.assertIn("café", search_tokens("CAFÉ"))
        self.assertEqual(search_tokens("שָׁלוֹם"), ["שלום"])
        self.assertIn("日本", search_tokens("日本語"))


class SearchTests(unittest.TestCase):
    def test_rrf_agreement_is_ranked_first(self):
        result = reciprocal_rank_fusion([[('a', 20), ('z', 1)], [('b', 30), ('z', 2)]])
        self.assertEqual(result[0][0], "z")

    def test_bilingual_same_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            demo = run_demo(Path(tmp))
            self.assertEqual(demo["examples"]["en"]["citations"][0]["source"], "rivers-en.txt")
            self.assertEqual(demo["examples"]["he"]["citations"][0]["source"], "river-he.txt")
            self.assertEqual(demo["examples"]["mixed"]["citations"][0]["source"], "workshop-mixed.txt")
            self.assertEqual(demo["examples"]["mixed"]["query_profile"]["classification"], "mixed")
            self.assertEqual(demo["benchmark"]["document_profiles"]["workshop-mixed.txt"]["classification"], "mixed")
            self.assertEqual(len(demo["benchmark"]["table"]), 20)

    def test_vector_cache_refreshes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.json"
            SearchIndex([Chunk("x1", "a", 1, "wind")], cache=path)
            before = read_json(path)["key"]
            SearchIndex([Chunk("x2", "a", 1, "flood")], cache=path)
            self.assertNotEqual(before, read_json(path)["key"])

    def test_append_skip_and_remove_are_non_destructive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "דוגמה.txt"
            source.write_text("הרוח נושבת", encoding="utf-8")
            w = Workspace(root / "work")
            self.assertEqual(w.ingest(source, "c")["sources"], 1)
            self.assertEqual(w.ingest(source, "c", append=True)["skipped"], [source.name])
            w.index("c", None)
            with self.assertRaises(ValueError):
                w.remove_source("c", source.name, confirm=False)
            w.remove_source("c", source.name, confirm=True)
            self.assertTrue(source.exists())
            with self.assertRaisesRegex(ValueError, "not indexed"):
                w.searcher("c", None)


def run_cli(*args):
    result = subprocess.run([sys.executable, "-m", "evidence_rag", *map(str, args)],
                            capture_output=True, encoding="utf-8", check=True)
    return json.loads(result.stdout) if result.stdout else None


class CLITests(unittest.TestCase):
    def test_advanced_flow_all_strategies_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = prepare_demo(root)
            main = root / "new article.txt"
            main.write_text("A river gauge records the flood level before warning towns.", encoding="utf-8")
            mode = ["--workspace", work.root, "--collection", "new"]
            run_cli("ingest", *mode, "--input", main)
            run_cli("index", *mode)
            self.assertEqual(run_cli("metadata", *mode, "--source", main.name)["title"], "new article")
            batch = root / "questions.json"
            write_json(batch, {"queries": [{"query": "river flood gauge"}]})
            for strategy in ("primary-only", "compare", "combine"):
                opts = ["--strategy", strategy]
                if strategy != "primary-only":
                    opts += ["--reference", "bilingual-demo"]
                row = run_cli("batch", *mode, "--input", batch, *opts)["results"][0]
                self.assertEqual(row["status"], "answered")
                self.assertEqual(len(row["citations"]), 1 if strategy == "primary-only" else 2)
                single = run_cli("compare", *mode, "--query", "river flood gauge", *opts)
                self.assertEqual(single["status"], "answered")
            result = root / "one.json"
            run_cli("ask", *mode, "--query", "river flood gauge", "--save-history", "--output", result)
            exported = root / "export.json"
            run_cli("export", *mode, "--history", "--output", exported)
            self.assertEqual(read_json(result), read_json(exported)[0])
            run_cli("history", *mode, "--entry", "1", "--remove", "--yes")
            self.assertEqual(run_cli("history", *mode), [])


if __name__ == "__main__":
    unittest.main()
