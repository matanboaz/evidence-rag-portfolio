"""Run a repeatable, invented Hebrew/English corpus through the public interfaces."""
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

from .answer import answer
from .io import write_json
from .retrieval import TokenCoverageReranker
from .workspace import Workspace

# These are authored fixtures, not quotations or reports about real-world results.
DOCUMENTS = {
    "rivers-en.txt": "A municipal river sensor measures water level every hour. The gauge triggers a flood alert only after two consecutive readings exceed the threshold. A technician checks calibration monthly.",
    "solar-en.txt": "The school solar project stores afternoon power in batteries. The library uses stored power during evening outages. The pilot measures energy delivered, not panel output alone.",
    "trees-en.txt": "The urban tree census uses labeled blocks. Citizen volunteers record species in summer. Analysts compare missing records across neighborhoods before measuring canopy coverage.",
    "library-en.txt": "The public library digitizes borrowed pamphlets. A document index records author, branch, and page. Exact citations let a reader check a quotation against the scan.",
    "river-he.txt": "צוות הנחל מודד את מפלס המים בכל שעה. התראה על הצפה נשלחת רק אחרי שתי מדידות רצופות מעל הסף. צוות התחזוקה בודק את מד הכיול פעם בחודש.",
    "solar-he.txt": "בבית הספר אוגרים אנרגיית שמש בסוללות. הספרייה משתמשת בחשמל האגור בזמן הפסקות חשמל בערב. בחישוב מודדים כמה אנרגיה הגיעה לצרכן.",
    "trees-he.txt": "במפקד עצים עירוני מתנדבים רושמים את מיני העצים בקיץ. החוקרים בודקים חוסרים לפי שכונה לפני חישוב כיסוי הצמרות.",
    "workshop-mixed.txt": "בסדנה, ה-quiet mode מופעל רק בזמן calibration. The technician checks that the green status light is on before starting the sound test. אם הנורה אדומה, הבדיקה לא מתחילה.",
    "library-he.txt": "הספרייה הציבורית סורקת חוברות ומציינת מחבר, סניף ועמוד. הקורא יכול לאמת כל ציטוט מול תמונת המקור בעזרת הפניה מדויקת.",
}

QUERIES = [
    ("en", "When does the river gauge trigger a flood alert?", "rivers-en.txt"),
    ("en", "What battery power does the library use in the evening?", "solar-en.txt"),
    ("en", "How do volunteers record urban tree species?", "trees-en.txt"),
    ("en", "How can a reader verify a pamphlet quotation?", "library-en.txt"),
    ("he", "מתי נשלחת התראה על הצפה בנחל?", "river-he.txt"),
    ("he", "איך הספרייה מקבלת חשמל בערב בזמן הפסקה?", "solar-he.txt"),
    ("he", "מתי מתנדבים רושמים את מיני העצים?", "trees-he.txt"),
    ("he", "איך הקורא מאמת ציטוט מתוך חוברת?", "library-he.txt"),
]

MIXED_QUERY = ("mixed", "לפי המסמך, when does the technician turn on quiet mode during calibration?", "workshop-mixed.txt")

CROSS_LANGUAGE = [
    ("en→he", "When do volunteers record the tree species?", "trees-he.txt"),
    ("he→en", "מתי מד המים גורם להתרעת הצפה?", "rivers-en.txt"),
]

UNANSWERABLE = [("en", "ZXQJ17 NPMV23", None), ("he", "מהו גובה התקרה במוזיאון?", None)]


def prepare_demo(root: Path, embedder=None) -> Workspace:
    docs = root / "input"
    docs.mkdir(parents=True, exist_ok=True)
    for name, text in DOCUMENTS.items():
        (docs / name).write_text(text + "\n", encoding="utf-8")
    work = Workspace(root / "workspace")
    work.ingest(docs, "bilingual-demo")
    work.index("bilingual-demo", embedder)
    return work


def benchmark(index, reranker=None, top_k: int = 3) -> dict:
    settings = [("lexical", "lexical", None), ("dense", "dense", None), ("hybrid", "hybrid", None),
                ("hybrid+rerank", "hybrid", reranker or TokenCoverageReranker())]
    rows, samples = [], []
    judges = {"en", "he", "en→he", "he→en", "mixed"}
    for label, method, ranker in settings:
        for language in sorted(judges):
            reciprocal = []
            timings = []
            for lang, query, relevant in QUERIES + CROSS_LANGUAGE + [MIXED_QUERY]:
                if lang != language:
                    continue
                start = perf_counter()
                hits = index.search(query, top_k=top_k, method=method, reranker=ranker)
                timings.append((perf_counter() - start) * 1000)
                rank = next((i for i, h in enumerate(hits, 1) if h.chunk.source == relevant), None)
                reciprocal.append(1 / rank if rank else 0)
                if not rank:
                    samples.append({"language": language, "method": label, "query": query,
                                    "expected": relevant, "returned": [h.chunk.source for h in hits]})
            rows.append({"language": language, "method": label, "queries": len(reciprocal),
                         "recall_at_k": round(sum(x > 0 for x in reciprocal) / len(reciprocal), 3),
                         "mrr_at_k": round(sum(reciprocal) / len(reciprocal), 3),
                         "median_ms": round(median(timings), 3)})
    abstentions = [{"language": lang, "query": query,
                    "status": answer(query, index.search(query))["status"]} for lang, query, _ in UNANSWERABLE]
    return {"corpus": "invented bilingual fixture", "top_k": top_k, "embedding": index.embedder.identity,
            "reranker": type(reranker or TokenCoverageReranker()).__name__, "table": rows,
            "document_profiles": {k: asdict(v) for k, v in index.languages.items()},
            "example_failures": samples, "unanswerable_examples": abstentions}


def run_demo(root: Path, embedder=None, reranker=None) -> dict:
    repo = prepare_demo(root, embedder)
    idx = repo.searcher("bilingual-demo", embedder)
    examples = {lang: answer(query, idx.search(query), language=lang) for lang, query, _ in (QUERIES[0], QUERIES[4], MIXED_QUERY)}
    results = benchmark(idx, reranker)
    write_json(root / "answers.json", examples)
    write_json(root / "benchmark.json", results)
    return {"examples": examples, "benchmark": results}
