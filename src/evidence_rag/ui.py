"""Small Streamlit UI for local experiments; the CLI remains the full interface."""
import json
import tempfile
from html import escape
from pathlib import Path

from evidence_rag.answer import answer, resolve_guidelines
from evidence_rag.demo import MIXED_QUERY, QUERIES, prepare_demo
from evidence_rag.ingest import extract_source_page
from evidence_rag.io import member
from evidence_rag.providers import get_generator
from evidence_rag.workspace import Workspace


def evidence_text(st, text):
    # A neutral container preserves the logical reading direction without trusting HTML.
    st.html(f'<div dir="auto" style="white-space: pre-wrap; unicode-bidi: plaintext">{escape(text)}</div>')


def source_view(st, record, inputs=None):
    profile = record["query_profile"]
    labels = ", ".join(profile["languages"]) or ", ".join(profile["scripts"]) or "unknown"
    st.caption(f"Detected query: {profile['classification']} ({labels})")
    status = record["status"]
    if status == "answered":
        evidence_text(st, record["answer"])
    else:
        st.warning("Not enough evidence to answer.")
    for i, citation in enumerate(record["citations"]):
        with st.expander(f"{citation['collection']} / {citation['source']} / p. {citation['page']}"):
            evidence_text(st, citation["quote"])
            if inputs and citation["source"].lower().endswith(".pdf"):
                original = member(inputs, citation["source"])
                if original.is_file():
                    st.download_button("Open cited PDF page",
                                       extract_source_page(original, citation["page"]),
                                       f"source-page-{citation['page']}.pdf", "application/pdf",
                                       key=f"page-{i}")
    for warning in record["warnings"]:
        st.caption(warning)
    st.download_button("Export answer JSON", json.dumps(record, ensure_ascii=False, indent=2),
                       "answer.json", "application/json", key=f"export-{st.session_state['view']}")


def app():
    import streamlit as st

    st.set_page_config(page_title="Evidence RAG", layout="centered")
    st.html("<style>input { unicode-bidi: plaintext; }</style>")
    st.title("Evidence RAG")
    st.caption("Multilingual document search and cited answers | Hebrew + English")
    if "view" not in st.session_state:
        st.session_state["view"] = "demo"
    if "scratch" not in st.session_state:
        st.session_state.scratch = tempfile.TemporaryDirectory(prefix="evidence-rag-")
    home = Path(st.session_state.scratch.name)
    view = st.radio("Workspace", ["Invented demo", "Your documents"], horizontal=True)
    if view == "Invented demo":
        st.session_state["view"] = "demo"
        st.write("Ask in Hebrew, English, or a mix of both against one sample collection. No account or API key.")
        choices = {"English": QUERIES[0][1], "עברית": QUERIES[4][1], "Mixed Hebrew / English": MIXED_QUERY[1]}
        selected = st.radio("Query language", choices, horizontal=True)
        query = st.text_input("Question", choices[selected], key=f"question-{selected}")
        if st.button("Find evidence", type="primary"):
            index = prepare_demo(home / "demo").searcher("bilingual-demo", None)
            st.session_state.demo_answer = answer(query, index.search(query), language=selected)
        if st.session_state.get("demo_answer", {}).get("query") == query:
            source_view(st, st.session_state.demo_answer)
        return
    st.session_state["view"] = "custom"
    st.info("Inputs stay in a temporary local workspace. Online mode sends retrieved passages to the endpoint you choose.")
    work = Workspace(home / "custom")
    uploaded = st.file_uploader("Your PDF or UTF-8 text documents", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Build session index", disabled=not uploaded):
        try:
            names = [Path(file.name).name for file in uploaded]
            if len(set(names)) != len(names):
                raise ValueError("Use unique file names in this session.")
            folder = Path(tempfile.mkdtemp(dir=home))
            for file, name in zip(uploaded, names):
                member(folder, name).write_bytes(file.getvalue())
            result = work.ingest(folder, "session")
            st.session_state.custom_profiles = result["language_profiles"]
            st.session_state.custom_inputs = folder
            work.index("session", None)
            st.session_state.custom_ready = True
            st.session_state.custom_answer = None
            st.success("Index built")
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    if st.session_state.get("custom_profiles"):
        with st.expander("Detected document languages"):
            for filename, profile in st.session_state.custom_profiles.items():
                labels = ", ".join(profile["languages"]) or ", ".join(profile["scripts"]) or "unknown"
                st.text(f"{filename}: {profile['classification']} ({labels})")
    with st.form("question-custom"):
        query = st.text_input("Ask your documents")
        lang = st.selectbox("Answer language", ["auto", "English", "Hebrew"])
        method = st.selectbox("Retrieval", ["hybrid", "lexical", "dense"])
        mode = st.selectbox("Generator", ["demo", "local", "online"])
        endpoint = st.text_input("Model base URL", placeholder="Set only for local or online mode")
        model = st.text_input("Model name")
        token = st.text_input("Credential environment variable name", placeholder="RAG_API_TOKEN")
        scope = st.checkbox("I allow online mode to send retrieved excerpts to this endpoint")
        guide = st.text_input("Optional answer guidance")
        submitted = st.form_submit_button("Answer with sources", disabled=not st.session_state.get("custom_ready"))
    if submitted:
        try:
            generator = get_generator(mode, endpoint or None, model or None, token or None, scope)
            hits = work.searcher("session", None).search(query, method=method)
            st.session_state.custom_answer = answer(query, hits, generator, language=lang,
                                                    guideline=resolve_guidelines(question=guide))
        except (ValueError, RuntimeError, OSError) as exc:
            st.session_state.custom_answer = None
            st.error(str(exc))
    if st.session_state.get("custom_answer"):
        source_view(st, st.session_state.custom_answer, st.session_state.get("custom_inputs"))
    st.caption("Use the CLI for boundary review, batch, two-collection comparison and local history.")


if __name__ == "__main__":
    app()
