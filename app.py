"""Gradio front-end for the document Q&A pipeline.

    python app.py

Settings come from environment variables (see rag/config.py and README).
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import gradio as gr

from rag import llm
from rag.answer import answer_stream
from rag.config import CONFIG
from rag.ingest import IngestError, parse_pdf
from rag.knowledge_base import KnowledgeBase, init_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

# With RAG_PERSIST_DIR set, everyone shares one on-disk knowledge base (meant for private, single-user use).
# Otherwise each browser session gets its own in-memory one, so users never see each other's documents.
SHARED_KB: Optional[KnowledgeBase] = None


def _session_kb(state: Optional[KnowledgeBase]) -> tuple[KnowledgeBase, Optional[KnowledgeBase]]:
    if SHARED_KB is not None:
        return SHARED_KB, state
    if state is None:
        state = KnowledgeBase()
    return state, state


def process_pdfs(files, state, progress=gr.Progress()):
    if not files:
        return "⚠️ Please upload at least one PDF first.", state, gr.update()
    kb, state = _session_kb(state)

    paths = [f if isinstance(f, str) else f.name for f in files]
    parsed, problems = [], []
    for i, path in enumerate(paths):
        name = os.path.basename(path)
        progress((i, len(paths)), desc=f"Reading {name}")
        try:
            parsed.append(parse_pdf(path))
        except IngestError as exc:
            problems.append(f"- **{name}** skipped: {exc}")
        except Exception:  # never let one bad file sink the whole batch
            log.exception("Failed to ingest %s", name)
            problems.append(f"- **{name}** skipped: it could not be read (see the server log)")

    progress(0.95, desc="Embedding and indexing")
    added, chunks, duplicates = kb.add(parsed)

    lines = []
    if added:
        pages = sum(len(d.pages) for d in added)
        ocr = sum(d.ocr_pages for d in added)
        lines.append(f"✅ Indexed {len(added)} file(s): {pages} pages ({ocr} via OCR) into {chunks} chunks.")
    if duplicates:
        lines.append("ℹ️ Already indexed, skipped: " + ", ".join(duplicates))
    if problems:
        lines.append("\n".join(problems))
    if kb.is_empty:
        lines.append("⚠️ Nothing is indexed yet.")
    else:
        lines.append(f"Ready — {len(kb.source_files())} file(s) searchable.")
    return "\n\n".join(lines), state, gr.update(choices=kb.source_files())


def forget_documents(state):
    """Drop this session's documents. A browser session's index otherwise lives until the app stops."""
    if SHARED_KB is not None:
        return ("ℹ️ This server uses one shared index (RAG_PERSIST_DIR); it is not cleared from here.",
                state, gr.update(), gr.update())
    return "🧹 Documents removed. Upload PDFs to start again.", None, gr.update(choices=[], value=[]), None


def respond(message, history, top_k, files, state):
    if not message or not message.strip():
        yield history, "", state
        return
    kb, state = _session_kb(state)
    prior = list(history or [])
    history = [
        *prior,
        {"role": "user", "content": message},
        {"role": "assistant", "content": "…"},
    ]
    yield history, "", state
    try:
        for partial in answer_stream(kb, message, prior, int(top_k), files or None):
            history[-1] = {"role": "assistant", "content": partial}
            yield history, "", state
    except Exception:
        # The reason goes to the log, not to the browser: it can carry file paths and model internals.
        log.exception("Answer failed")
        history[-1] = {"role": "assistant",
                       "content": "⚠️ Something went wrong answering that. The details are in the "
                                  "server log; try again, or ask a shorter question."}
        yield history, "", state


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Document Q&A") as demo:
        state = gr.State(None)
        gr.Markdown(
            "## \U0001f4da Document Q&A\n"
            "Upload PDFs (digital or scanned) and ask questions. Answers come only from your documents, "
            "with page citations."
        )
        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(type="messages", label="Chat", height=520)
                question = gr.Textbox(placeholder="Ask a question about your documents…", label="Your question")
                with gr.Row():
                    send = gr.Button("\U0001f4e4 Send", variant="primary")
                    clear = gr.Button("\U0001f5d1️ Clear chat")
                top_k = gr.Slider(
                    minimum=1, maximum=CONFIG.max_top_k, value=CONFIG.default_top_k, step=1,
                    label="Excerpts given to the model",
                    info="Fewer = faster; more = broader context",
                )
            with gr.Column(scale=1):
                pdfs = gr.File(label="\U0001f4c4 Upload PDF(s)", file_types=[".pdf"], file_count="multiple")
                process = gr.Button("\U0001f504 Process & Index")
                forget = gr.Button("\U0001f9f9 Remove my documents")
                status = gr.Markdown("Status: _waiting for upload_")
                file_filter = gr.Dropdown(
                    choices=SHARED_KB.source_files() if SHARED_KB else [],
                    value=[],
                    multiselect=True,
                    label="Search only these files",
                    info="Leave empty to search everything.",
                )

        process.click(process_pdfs, [pdfs, state], [status, state, file_filter])
        forget.click(forget_documents, [state], [status, state, file_filter, pdfs])
        chat_inputs = [question, chatbot, top_k, file_filter, state]
        chat_outputs = [chatbot, question, state]
        send.click(respond, chat_inputs, chat_outputs)
        question.submit(respond, chat_inputs, chat_outputs)
        clear.click(lambda: ([], ""), None, [chatbot, question])
    return demo


def main() -> None:
    global SHARED_KB
    auth = (CONFIG.username, CONFIG.password) if CONFIG.username and CONFIG.password else None
    share = CONFIG.share
    if share and auth is None:
        log.warning("RAG_SHARE ignored: a public link requires RAG_USERNAME and RAG_PASSWORD.")
        share = False

    init_models()
    if CONFIG.persist_dir:
        SHARED_KB = KnowledgeBase(CONFIG.persist_dir)
    log.info("Loading LLM (the first run downloads ~4 GB)…")
    llm.get_llm()  # load up front so the first question isn't the slow one

    build_ui().queue().launch(
        server_name=CONFIG.host, server_port=CONFIG.port, share=share, auth=auth,
        # One 300-dpi scan of a few hundred pages can tie the machine up for an hour; cap the input.
        max_file_size=f"{CONFIG.max_upload_mb}mb",
    )


if __name__ == "__main__":
    main()
