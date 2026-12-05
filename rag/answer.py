"""The generation half of RAG: follow-up rewriting, context budgeting, prompting, and citations."""
from __future__ import annotations

import re
from typing import Iterator, Optional

from . import llm
from .config import CONFIG
from .knowledge_base import Hit, KnowledgeBase

IDK = "I don't know based on the provided documents."
SOURCES_SEPARATOR = "\n\n---\n"

ANSWER_PROMPT = """Answer the question using ONLY the numbered document excerpts below.

Rules:
- Use only facts stated in the excerpts. Do not use outside knowledge.
- If the excerpts do not contain the answer, reply exactly: "{idk}"
- After each fact, cite the excerpt it came from by its number in square brackets, e.g. [1] or [2][3].
- Be clear and concise.

EXCERPTS:
{context}

QUESTION: {question}"""

CONDENSE_PROMPT = """Rewrite the follow-up question so it can be understood on its own, using the conversation for context. If it already makes sense on its own, return it unchanged. Reply with the question only.

CONVERSATION:
{history}

FOLLOW-UP QUESTION: {question}"""

_CITATION = re.compile(r"\[(\d+)\]")


def page_label(meta: dict) -> str:
    start, end = meta.get("page_start"), meta.get("page_end")
    return f"p. {start}" if start == end else f"pp. {start}–{end}"


def _is_idk(text: str) -> bool:
    return IDK.lower().rstrip(".") in text.lower()


# ---------------------------------------------------------------- follow-up questions

def condense_question(question: str, history: list[dict]) -> str:
    """Turn "what about overtime?" into a standalone question using recent chat turns."""
    if not CONFIG.condense_followups or not history:
        return question
    turns = []
    for msg in history[-6:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).split(SOURCES_SEPARATOR, 1)[0][:400]
        turns.append(f"{role}: {content}")
    rewritten = llm.chat(
        CONDENSE_PROMPT.format(history="\n".join(turns), question=question), max_tokens=96, temperature=0.0
    ).strip()
    rewritten = rewritten.splitlines()[0].strip().strip('"') if rewritten else ""
    return rewritten or question


# ---------------------------------------------------------------- prompting

def build_prompt(question: str, hits: list[Hit]) -> tuple[str, list[Hit]]:
    """Fit as many excerpts as the context window allows, best first. Returns (prompt, excerpts_used)."""
    budget = (
        CONFIG.n_ctx
        - CONFIG.max_tokens
        - llm.count_tokens(ANSWER_PROMPT.format(idk=IDK, context="", question=question))
        - 64  # chat-template tokens and safety margin
    )
    used: list[Hit] = []
    blocks: list[str] = []
    for hit in hits:
        block = f"[{len(used) + 1}] ({hit.meta.get('source_file')}, {page_label(hit.meta)})\n{hit.text}"
        cost = llm.count_tokens(block + "\n\n")
        if cost > budget:
            break
        budget -= cost
        used.append(hit)
        blocks.append(block)
    prompt = ANSWER_PROMPT.format(idk=IDK, context="\n\n".join(blocks), question=question)
    return prompt, used


def format_sources(used: list[Hit], answer: str) -> str:
    """List the excerpts the answer actually cited (or all of them, flagged, if it cited none)."""
    cited = sorted({int(n) for n in _CITATION.findall(answer) if 1 <= int(n) <= len(used)})
    if cited:
        header, shown = "**Sources cited**", [(i, used[i - 1]) for i in cited]
    else:
        header, shown = "**Retrieved excerpts** _(the answer did not cite any)_", list(enumerate(used, 1))
    lines = [header]
    for i, hit in shown:
        rel = f" · relevance {hit.relevance:.2f}" if hit.relevance is not None else ""
        lines.append(f"- [{i}] {hit.meta.get('source_file')}, {page_label(hit.meta)}{rel}")
    return "\n".join(lines)


# ---------------------------------------------------------------- pipeline

def answer_stream(
    kb: KnowledgeBase,
    question: str,
    history: Optional[list[dict]] = None,
    top_k: int = CONFIG.default_top_k,
    files: Optional[list[str]] = None,
    mode: str = "hybrid_rerank",
) -> Iterator[str]:
    """Yield the growing answer; the last value yielded is the complete answer with its sources."""
    if kb.is_empty:
        yield "⚠️ No documents indexed yet. Upload PDFs and click **Process & Index** first."
        return

    standalone = condense_question(question, history or [])
    note = f"\n\n_Searched for: {standalone}_" if standalone != question else ""

    hits = kb.retrieve(standalone, top_k, files, mode)
    if not hits:
        yield IDK + note
        return

    best = hits[0].rerank_score
    if best is not None and best < CONFIG.min_rerank_score:
        # Nothing relevant enough: skip the (slow) LLM call entirely rather than invite a guess.
        yield f"{IDK}\n\n_(Best match scored {best:.2f}, below the {CONFIG.min_rerank_score:.2f} relevance cutoff.)_{note}"
        return

    prompt, used = build_prompt(standalone, hits)
    if not used:
        yield "⚠️ The question is too long to fit alongside any document excerpts."
        return

    answer = ""
    for piece in llm.chat_stream(prompt, CONFIG.max_tokens, CONFIG.temperature):
        answer += piece
        yield answer

    answer = answer.strip() or IDK
    if _is_idk(answer):
        yield answer + note
    else:
        yield answer + SOURCES_SEPARATOR + format_sources(used, answer) + note
