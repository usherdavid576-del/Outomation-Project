"""The generation half of RAG: follow-up rewriting, context budgeting, prompting, and citations."""
from __future__ import annotations

import re
from typing import Optional
from collections.abc import Iterator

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

_NUMBER_LIST = r"\d+(?:\s*(?:,|;|/|&|and|to|[-–—])\s*\d+)*"
_BRACKETS = re.compile(rf"\[\s*({_NUMBER_LIST})\s*\]")      # [1] [1][2] [1, 2] [1-3] [1 and 2]
_LOOSE_CITATION = re.compile(rf"\bexcerpts?\s*#?\s*({_NUMBER_LIST})", re.I)  # "(Excerpt 1)", "excerpts 2 and 3"
_RANGE = re.compile(r"(\d+)\s*(?:to|[-–—])\s*(\d+)")


def parse_citations(answer: str, count: int) -> list[int]:
    """Excerpt numbers the answer cites, in order, restricted to 1..count.

    Mistral does not always use the `[1]` the prompt asks for; `[1, 2]`, `[1-3]` and "(Excerpt 1)"
    all mean the same thing, and reading only `[1]` silently reported an answer as uncited.
    """
    found: list[int] = []
    for group in _BRACKETS.findall(answer) + _LOOSE_CITATION.findall(answer):
        expanded = _RANGE.sub(lambda m: " ".join(str(n) for n in _span(m)), group)
        found += [int(n) for n in re.findall(r"\d+", expanded)]
    return sorted({n for n in found if 1 <= n <= count})


def _span(match: re.Match) -> range:
    start, end = int(match.group(1)), int(match.group(2))
    return range(start, end + 1) if 0 < end - start <= 20 else range(start, start + 1)


def page_label(meta: dict) -> str:
    start, end = meta.get("page_start"), meta.get("page_end")
    return f"p. {start}" if start == end else f"pp. {start}–{end}"


def source_label(meta: dict) -> str:
    """What to show the user: the disambiguated name, so two files called statement.pdf stay apart."""
    return meta.get("display_name") or meta.get("source_file") or "?"


# The refusal sentence as the model actually emits it: sometimes verbatim, sometimes with a curly
# apostrophe, sometimes punctuated per word ("I. don't. know. based. on. the. provided. documents.").
# Built from IDK itself so the two cannot drift apart.
_IDK_PREFIX = re.compile(r"\W*" + r"\W*".join(re.findall(r"[A-Za-z]+", IDK)), re.I)


def answer_body(text: str) -> str:
    """The model's own words: without the sources block or the italic notes this module appends.

    Anything that grades or inspects an answer must start here. The notes ("_Weak keyword/semantic
    match…_", "_Searched for: …_") are our output, not the model's, and a grader that sees them
    mistakes a refusal for an answer purely because of how much text we stapled on after it.
    """
    body = text.split(SOURCES_SEPARATOR, 1)[0]
    paragraphs = body.split("\n\n")
    while len(paragraphs) > 1 and paragraphs[-1].strip().startswith("_"):
        paragraphs.pop()
    return "\n\n".join(paragraphs).strip()


def is_refusal(text: str) -> bool:
    """True when the reply declines to answer, rather than merely mentioning that it might.

    A refusal is the sentence the prompt asks for, at the start of the reply. What follows it is
    either nothing or the model restating the gap ("There is no information about the archivist's
    phone number in any of the excerpts"), so the sentence's position is what matters, not the
    length of what trails it. Callers that need to tell a bare refusal from "I don't know X, but
    excerpt 2 says Y" should check for citations as well.
    """
    return bool(_IDK_PREFIX.match(answer_body(text)))


# ---------------------------------------------------------------- follow-up questions

_REFERENTIAL = re.compile(
    r"\b(it|its|it's|they|them|their|that|those|these|this|he|she|his|her|hers|there|"
    r"same|above|previous|instead|also|too|either|one)\b|^\s*(and|but|what about|how about|why|ok)\b",
    re.I,
)


def needs_condensing(question: str) -> bool:
    """Whether a follow-up depends on the conversation, so the extra LLM call is worth its cost.

    On CPU the rewrite costs about as much as the answer itself, and most questions stand alone.
    """
    if _REFERENTIAL.search(question):
        return True
    return len(question.split()) <= 4  # "overtime?" needs context; a full sentence usually does not


def condense_question(question: str, history: list[dict]) -> str:
    """Turn "what about overtime?" into a standalone question using recent chat turns."""
    if not CONFIG.condense_followups or not history or not needs_condensing(question):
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
        block = f"[{len(used) + 1}] ({source_label(hit.meta)}, {page_label(hit.meta)})\n{hit.text}"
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
    cited = parse_citations(answer, len(used))
    if cited:
        header, shown = "**Sources cited**", [(i, used[i - 1]) for i in cited]
    else:
        header, shown = "**Retrieved excerpts** _(the answer did not cite any)_", list(enumerate(used, 1))
    lines = [header]
    for i, hit in shown:
        rel = f" · relevance {hit.relevance:.2f}" if hit.relevance is not None else ""
        lines.append(f"- [{i}] {source_label(hit.meta)}, {page_label(hit.meta)}{rel}")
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
        # Nothing was retrieved, so there is nothing to ground an answer in. With a file filter on,
        # that is almost always the filter's doing rather than a genuine gap in the documents, and
        # "I don't know" would send the user looking for the wrong problem.
        if files:
            yield ("⚠️ Nothing matched inside " + ", ".join(f"**{f}**" for f in files)
                   + ". Clear the file filter to search every document." + note)
        else:
            yield IDK + note
        return

    best = hits[0].rerank_score
    # A hard cutoff here refuses before the model ever sees the excerpts. Measured on 450 questions
    # whose answer *had* been retrieved, the old 0.02 cutoff refused 18.9% of them — the score is a
    # poor absolute measure of relevance (a misspelled question scores near zero with the right
    # excerpt at rank 1). It is off by default; when it is on, say so plainly.
    if best is not None and CONFIG.min_rerank_score > 0 and best < CONFIG.min_rerank_score:
        yield (f"{IDK}\n\n_(Not sent to the model: the best match scored {best:.3f}, below the "
               f"{CONFIG.min_rerank_score:.3f} cutoff set by RAG_MIN_RERANK_SCORE.)_{note}")
        return
    if best is not None and best < CONFIG.low_confidence_score:
        note = ("\n\n_Weak keyword/semantic match (top excerpt scored "
                f"{best:.3f}); check the cited pages._" + note)

    prompt, used = build_prompt(standalone, hits)
    if not used:
        yield "⚠️ The question is too long to fit alongside any document excerpts."
        return

    answer = ""
    for piece in llm.chat_stream(prompt, CONFIG.max_tokens, CONFIG.temperature):
        answer += piece
        yield answer

    answer = answer.strip() or IDK
    # A bare refusal has no sources worth listing. One that cites excerpts anyway still gets the
    # list, so the user can check what it was looking at.
    if is_refusal(answer) and not parse_citations(answer, len(used)):
        yield answer + note
    else:
        yield answer + SOURCES_SEPARATOR + format_sources(used, answer) + note
