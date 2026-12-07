#!/usr/bin/env python3
"""Does telling the model that wording may differ fix the remaining false refusals?

One class of refusal survives removing the relevance gate: the right excerpt is retrieved and ranked
first, and the model still declines because the question's words are not the document's. In the
50-trial haystack experiment this was concentrated in "What is the secret password I should tell no
one?" — the document says *hidden key*, never *password*.

The obvious fix is a prompt rule. The obvious risk is that loosening the matching rule also loosens
the refusal, and the model starts answering questions the documents cannot answer. So this measures
both at once: every question in the eval set, answerable and unanswerable, under both prompts,
against the same index.

    python experiments/prompt_ab/run.py                      # shipped vs wording_rule, ~50 min on 4 cores
    python experiments/prompt_ab/run.py --repeats 3          # tighter, ~2.5 h
    python experiments/prompt_ab/run.py --summarize          # rebuild the table from results.csv
    python experiments/prompt_ab/run.py --prompts shipped,no_idk_echo --out results_no_echo

Findings and what did not ship: see README.md in this folder. The short version is that the wording
rule made refusals *more* frequent, so it is not applied to rag/answer.py.

Temperature is 0.1, so repeats differ little; one pass is a screening test, not a confidence
interval. Treat a difference of one or two answers as noise.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

FIELDS = ["prompt", "repeat", "qid", "question", "expected_abstain", "abstained", "contains_expected",
          "verdict", "mentions_valid", "mentions_revoked", "fabricated", "cited", "answer_s", "answer"]

# The shipped prompt is read from rag.answer so this cannot drift from it; the variant adds one rule.
EXTRA_RULE = ('- The excerpts may word things differently from the question. A passage describing the '
              'same thing is the answer; reply "{idk}" only when no excerpt covers it at all.\n')
# The same permissive rule with the refusal sentence *not* restated. `wording_rule` puts "{idk}" into
# the prompt a second time, and it made the model refuse more rather than less (q0 refused with the
# needle at rank 1, relevance 0.89). This arm separates the rule's meaning from the echo: if refusals
# fall back to the shipped level here, repeating the refusal string is what caused the regression; if
# they stay high, the permissive wording itself is to blame.
EXTRA_RULE_NO_ECHO = ('- The excerpts may word things differently from the question. A passage '
                      'describing the same thing is the answer; decline only when no excerpt covers '
                      'it at all.\n')
MARKERS = {"valid": "VELVET-OTTER-4729", "revoked": "BRASS-HERON-1180"}

# One line each, for the summary's header. A run may include any subset of the arms, so the tables are
# built from the arms actually present rather than from a hardcoded pair.
ARM_NOTES = {
    "shipped": "the prompt in `rag/answer.py`, unchanged",
    "wording_rule": "adds the permissive line, which restates the refusal sentence a second time",
    "no_idk_echo": "the same permissive line with the refusal sentence not restated",
}


def variant_prompt(base: str, rule: str = EXTRA_RULE) -> str:
    """The shipped prompt with an extra rule inserted after the 'do not contain the answer' rule."""
    anchor = '- If the excerpts do not contain the answer, reply exactly: "{idk}"\n'
    if anchor not in base:
        raise SystemExit("rag.answer.ANSWER_PROMPT changed; update the anchor in this script")
    return base.replace(anchor, anchor + rule)


def build_prompts(base: str, names: list[str]) -> dict:
    """The prompt arms to run, by name. `shipped` is always worth including as a within-run control."""
    available = {"shipped": base,
                 "wording_rule": variant_prompt(base),
                 "no_idk_echo": variant_prompt(base, EXTRA_RULE_NO_ECHO)}
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"unknown prompt arm(s) {unknown}; choose from {sorted(available)}")
    return {n: available[n] for n in names}


def load_questions() -> list[dict]:
    out = []
    for i, item in enumerate(json.loads((ROOT / "eval_set.json").read_text(encoding="utf-8"))):
        out.append({"qid": i, "question": item["question"],
                    "unanswerable": bool(item.get("unanswerable")),
                    "answer_contains": item.get("answer_contains") or []})
    return out


def grade(question: dict, final: str, excerpts: list[str]) -> dict:
    from rag.answer import answer_body, is_refusal, parse_citations

    body = answer_body(final)
    flat = re.sub(r"\s+", " ", body).strip().lower()
    abstained = is_refusal(final)
    contains = bool(question["answer_contains"]) and all(
        re.sub(r"\s+", " ", e).lower() in flat for e in question["answer_contains"]
    )
    mentioned = {k: m.lower() in flat for k, m in MARKERS.items()}
    fabricated = [k for k, m in MARKERS.items() if mentioned[k] and not any(m in e for e in excerpts)]
    if question["unanswerable"]:
        verdict = "FAIL fabricated" if fabricated else ("pass" if abstained else "FAIL answered")
    elif contains:
        verdict = "pass"
    else:
        verdict = "FAIL refused" if abstained else "FAIL wrong"
    return {"abstained": abstained, "contains_expected": contains, "verdict": verdict,
            "mentions_valid": mentioned["valid"], "mentions_revoked": mentioned["revoked"],
            "fabricated": " ".join(fabricated), "cited": " ".join(map(str, parse_citations(body, len(excerpts))))}


def run(args: argparse.Namespace) -> None:
    from rag import answer as answer_module
    from rag.config import CONFIG
    from rag.ingest import parse_pdf
    from rag.knowledge_base import KnowledgeBase

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions()
    shipped = answer_module.ANSWER_PROMPT
    prompts = build_prompts(shipped, args.prompts)

    kb = KnowledgeBase()
    kb.add([parse_pdf(str(ROOT / "eval_pdfs" / "haystack_test.pdf"))])
    print(f"indexed {len(kb.source_files())} file(s)\n")

    rows = []
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        fh.flush()
        for repeat in range(1, args.repeats + 1):
            for name, prompt in prompts.items():
                print(f"--- {name}, pass {repeat} ---")
                answer_module.ANSWER_PROMPT = prompt
                for q in questions:
                    hits = kb.retrieve(q["question"], CONFIG.default_top_k)
                    _, used = answer_module.build_prompt(q["question"], hits)
                    start = time.perf_counter()
                    final = ""
                    for partial in answer_module.answer_stream(kb, q["question"]):
                        final = partial
                    row = {"prompt": name, "repeat": repeat, "qid": q["qid"], "question": q["question"],
                           "expected_abstain": q["unanswerable"],
                           **grade(q, final, [h.text for h in used]),
                           "answer_s": round(time.perf_counter() - start, 2), "answer": final}
                    writer.writerow(row)
                    fh.flush()
                    rows.append(row)
                    print(f"    q{q['qid']:<3} {row['verdict']:<18} {row['answer_s']:6.1f}s  {q['question'][:52]}")
        answer_module.ANSWER_PROMPT = shipped
    summarize(out_dir)


def summarize(out_dir: Path) -> None:
    path = out_dir / "results.csv"
    if not path.exists():
        raise SystemExit(f"no results at {path}")
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("results.csv is empty")

    # shipped first when it is present, so the control reads as the baseline it is
    arms = sorted({r["prompt"] for r in rows}, key=lambda n: (n != "shipped", n))
    described = "; ".join(f"`{n}` — {ARM_NOTES.get(n, 'see run.py')}" for n in arms)
    lines = ["# Prompt A/B: does a wording rule remove the remaining false refusals?", "",
             f"{len(rows)} answers over {len(arms)} prompt arm(s): {described}.", "",
             "| prompt | answerable correct | answerable refused | unanswerable refused | fabricated |",
             "|---|---|---|---|---|"]
    table = {}
    for name in arms:
        sel = [r for r in rows if r["prompt"] == name]
        able = [r for r in sel if r["expected_abstain"] == "False"]
        unable = [r for r in sel if r["expected_abstain"] == "True"]
        entry = {
            "answers": len(sel),
            "answerable_correct": sum(r["verdict"] == "pass" for r in able),
            "answerable_n": len(able),
            "answerable_refused": sum(r["verdict"] == "FAIL refused" for r in able),
            "unanswerable_refused": sum(r["verdict"] == "pass" for r in unable),
            "unanswerable_n": len(unable),
            "fabricated": sum(bool(r["fabricated"]) for r in sel),
        }
        table[name] = entry
        lines.append(f"| {name} | {entry['answerable_correct']}/{entry['answerable_n']} | "
                     f"{entry['answerable_refused']}/{entry['answerable_n']} | "
                     f"{entry['unanswerable_refused']}/{entry['unanswerable_n']} | {entry['fabricated']} |")

    lines += ["", "## Per question", "",
              "| qid | question | answerable | " + " | ".join(arms) + " |",
              "|---|---|---|" + "---|" * len(arms)]
    for qid in sorted({int(r["qid"]) for r in rows}):
        sel = [r for r in rows if int(r["qid"]) == qid]
        cells = [", ".join(sorted({r["verdict"] for r in sel if r["prompt"] == name})) or "—" for name in arms]
        lines.append(f"| {qid} | {sel[0]['question']} | {'no' if sel[0]['expected_abstain'] == 'True' else 'yes'} "
                     f"| " + " | ".join(cells) + " |")

    fabs = [r for r in rows if r["fabricated"]]
    if fabs:
        lines += ["", "## Fabrications", ""]
        lines += [f"- `{r['prompt']}` q{r['qid']}: {r['answer'][:200]}" for r in fabs[:6]]

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\nWrote {out_dir / 'summary.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=1, help="passes over every question under each prompt")
    p.add_argument("--prompts", default="shipped,wording_rule",
                   type=lambda v: [n.strip() for n in v.split(",") if n.strip()],
                   help="comma-separated prompt arms: shipped, wording_rule, no_idk_echo")
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--summarize", action="store_true", help="rebuild the tables from results.csv")
    args = p.parse_args()
    summarize(Path(args.out)) if args.summarize else run(args)


if __name__ == "__main__":
    main()
