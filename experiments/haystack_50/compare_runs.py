#!/usr/bin/env python3
"""Did the ingestion fixes change retrieval, and in which direction?

The before and after runs use the same seeds, so trial *i* is built from the same shuffled lines
with the needles on the same pages in both. Only the ingestion code differs — header and footer
stripping now works, hyphens are repaired against the document's vocabulary, and the OCR trigger
also looks at image coverage. That makes this a paired comparison on identical inputs rather than
two independent samples, so the interesting quantity is the per-trial *difference*, and the
confidence interval belongs on that difference.

    python experiments/haystack_50/compare_runs.py
    python experiments/haystack_50/compare_runs.py --before results_before_fixes --after results

Intervals are 95% percentile bootstrap over whole trials (questions about one haystack are not
independent of each other), paired: each resample draws the same trials from both runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MODES = ("dense", "hybrid", "hybrid_rerank")
BOOTSTRAP = 2000


def load(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"missing {path}")
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def rank(row: str) -> int | None:
    return int(row) if row not in ("", None) else None


def needle_rows(rows: list[dict], mode: str) -> dict[tuple[str, str], int | None]:
    """(trial, qid) -> rank of the first chunk containing the asked-about key, needle arm only."""
    out = {}
    for r in rows:
        if r["variant"] != "needle" or r["mode"] != mode or not r["target"]:
            continue
        out[(r["trial"], r["qid"])] = rank(r[f"rank_{r['target']}"])
    return out


def hit(ranks: list[int | None], k: int) -> float:
    return mean(x is not None and x <= k for x in ranks) if ranks else float("nan")


def mrr(ranks: list[int | None], k: int) -> float:
    return mean(1 / x if x and x <= k else 0.0 for x in ranks) if ranks else float("nan")


def paired_bootstrap(before: dict, after: dict, metric, seed: int = 7) -> tuple[float, float, float]:
    """(difference, low, high) for metric(after) - metric(before), resampling whole trials."""
    shared = sorted({t for t, _ in before} & {t for t, _ in after})
    by_trial = {t: ([], []) for t in shared}
    for (trial, _), value in before.items():
        if trial in by_trial:
            by_trial[trial][0].append(value)
    for (trial, _), value in after.items():
        if trial in by_trial:
            by_trial[trial][1].append(value)
    flat_before = [v for t in shared for v in by_trial[t][0]]
    flat_after = [v for t in shared for v in by_trial[t][1]]
    point = metric(flat_after) - metric(flat_before)

    rng = random.Random(seed)
    diffs = []
    for _ in range(BOOTSTRAP):
        picked = [shared[rng.randrange(len(shared))] for _ in shared]
        b = [v for t in picked for v in by_trial[t][0]]
        a = [v for t in picked for v in by_trial[t][1]]
        diffs.append(metric(a) - metric(b))
    diffs.sort()
    return point, diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]


def control_scores(rows: list[dict]) -> dict[tuple[str, str], float]:
    """Top re-rank score on the needle-free twin: lower is better, it means less false confidence."""
    return {(r["trial"], r["qid"]): float(r["top1_rerank"])
            for r in rows
            if r["variant"] == "control" and r["mode"] == "hybrid_rerank" and r["top1_rerank"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", default="results_before_fixes")
    p.add_argument("--after", default="results")
    p.add_argument("--out", default="")
    args = p.parse_args()

    before = load(HERE / args.before / "retrieval.csv")
    after = load(HERE / args.after / "retrieval.csv")
    trials_before = len({r["trial"] for r in before if r["variant"] == "needle"})
    trials_after = len({r["trial"] for r in after if r["variant"] == "needle"})

    md = ["# Before and after the ingestion fixes", "",
          f"`{args.before}` has {trials_before} needle haystacks, `{args.after}` has {trials_after}. "
          "Seeds are shared, so the comparison below is paired over the trials present in both; "
          "95% intervals are a percentile bootstrap over whole trials on the *difference*.", "",
          "| mode | metric | before | after | difference (95% CI) |", "|---|---|---|---|---|"]
    out: dict = {"trials_before": trials_before, "trials_after": trials_after, "retrieval": []}
    for mode in MODES:
        b, a = needle_rows(before, mode), needle_rows(after, mode)
        if not b or not a:
            continue
        for label, metric in (("Hit@1", lambda r: hit(r, 1)), ("Hit@5", lambda r: hit(r, 5)),
                              ("MRR@5", lambda r: mrr(r, 5))):
            shared = sorted({t for t, _ in b} & {t for t, _ in a})
            fb = [v for (t, _), v in sorted(b.items()) if t in shared]
            fa = [v for (t, _), v in sorted(a.items()) if t in shared]
            diff, low, high = paired_bootstrap(b, a, metric)
            crosses = low <= 0 <= high
            md.append(f"| {mode} | {label} | {metric(fb):.3f} | {metric(fa):.3f} | "
                      f"{diff:+.3f} ({low:+.3f}, {high:+.3f}){'' if not crosses else ' — includes 0'} |")
            out["retrieval"].append({"mode": mode, "metric": label, "before": metric(fb),
                                     "after": metric(fa), "difference": diff, "ci": [low, high]})

    cb, ca = control_scores(before), control_scores(after)
    shared_q = sorted({q for _, q in cb} & {q for _, q in ca})
    if shared_q:
        md += ["", "## False confidence on the needle-free twin", "",
               "The top re-rank score when the answer is definitely absent. Lower is better: a high "
               "score here is the system being confident about a document that cannot answer. The "
               "unstripped running header used to give every chunk the document's title, which is "
               "why the question about the title scored high on an empty document.", "",
               "| qid | question | before | after |", "|---|---|---|---|"]
        out["control_scores"] = []
        questions = {r["qid"]: r["question"] for r in after}
        for qid in shared_q:
            vb = [v for (t, q), v in cb.items() if q == qid]
            va = [v for (t, q), v in ca.items() if q == qid]
            md.append(f"| {qid} | {questions.get(qid, '?')} | {mean(vb):.4f} | {mean(va):.4f} |")
            out["control_scores"].append({"qid": qid, "before": mean(vb), "after": mean(va)})

    text = "\n".join(md) + "\n"
    print(text)
    target = Path(args.out) if args.out else HERE / "before_after.md"
    target.write_text(text, encoding="utf-8")
    target.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
