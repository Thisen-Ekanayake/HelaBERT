#!/usr/bin/env python3
"""Render a before/after markdown report from two check_issues.py JSON files (+ cleaner stats).

  python preprocessing/compare_issues.py problems/issues_before.json problems/issues_after.json \
      --stats data/data_clean.txt.stats.json --out problems/before_after.md
"""
import argparse
import json


def pct(a, b):
    return 100 * a / b if b else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before"); ap.add_argument("after")
    ap.add_argument("--stats", default=None)
    ap.add_argument("--notes", default=None, help="markdown file inserted after the issue table (hand-written interpretation)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    B, A = json.load(open(a.before, encoding="utf-8")), json.load(open(a.after, encoding="utf-8"))
    S = json.load(open(a.stats, encoding="utf-8")) if a.stats else None
    nb, na = B["nonempty_lines"], A["nonempty_lines"]
    L = []
    w = L.append
    w(f"# `data.txt` cleaning: before vs. after\n")
    w(f"- **before:** `{B['path']}`\n- **after:** `{A['path']}` (produced by `preprocessing/clean_data_txt.py`)\n"
      f"- Every number is an **exact count over all lines** (`preprocessing/check_issues.py`). Tokens use the HelaBERT SentencePiece model.\n"
      f"- *Missing/unneeded ZWJ* is judged against the independent UltraChat ZWJ-verified lexicon, not the lexicon the cleaner built.\n")

    w("## Size\n\n| | before | after | change |\n|---|---:|---:|---:|")
    rows = [("file size (GiB)", B["bytes"] / 2**30, A["bytes"] / 2**30), ("lines (non-empty)", nb, na),
            ("empty lines", B["empty_lines"], A["empty_lines"]), ("words", B["words"], A["words"]),
            ("characters", B["chars"], A["chars"]), ("**SentencePiece tokens**", B["tokens"], A["tokens"]),
            ("tokens / line: mean", B["tokens_mean"], A["tokens_mean"]), ("tokens / line: median", B["tokens_median"], A["tokens_median"]),
            ("tokens / line: p90", B["tokens_pct"]["90"], A["tokens_pct"]["90"]), ("tokens / line: p99", B["tokens_pct"]["99"], A["tokens_pct"]["99"]),
            ("tokens / line: max", B["tokens_max"], A["tokens_max"]),
            ("tokens per word", B["tokens"] / B["words"], A["tokens"] / A["words"])]
    for name, x, y in rows:
        f = (lambda v: f"{v:,.2f}") if isinstance(x, float) else (lambda v: f"{v:,}")
        w(f"| {name} | {f(x)} | {f(y)} | {pct(y - x, x):+.1f}% |")

    w("\n### Tokens per line\n\n| tokens | before: lines | before: % tokens | after: lines | after: % tokens |\n|---|---:|---:|---:|---:|")
    for k in B["token_bins"]:
        bl, bt = B["token_bins"][k]; al, at = A["token_bins"][k]
        w(f"| {k} | {bl:,} ({pct(bl, nb):.1f}%) | {pct(bt, B['tokens']):.1f}% | {al:,} ({pct(al, na):.1f}%) | {pct(at, A['tokens']):.1f}% |")

    w("\n## Duplicates\n\n| | before | after |\n|---|---:|---:|")
    w(f"| exact redundant copies | {B['exact_redundant']:,} ({pct(B['exact_redundant'], nb):.2f}%) | {A['exact_redundant']:,} ({pct(A['exact_redundant'], na):.2f}%) |")
    w(f"| normalised redundant copies (Sinhala + digits only) | {B['norm_redundant']:,} ({pct(B['norm_redundant'], nb):.2f}%) | {A['norm_redundant']:,} ({pct(A['norm_redundant'], na):.2f}%) |")
    w(f"| max copies of one line | {B['max_copies']:,} | {A['max_copies']:,} |")

    w("\n## Issue checks (lines affected)\n\n| check | before | after | change in count |\n|---|---:|---:|---:|")
    names = list(dict.fromkeys(list(B["checks"]) + list(A["checks"])))
    for k in names:
        x, y = B["checks"].get(k, 0), A["checks"].get(k, 0)
        ch = f"{pct(y - x, x):+.1f}%" if x else "n/a"
        w(f"| {k} | {x:,} ({pct(x, nb):.2f}%) | {y:,} ({pct(y, na):.2f}%) | {ch} |")

    if a.notes:
        w("\n" + open(a.notes, encoding="utf-8").read().strip() + "\n")
    if S:
        w(f"\n## What the cleaner did\n\n{S['lines_in']:,} lines in → **{S['lines_out']:,} lines out** "
          f"({pct(S['lines_in'] - S['lines_out'], S['lines_in']):.2f}% removed), {S.get('seconds', 0)} s.\n")
        w("| dropped because | lines | % of input |\n|---|---:|---:|")
        for k, v in S["dropped"].items():
            w(f"| {k} | {v:,} | {pct(v, S['lines_in']):.2f}% |")
        w("\n| fix applied (lines touched; one line can have several) | lines |\n|---|---:|")
        for k, v in S["line_fixes"].items():
            w(f"| {k} | {v:,} |")
        w("\nBefore/after examples of every fix and dropped-line examples: [`cleaning_examples.md`](cleaning_examples.md).")

    w("\n## Remaining examples after cleaning\n")
    for k in names:
        exs = A["examples"].get(k, [])
        if exs and A["checks"].get(k, 0):
            w(f"**{k}** ({A['checks'][k]:,} lines)\n")
            for e in exs:
                w(f"- {e}")
            w("")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
