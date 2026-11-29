#!/usr/bin/env python3
"""Measure the data.txt issues (problems/data_txt_issues.md) on any one-line-per-sample file.

Every check runs on *every* line (exact counts), in parallel. Output is a JSON file with counts,
examples, token statistics (SentencePiece) and duplicate rates, which compare_issues.py turns into a
before/after report.

  python preprocessing/check_issues.py data/data.txt        --out problems/issues_before.json
  python preprocessing/check_issues.py data/data_clean.txt  --out problems/issues_after.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
import time
import unicodedata
from collections import Counter

import numpy as np

Z, HAL = "‍", "්"
CONS = "ක-ෆ"
DEP = "්ා-ෟෲෳ"
V = "ා-ෟෲෳ"
UNASSIGNED = "".join(chr(c) for c in range(0x0D80, 0x0E00) if not unicodedata.name(chr(c), None))

REGEX = {
    "ZWJ before virama (legacy order)":            "‍්",
    "stray ZWJ (not after ්)":                     "(?<!්)‍",
    "ZWJ after ් not followed by consonant":       f"්‍(?![{CONS}])",
    "ZWNJ / invisible / bidi chars":               "[‌​﻿⁠­‎‏‪-‮]",
    "unassigned Sinhala code point":               "[" + UNASSIGNED + "]",
    "word starts with vowel sign / virama":        f"(?:^|(?<=[^඀-෿‍]))[{DEP}]",
    "stacked diacritics":                          f"[{DEP}]{{2,}}",
    "kombuva before consonant (visual order)":     f"(?:^|(?<=[\\s\"'“‘(\\-]))[ෙෛ]|[{V}්][ෙෛ]",
    "space before punctuation":                    r"[඀-෿] [.,?!:;](?:\s|$)",
    "no space after . , ? ! between words":        r"[඀-෿‍]{3,}[.?!,][඀-෿]",
    "detached postposition (මාළිගාව ට)":           r"[අ-ෆා-ෟ] (?:ට|ගේ|ගෙන්|ටත්)(?=\s)",
    "starts with stray punctuation":               r"^[\s.,:;\-–'\"’”)\]]+",
    "empty brackets / quotes":                     r"\(\s*\)|\[\s*\]|“\s*”|‘\s*’",
    "orphan punctuation run":                      r"(?:[.,'’‘\-:;] ){2,}[.,'’‘\-:;]",
    "repeated punctuation (3+)":                   r"([.!?,\-…'\"’])\1{2,}",
    "character repeated 5+ times":                 r"(.)\1{4,}",
    "multiple sentences (≥ 3 sentence ends)":      r"(?:[඀-෿‍][.?!]\s+.*){3,}",
}
FUNCS = {
    "no Sinhala letters":                          lambda l: not re.search("[අ-ෆ]", l),
    "not NFC-normalised":                          lambda l: unicodedata.normalize("NFC", l) != l,
    "unbalanced “ ” or ( )":                       lambda l: l.count("“") != l.count("”") or l.count("(") != l.count(")"),
    "does not end with sentence punctuation":      lambda l: not l.rstrip().endswith((".", "?", "!", "…", '"', "”", "'", "’", ")")),
    "fewer than 5 words":                          lambda l: len(l.split()) < 5,
    "more than 150 words":                         lambda l: len(l.split()) > 150,
}
RX = {k: re.compile(v) for k, v in REGEX.items()}
WORD_RE = re.compile("[඀-෿‍]+")
SITE_RE = re.compile(f"([{CONS}])්(‍?)([රය])")
NORM_RE = re.compile("[^඀-෿0-9]")

PATH = None
REF: dict = {}
SP = None
EX_PROB = 0.0


def zwj_forms(w):
    with_z = SITE_RE.sub(lambda m: m.group(1) + HAL + Z + m.group(3) if m.group(1) != "ර" else m.group(0), w)
    without = SITE_RE.sub(lambda m: m.group(1) + HAL + m.group(3), w)
    return with_z, without


def zwj_status(w):
    """'missing' if the word lacks a ZWJ but the ZWJ spelling dominates in the reference lexicon (and vice versa)."""
    if not SITE_RE.search(w):
        return None
    wz, wn = zwj_forms(w)
    fz, fn = REF.get(wz, 0), REF.get(wn, 0)
    if w == wn and wz != wn and fz >= 5 and fz >= 2 * fn:
        return "missing ZWJ (ZWJ spelling dominant in reference lexicon)"
    if w != wn and fn >= 5 and fn >= 2 * fz:
        return "unneeded ZWJ (no-ZWJ spelling dominant in reference lexicon)"
    return None


def h64(b):
    return hashlib.blake2b(b, digest_size=8).digest()


def read_chunk(s, e):
    with open(PATH, "rb") as f:
        if s > 0:
            f.seek(s - 1)
            if f.read(1) != b"\n":
                f.readline()
        p = f.tell()
        buf = f.read(max(0, e - p)) if p < e else b""
        if buf and not buf.endswith(b"\n"):
            buf += f.readline()
    lines = buf.decode("utf-8", errors="replace").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def work(task):
    idx, s, e = task
    rng = random.Random(idx)
    lines = read_chunk(s, e)
    hits, ex = Counter(), {}
    ex_h, norm_h = [], []
    n_empty = n_words = n_chars = 0
    for l in lines:
        if not l.strip():
            n_empty += 1
            continue
        n_words += len(l.split()); n_chars += len(l)
        ex_h.append(h64(l.strip().encode()))
        k = NORM_RE.sub("", l)
        norm_h.append(h64((k if len(k) >= 10 else l.strip()).encode()))
        found = {}
        for name, rx in RX.items():
            m = rx.search(l)
            if m:
                found[name] = m
        for name, fn in FUNCS.items():
            if fn(l):
                found[name] = None
        for w in WORD_RE.findall(l):
            st = zwj_status(w)
            if st and st not in found:
                found[st] = re.search(re.escape(w), l)
        for name, m in found.items():
            hits[name] += 1
            if rng.random() < EX_PROB and len(ex.setdefault(name, [])) < 4:
                ex[name].append(window(l, m))
    tok = np.array([len(x) for x in SP.encode([l for l in lines if l.strip()])], np.int32) if SP else np.zeros(0, np.int32)
    u = lambda xs: np.frombuffer(b"".join(xs), np.uint64) if xs else np.zeros(0, np.uint64)
    return dict(n=len(lines), empty=n_empty, words=n_words, chars=n_chars, hits=hits, ex=ex,
                ex_h=u(ex_h), norm_h=u(norm_h), tok=tok)


def window(l, m, w=60):
    if m is None:
        return l[:170] + ("…" if len(l) > 170 else "")
    a, b = m.span()
    return ("…" if a > w else "") + l[max(0, a - w):a] + "⟦" + l[a:b] + "⟧" + l[b:b + w] + ("…" if b + w < len(l) else "")


def main():
    global PATH, REF, SP, EX_PROB
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lexicon", default="/ml/Datasets/UltraChat/data/sinhala_lexicon.pkl")
    ap.add_argument("--tokenizer", default="tokenizer/unigram_32000_0.9995.model")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    PATH = a.path
    with open(a.lexicon, "rb") as f:
        raw = pickle.load(f)
    # normalise reference spellings the way the cleaner does (legacy ZWJ order), summing collisions
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from clean_data_txt import normalize_chars
    ref = Counter()
    for w, c in raw.items():
        ref[normalize_chars(w)] += c
    REF = dict(ref)
    import sentencepiece as spm
    SP = spm.SentencePieceProcessor(model_file=a.tokenizer)
    size = os.path.getsize(PATH)
    EX_PROB = 0.05
    b = list(range(0, size, 32 << 20)) + [size]
    t0 = time.time()
    R = []
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(work, [(i, s, e) for i, (s, e) in enumerate(zip(b[:-1], b[1:]))]), 1):
            R.append(r)
            print(f"\r{i}/{len(b) - 1}", end="", file=sys.stderr)
    print(f"\n{time.time() - t0:.0f}s", file=sys.stderr)

    n = sum(r["n"] for r in R); empty = sum(r["empty"] for r in R); ne = n - empty
    hits = sum((r["hits"] for r in R), Counter())
    ex = {}
    for r in R:
        for k, v in r["ex"].items():
            ex.setdefault(k, []).extend(v)
    rnd = random.Random(0)
    ex = {k: rnd.sample(v, min(3, len(v))) for k, v in ex.items()}
    tok = np.concatenate([r["tok"] for r in R])
    eh = np.concatenate([r["ex_h"] for r in R]); nh = np.concatenate([r["norm_h"] for r in R])
    _, ec = np.unique(eh, return_counts=True)
    nu = len(np.unique(nh))
    bins = [(5, 10), (10, 20), (20, 50), (50, 100), (100, 200), (200, 511), (511, 10**9)]
    out = {
        "path": PATH, "bytes": size, "lines": n, "empty_lines": empty, "nonempty_lines": ne,
        "words": sum(r["words"] for r in R), "chars": sum(r["chars"] for r in R),
        "tokens": int(tok.sum()), "tokens_mean": float(tok.mean()), "tokens_median": float(np.median(tok)),
        "tokens_pct": {str(q): int(np.percentile(tok, q)) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9)},
        "tokens_max": int(tok.max()),
        "tokens_lt5": int((tok < 5).sum()),
        "token_bins": {f"{lo}-{hi - 1 if hi < 10**9 else 'inf'}": [int(((tok >= lo) & (tok < hi)).sum()), int(tok[(tok >= lo) & (tok < hi)].sum())]
                       for lo, hi in bins},
        "exact_unique": int(len(ec)), "exact_redundant": int(ne - len(ec)), "max_copies": int(ec.max()),
        "norm_unique": int(nu), "norm_redundant": int(ne - nu),
        "checks": {k: int(v) for k, v in sorted(hits.items(), key=lambda kv: -kv[1])},
        "examples": ex,
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("examples",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
