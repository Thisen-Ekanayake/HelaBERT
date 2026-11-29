#!/usr/bin/env python3
"""Clean the HelaBERT Sinhala pre-training corpus (one line = one sample).

Fixes the issues documented in problems/data_txt_issues.md. The input file is never modified.

Pass 1 (parallel): character-level normalisation (NFC, invisible chars, ZWJ order/stray ZWJ,
        doubled diacritics), then a word-frequency lexicon and line-repeat counts.
Pass 2 (parallel, order-preserving): lexicon-gated word repairs (ZWJ in conjuncts, legacy
        kombuva order, stacked diacritics), punctuation spacing/debris, line filters, and
        exact + normalised de-duplication (first occurrence kept).

ZWJ policy (same principle as UltraChat docs/sinhala_zwj_repair.md: never a blind replace):
  * canonical conjunct = C + ් + ZWJ + ර/ය. A ZWJ anywhere else is removed, and C ZWJ ් ZWJ becomes C ් ZWJ.
  * for each word with ර/ය conjunct sites, the ZWJ and no-ZWJ spellings are compared in the
    lexicon and the dominant attested one is used (so ශ්‍රී and ප්‍රකාශ get a ZWJ, while
    කාර්ය and සූර්ය, where the no-ZWJ repaya spelling dominates, keep none).
  * a word too rare to decide gets a ZWJ only if its conjunct cluster takes a ZWJ in >= 90% of the corpus
    (never after ර්).

Usage:
  python preprocessing/clean_data_txt.py --input data/data.txt --output data/data_clean.txt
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
from collections import Counter, defaultdict

import numpy as np

ZWJ, ZWNJ, HAL = "‍", "‌", "්"
CONS = "ක-ෆ"                              # consonants ක..ෆ
DEP = "්ා-ෟෲෳ"             # virama + dependent vowel signs
LETTER = "අ-ෆ"                            # independent vowels + consonants
UNASSIGNED = "".join(chr(c) for c in range(0x0D80, 0x0E00) if not unicodedata.name(chr(c), None))

# --- character level (pass 1 and 2) ---------------------------------------------------------
VOWEL = "ා-ෟෲෳ"                 # dependent vowel signs (no virama)
INVISIBLE_RE   = re.compile("[​﻿⁠­‎‏‪-‮‌" + UNASSIGNED + "]")
# Legacy converter order: C [vowel] ZWJ ් ZWJ X  ->  C ් ZWJ X [vowel]   (ශී‍්‍ර -> ශ්‍රී, කි‍්‍රකට් -> ක්‍රිකට්, ප‍්‍ර -> ප්‍ර)
LEGACY_CONJ    = re.compile(f"([{CONS}])([{VOWEL}]?)‍්‍?([{CONS}])")
# Same converter order without any ZWJ: C vowel ් ර/ය -> C ් ZWJ ර/ය vowel  (කි්රයා -> ක්‍රියා, ස්පේ්ර -> ස්ප්‍රේ)
LEGACY_CONJ2   = re.compile(f"([{CONS}])([{VOWEL}])්([රය])")
ZWJ_BEFORE_HAL = re.compile("‍+්")                         # leftover ZWJ ්  ->  ්
MULTI_ZWJ      = re.compile("‍{2,}")
STRAY_ZWJ      = re.compile("(?<!්)‍")                     # ZWJ not after ්
ZWJ_NO_CONS    = re.compile(f"්‍(?![{CONS}])")             # ් ZWJ not followed by consonant
DOUBLE_SIGN    = re.compile(f"([{DEP}])\\1+")                         # ිි -> ි, ්් -> ්


def normalize_chars(line: str, st: Counter | None = None) -> str:
    s = unicodedata.normalize("NFC", line)
    for name, rx, rep in (("invisible/unassigned removed", INVISIBLE_RE, ""),
                          ("ZWJ-before-virama reordered", LEGACY_CONJ, "\\1\u0dca\u200d\\3\\2"),
                          ("ZWJ-before-virama reordered", LEGACY_CONJ2, "\\1\u0dca\u200d\\3\\2"),
                          ("ZWJ-before-virama reordered", ZWJ_BEFORE_HAL, HAL),
                          ("stray ZWJ removed", MULTI_ZWJ, ZWJ),
                          ("stray ZWJ removed", STRAY_ZWJ, ""),
                          ("stray ZWJ removed", ZWJ_NO_CONS, HAL),
                          ("doubled diacritic collapsed", DOUBLE_SIGN, r"\1")):
        s2 = rx.sub(rep, s)
        if st is not None and s2 != s:
            st[name] += 1
        s = s2
    return s


WORD_RE = re.compile("[඀-෿‍]+")

# --- word level (pass 2) ----------------------------------------------------------------------
SITE_RE    = re.compile(f"([{CONS}])්(‍?)([රය])")   # C ් [ZWJ] ර/ය
KOMBU_RE   = re.compile(f"(?:^|(?<=[{DEP}ංඃ]))([ෙෛ])([{CONS}])([්ාෟ]?)")
STACK_RE   = re.compile(f"[{DEP}]{{2,}}")
KOMBU_MAP  = {"්": "ේ", "ා": "ො", "ෟ": "ෞ"}   # ෙC් -> Cේ, ෙCා -> Cො, ෙCෟ -> Cෞ
BROKEN_RE  = re.compile(f"(?:^|(?<=[^඀-෿‍]))[{DEP}]|[{DEP}]{{2,}}")

MIN_FREQ = 5
MIN_WORDS = 4                # punctuation is re-attached, so "ආදරය ?" -> "ආදරය?" loses a "word"
W: dict = {}                 # lexicon (set in main, inherited by forked workers)
ZWJ_CLUSTERS: set = set()
BOILER: set = set()
SAMPLE_EVERY = 4000          # keep roughly 1 in N changed lines per fix type as an example


def zwj_variant(w: str, with_zwj: bool, only_clusters=None) -> str:
    def rep(m):
        c, z, r = m.groups()
        if with_zwj:
            if c == "ර":                       # never build ZWJ after ර් (repaya)
                return m.group(0)
            if only_clusters is not None and (c + HAL + r) not in only_clusters:
                return m.group(0)
            return c + HAL + ZWJ + r
        return c + HAL + r
    return SITE_RE.sub(rep, w)


def fix_zwj_word(w: str) -> str:
    if not SITE_RE.search(w):
        return w
    cands = {w, zwj_variant(w, True), zwj_variant(w, False)}
    fo = W.get(w, 0)
    best = max(cands, key=lambda x: W.get(x, 0))
    fb = W.get(best, 0)
    if best != w and fb >= MIN_FREQ and fb >= 2 * fo:
        return best
    if fb < MIN_FREQ:                               # too rare to decide by word: cluster rule
        return zwj_variant(w, True, ZWJ_CLUSTERS)
    return w


def fix_kombu_word(w: str) -> str:
    def rep(m):
        k, c, tail = m.groups()
        if k == "ෙ" and tail:
            return c + KOMBU_MAP[tail]
        return c + k + tail
    return KOMBU_RE.sub(rep, w)


def fix_stack_word(w: str) -> str:
    m = STACK_RE.search(w)
    if not m:
        return w
    a, b = m.span()
    cands = [w[:i] + w[i + 1:] for i in range(a, b)]
    best = max(cands, key=lambda x: W.get(x, 0))
    if W.get(best, 0) >= MIN_FREQ:
        return fix_stack_word(best) if STACK_RE.search(best) else best
    return w


def fix_words(line: str, st: Counter) -> str:
    changed = set()

    def rep(m):
        w0 = w = m.group(0)
        w1 = fix_kombu_word(w)
        if w1 != w:
            changed.add("legacy kombuva order fixed"); w = w1
        w1 = fix_stack_word(w)
        if w1 != w:
            changed.add("stacked diacritic repaired"); w = w1
        w1 = fix_zwj_word(w)
        if w1 != w:
            changed.add("ZWJ added" if w1.count(ZWJ) > w.count(ZWJ) else "ZWJ removed (dominant no-ZWJ spelling)")
            w = w1
        return w if w != w0 else w0

    out = WORD_RE.sub(rep, line)
    for c in changed:
        st[c] += 1
    return out


# --- punctuation / debris (pass 2) -------------------------------------------------------------
SIN = "඀-෿‍"
SPACE_BEFORE_PUNCT = re.compile(f"(?<=[{SIN}0-9)\"”’]) +(?=[.,?!:;](?:[\\s\"”’)]|$))")
COMMA_NO_SPACE     = re.compile(f"(?<=[{SIN}])([,?!])(?=[{SIN}])")
DOT_NO_SPACE       = re.compile(f"([{SIN}]+)\\.(?=[{SIN}])")
EMPTY_BRACKETS     = re.compile(r"\(\s*\)|\[\s*\]|“\s*”|‘\s*’")
ORPHAN_RUN         = re.compile(r"(?:(?<=\s)|^)([,;:'’‘])(?:\s+[,;:'’‘])+(?=\s|$)")
SPACED_DOTS        = re.compile(r"(?:(?<=\s)|^)\.(?:\s+\.){2,}(?=\s|$)")
REPEAT_QE          = re.compile(r"([!?])\1+")
MANY_DOTS          = re.compile(r"\.{4,}")
MANY_ELLIPSIS      = re.compile(r"…{2,}")
SEPARATOR_RUN      = re.compile(r"([-_=*~#])\1{4,}")
LEADING_JUNK       = re.compile(r"^[\s.,;:!?)\]}\-–—…]+")
WS                 = re.compile(r"\s+")
LETTER_RE          = re.compile(f"[{LETTER}]")
SIN_CHAR_RE        = re.compile(f"[{SIN}]")


def dot_rep(m):
    word = m.group(1)
    if len(LETTER_RE.findall(word)) >= 3:          # real word -> sentence end; short chunks are abbreviations (එ.ජා.ප)
        return word + ". "
    return m.group(0)


def fix_punct(s: str, st: Counter) -> str:
    for name, rx, rep in (("separator / long repeat run removed", SEPARATOR_RUN, " "),
                          ("repeated punctuation collapsed", REPEAT_QE, r"\1"),
                          ("repeated punctuation collapsed", MANY_DOTS, "..."),
                          ("repeated punctuation collapsed", MANY_ELLIPSIS, "…"),
                          ("empty brackets/quotes removed", EMPTY_BRACKETS, " "),
                          ("orphan punctuation run removed", SPACED_DOTS, " "),
                          ("orphan punctuation run removed", ORPHAN_RUN, " "),
                          ("space before punctuation removed", SPACE_BEFORE_PUNCT, ""),
                          ("space added after punctuation", COMMA_NO_SPACE, r"\1 "),
                          ("space added after punctuation", DOT_NO_SPACE, dot_rep),
                          ("leading punctuation stripped", LEADING_JUNK, "")):
        s2 = rx.sub(rep, s)
        if s2 != s:
            st[name] += 1
        s = s2
    if s[:1] == "”" and s.count("”") > s.count("“"):
        s = s[1:]; st["leading punctuation stripped"] += 1
    elif s[:1] == "’" and s.count("’") > s.count("‘"):
        s = s[1:]; st["leading punctuation stripped"] += 1
    return WS.sub(" ", s).strip()


NORM_KEY_RE = re.compile("[^඀-෿0-9]")


def h64(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=8).digest()


def norm_key(s: str) -> bytes:
    k = NORM_KEY_RE.sub("", s)
    return h64((k if len(k) >= 10 else s).encode())


# --- chunked parallel I/O -----------------------------------------------------------------------
def read_chunk(path, s, e):
    with open(path, "rb") as f:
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


def pass1(task):
    path, s, e = task
    words, st, raw_hashes = Counter(), Counter(), []
    for line in read_chunk(path, s, e):
        raw_hashes.append(h64(line.strip().encode()))
        n = normalize_chars(line, st)
        words.update(WORD_RE.findall(n))
    return words, st, np.frombuffer(b"".join(raw_hashes), np.uint64) if raw_hashes else np.zeros(0, np.uint64)


def clean_line(line: str, st: Counter, ex: dict, rng: random.Random):
    if h64(line.strip().encode()) in BOILER:
        return None, "boilerplate (line seen >= --boilerplate-min times)"
    s0 = line
    local = Counter()
    s = normalize_chars(line, local)
    s = fix_words(s, local)
    s = fix_punct(s, local)
    for k in local:
        st[k] += 1
        if rng.random() * SAMPLE_EVERY < 1 and len(ex.setdefault(k, [])) < 12:
            ex[k].append((s0, s))
    if BROKEN_RE.search(s):
        return None, "broken encoding (unrepairable)"
    n_let = len(LETTER_RE.findall(s))
    if n_let < 3:
        return None, "no Sinhala letters"
    nonspace = len(s) - s.count(" ")
    if len(SIN_CHAR_RE.findall(s)) / max(nonspace, 1) < 0.5:
        return None, "mostly non-Sinhala (digits/punct)"
    if len(s.split()) < MIN_WORDS:
        return None, f"too short after cleaning (< {MIN_WORDS} words)"
    if s != s0:
        st["lines changed"] += 1
    return s, None


def pass2(task):
    path, s, e, idx = task
    st, ex, drops = Counter(), {}, Counter()
    rng = random.Random(idx)
    out, keys = [], []
    drop_ex = defaultdict(list)
    for line in read_chunk(path, s, e):
        c, why = clean_line(line, st, ex, rng)
        if c is None:
            drops[why] += 1
            if len(drop_ex[why]) < 6 and rng.random() < 0.002:
                drop_ex[why].append(line)
            continue
        out.append(c); keys.append(norm_key(c))
    return idx, out, keys, st, ex, drops, dict(drop_ex)


def build_clusters(lex):
    z, nz = Counter(), Counter()
    for w, f in lex.items():
        for m in SITE_RE.finditer(w):
            key = m.group(1) + HAL + m.group(3)
            (z if m.group(2) else nz)[key] += f
    return {k for k in z if z[k] >= 50 and z[k] / (z[k] + nz[k]) >= 0.9 and not k.startswith("ර")}


def main():
    global W, ZWJ_CLUSTERS, BOILER
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/data.txt")
    ap.add_argument("--output", default="data/data_clean.txt")
    ap.add_argument("--extra-lexicon", default="/ml/Datasets/UltraChat/data/sinhala_lexicon.pkl",
                    help="ZWJ-verified lexicon pickle {word: freq} merged into the corpus counts ('' to skip)")
    ap.add_argument("--boilerplate-min", type=int, default=1000,
                    help="drop *every* copy of lines seen at least this often (templates); dedup already keeps one copy of the rest")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--chunk-mb", type=int, default=64)
    ap.add_argument("--examples", default="problems/cleaning_examples.md")
    args = ap.parse_args()
    assert os.path.abspath(args.input) != os.path.abspath(args.output), "refusing to overwrite the input"

    size = os.path.getsize(args.input)
    cb = args.chunk_mb << 20
    bounds = list(range(0, size, cb)) + [size]
    ranges = list(zip(bounds[:-1], bounds[1:]))
    ctx = mp.get_context("fork")
    T0 = time.time()

    # ---- pass 1
    words, st1, hashes = Counter(), Counter(), []
    with ctx.Pool(args.workers) as pool:
        for i, (wc, s, h) in enumerate(pool.imap_unordered(pass1, [(args.input, a, b) for a, b in ranges]), 1):
            words.update(wc); st1.update(s); hashes.append(h)
            print(f"\rpass 1: {i}/{len(ranges)} chunks", end="", file=sys.stderr)
    print(f"\npass 1 done in {time.time() - T0:.0f}s: {len(words):,} word types", file=sys.stderr)
    if args.extra_lexicon and os.path.exists(args.extra_lexicon):
        with open(args.extra_lexicon, "rb") as f:
            extra = pickle.load(f)
        for w, f_ in extra.items():
            words[normalize_chars(w)] += f_
        print(f"merged extra lexicon: {len(extra):,} types", file=sys.stderr)
    W = dict(words); del words
    ZWJ_CLUSTERS = build_clusters(W)
    u, c = np.unique(np.concatenate(hashes), return_counts=True); del hashes
    BOILER = {int(x).to_bytes(8, sys.byteorder) for x in u[c >= args.boilerplate_min]}
    n_boiler_lines = int(c[c >= args.boilerplate_min].sum()); del u, c
    print(f"ZWJ clusters (>=90% ZWJ): {len(ZWJ_CLUSTERS)}; boilerplate lines: {len(BOILER):,} distinct / {n_boiler_lines:,} total",
          file=sys.stderr)

    # ---- pass 2 (ordered, dedup in main process)
    T1 = time.time()
    seen = set()
    st, drops, ex, drop_ex = Counter(), Counter(), {}, defaultdict(list)
    n_in = n_out = n_dup = 0
    tmp = args.output + ".tmp"
    with ctx.Pool(args.workers) as pool, open(tmp, "w", encoding="utf-8") as fo:
        tasks = [(args.input, a, b, i) for i, (a, b) in enumerate(ranges)]
        for k, (idx, out, keys, s, e, d, dex) in enumerate(pool.imap(pass2, tasks, chunksize=1), 1):
            st.update(s); drops.update(d); n_in += len(out) + sum(d.values())
            for name, pairs in e.items():
                ex.setdefault(name, []).extend(pairs)
            for name, ls in dex.items():
                drop_ex[name].extend(ls)
            buf = []
            for line, key in zip(out, keys):
                if key in seen:
                    n_dup += 1
                    continue
                seen.add(key); buf.append(line)
            n_out += len(buf)
            fo.write("\n".join(buf) + ("\n" if buf else ""))
            print(f"\rpass 2: {k}/{len(ranges)} chunks, kept {n_out:,} / {n_in:,}", end="", file=sys.stderr)
    os.replace(tmp, args.output)
    drops["duplicate (exact or normalised)"] = n_dup
    print(f"\npass 2 done in {time.time() - T1:.0f}s", file=sys.stderr)

    stats = {"input": args.input, "output": args.output, "lines_in": n_in, "lines_out": n_out,
             "dropped": dict(drops.most_common()), "line_fixes": dict(st.most_common()),
             "zwj_clusters": sorted(ZWJ_CLUSTERS), "seconds": round(time.time() - T0)}
    with open(args.output + ".stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    rnd = random.Random(0)
    with open(args.examples, "w", encoding="utf-8") as f:
        f.write(f"# Cleaning examples — `{args.input}` → `{args.output}`\n\n"
                "Random before/after pairs for each fix (lines may contain other fixes too), and examples of dropped lines.\n"
                "ZWJ is invisible: a word that looks unchanged usually had a ZWJ added, moved or removed.\n\n")
        f.write("## Fixes\n\n")
        for name, pairs in sorted(ex.items(), key=lambda kv: -st[kv[0]]):
            f.write(f"### {name} — {st[name]:,} lines\n\n| before | after |\n|---|---|\n")
            for a, b in rnd.sample(pairs, min(5, len(pairs))):
                cut = lambda x: (x[:220] + "…" if len(x) > 220 else x).replace("|", "\\|")
                f.write(f"| {cut(a)} | {cut(b)} |\n")
            f.write("\n")
        f.write("## Dropped lines\n\n")
        for name, n in drops.most_common():
            f.write(f"### {name} — {n:,} lines\n\n")
            for l in rnd.sample(drop_ex.get(name, []), min(5, len(drop_ex.get(name, [])))):
                f.write(f"- {l[:220]}\n")
            f.write("\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "zwj_clusters"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
