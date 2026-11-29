#!/usr/bin/env python3
"""Clean data/sinhala-1.5B-corpus.tsv into the HelaBERT line format (one sample per line).

Corpus-specific steps (see preprocessing/sinhala_1.5B_corpus_analysis.ipynb), then the same repairs
as preprocessing/clean_data_txt.py (ZWJ, legacy-font damage, punctuation, filters, dedup):

  1. Parse records by their `\\t<source>\\n` terminators. Never csv/pandas: some sinmin records are
     unquoted but contain newlines/tabs, which a CSV reader splits into millions of fake rows.
  2. Undo mojibake. Some Nsina docs are UTF-8 Sinhala decoded as ptcp154 (`а¶…а¶ңа¶ёа·җа¶ӯа·’` -> `අගමැති`);
     each garbled multi-byte sequence is reversed in place, and everything else is left untouched.
  3. Web/social debris: URLs, e-mails, @mentions, #hashtags, HTML tags/entities, emoji, other scripts.
  4. Latin text. data.txt contains no Latin, so lines with > --max-latin Latin letters (share of
     non-space chars) are dropped, and the Latin words of the remaining lines are removed together with
     their empty brackets, like the original HelaBERT cleaning did.
  5. Split documents into lines. Long lines (> --max-words) are cut at sentence boundaries into chunks
     of at most --max-words words, matching data.txt's granularity.
  6. clean_data_txt.py repairs (lexicon = this corpus + the UltraChat ZWJ-verified lexicon), filters,
     and exact + normalised dedup across all sources (first copy kept, file order).
  Optional: --exclude FILE drops lines already present in FILE (normalised), e.g. data/data_clean.txt,
  so the output contains only text that is new to HelaBERT.

Usage:
  python preprocessing/clean_1.5B_corpus.py --input data/sinhala-1.5B-corpus.tsv \\
      --output data/sinhala-1.5B_clean.txt [--exclude data/data_clean.txt] [--with-source]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clean_data_txt as C  # noqa: E402  (shared repairs, lexicon globals, hashing)

SOURCES = ["hplt_2", "CulturaX", "Nsina", "FacebookDecadeCorpora", "sinmin", "semisold"]
TERM_RE = re.compile(rb"\t(" + b"|".join(re.escape(s.encode()) for s in SOURCES) + rb")\n")
TERM_MAX = max(map(len, SOURCES)) + 2

# ---- mojibake (UTF-8 seen through ptcp154) -------------------------------------------------------
REV = {}
for _b in range(256):
    try:
        REV[bytes([_b]).decode("ptcp154")] = _b
    except UnicodeDecodeError:
        pass
_cls = lambda lo, hi: "[" + "".join(re.escape(c) for c, b in REV.items() if lo <= b <= hi) + "]"
_CONT = _cls(0x80, 0xBF)
MOJI_RE = re.compile(f"{_cls(0xE0, 0xEF)}{_CONT}{{2}}|{_cls(0xC2, 0xDF)}{_CONT}")
MOJI_HINT = re.compile("а[¶·]")      # Sinhala lead sequence E0 B6 / E0 B7


def unmojibake(line: str) -> str:
    def rep(m):
        try:
            return bytes(REV[c] for c in m.group(0)).decode("utf-8")
        except (UnicodeDecodeError, KeyError):
            return m.group(0)
    return MOJI_RE.sub(rep, line.replace("‍", "")).replace(" ", " ")


# ---- web / Latin debris ----------------------------------------------------------------------------
URL_RE      = re.compile(r"(?:https?://|www\.)\S+|[\w.+-]+@[\w-]+\.[\w.]+|\b[\w-]+\.(?:com|lk|org|net|info|blogspot)\b\S*", re.I)
MENTION_RE  = re.compile(r"(?<!\w)[@#][\w඀-෿‍]+")
HTML_RE     = re.compile(r"<\s*/?\s*[a-zA-Z][^>]{0,200}>|&(?:nbsp|amp|quot|lt|gt|#\d+);")
EMOJI_RE    = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️​]")
LATIN_RE    = re.compile(r"[A-Za-z]")
LATIN_WORD  = re.compile(r"[A-Za-z][A-Za-z0-9'’&.\-]*")
# same allow-list as old/preprocessing_utils/remove_non_sinhala_characters.py (+ ZWJ handled by C)
DISALLOWED  = re.compile(r"[^඀-෿‌‍0-9෦-෯.,?!:;\"'‘’“”()\[\]{}\-…\s]")
EMPTY_PAREN = re.compile(r"\(\s*[-–,.:;/&]*\s*\)|\[\s*\]")
SENT_SPLIT  = re.compile(r"(?<=[.?!])\s+(?=\S)")


def latin_share(s):
    ns = len(s) - s.count(" ")
    return len(LATIN_RE.findall(s)) / max(ns, 1)


def strip_web(line, st):
    s = line
    for name, rx in (("URL / e-mail removed", URL_RE), ("@mention / #hashtag removed", MENTION_RE),
                     ("HTML tag / entity removed", HTML_RE), ("emoji removed", EMOJI_RE)):
        s2 = rx.sub(" ", s)
        if s2 != s:
            st[name] += 1
        s = s2
    return s


def split_long(line, max_words):
    words = line.split()
    if len(words) <= max_words:
        return [line]
    out, cur, n = [], [], 0
    for sent in SENT_SPLIT.split(line):
        k = len(sent.split())
        if cur and n + k > max_words:
            out.append(" ".join(cur)); cur, n = [], 0
        if k > max_words:                     # a single over-long "sentence": hard wrap on words
            ws = sent.split()
            for i in range(0, len(ws), max_words):
                out.append(" ".join(ws[i:i + max_words]))
            continue
        cur.append(sent); n += k
    if cur:
        out.append(" ".join(cur))
    return out


# ---- record iteration ----------------------------------------------------------------------------
# ---- B-specific post-cleaning (after the shared clean_data_txt repairs) -----------------------------
# one-syllable token: consonant/independent vowel [+ ZWJ conjunct] + up to two signs
SYL_RE   = re.compile(r"^[\u0d85-\u0dc6](?:\u0dca\u200d[\u0d9a-\u0dc6])?[\u0dca\u0dcf-\u0ddf\u0df2\u0df3\u0d82\u0d83]{0,2}$")
SIN_TOK  = re.compile("[\u0d80-\u0dff\u200d]+")
ELL      = r"(?:\.{2,}|…+)"
ELL_END  = re.compile(rf"(?<=[\u0d80-\u0dff\u200d0-9])\s*{ELL}(?=[\"'”’)]*\s*$)")
ELL_MID  = re.compile(rf"(?<=[\u0d80-\u0dff\u200d0-9])\s*{ELL}\s*(?=[\u0d80-\u0dff0-9\"'“‘(])")
ELL_PUNC = re.compile(rf"\s*{ELL}\s*(?=[?!,:;])")
ELL_ANY  = re.compile(rf"\s*{ELL}\s*")
TERMINAL = (".", "?", "!", '"', "”", "'", "’", ")")
# a stray syllable is only *deleted* (when it cannot be merged) if it can never be a word on its own:
# bare consonant (ග, ස), consonant + virama (ස්, ම්), or an invalid sign sequence (මෙි). Others (තෝ, ලු) are kept.
NEVER_WORD = re.compile(r"^[\u0d9a-\u0dc6](?:\u0dca)?$|[\u0dcf-\u0ddf\u0df2\u0df3]{2}")
STRAY: set = set()
SP = None


def fix_ellipsis(s):
    s2 = ELL_PUNC.sub("", s)                    # ellipsis glued to other punctuation (..? ..!) -> just that punctuation
    s2 = ELL_END.sub(".", s2)                   # trailing ellipsis after a word -> full stop
    s2 = ELL_MID.sub(". ", s2)                  # ellipsis between words -> sentence break
    s2 = ELL_ANY.sub(" ", s2)                   # anything left (after ?/!, at line start) -> removed
    s2 = re.sub(r"([?!])\s*\.", r"\1", s2)
    return C.WS.sub(" ", s2).strip()


def fix_stray(toks, st):
    """Merge a stray syllable into its neighbours when the joined word is attested, else drop it."""
    out, i = [], 0
    while i < len(toks):
        if toks[i] not in STRAY:
            out.append(toks[i]); i += 1; continue
        best = None
        for a in range(max(0, i - 3), i + 1):
            if i - a > len(out):
                continue
            left = out[len(out) - (i - a):] if a < i else []
            for b in range(i + 1, min(len(toks), i + 4) + 1):
                parts = left + toks[i:b]
                if len(parts) < 2 or not all(SIN_TOK.fullmatch(p) for p in parts):
                    continue
                m = "".join(parts); fm = C.W.get(m, 0)
                if fm < 50:
                    continue
                solid = [C.W.get(p, 0) for p in parts if p not in STRAY]
                if solid and fm < 0.05 * max(solid):       # never swallow a far more common word (මේ ස -> මේස)
                    continue
                if best is None or fm * len(parts) > best[0]:
                    best = (fm * len(parts), a, b, m)
        if best:
            _, a, b, m = best
            if a < i:
                del out[len(out) - (i - a):]
            out.append(m); i = b; st["stray syllable merged"] += 1
        elif NEVER_WORD.search(toks[i]):
            i += 1; st["stray syllable removed"] += 1     # drop the fragment
        else:
            out.append(toks[i]); i += 1; st["stray syllable kept (possible word)"] += 1
    return out


def post_b(c, st, ex, rng):
    c0 = c
    c = fix_ellipsis(c)
    if c != c0:
        st["ellipsis normalised"] += 1
        if rng.random() * 4000 < 1 and len(ex.setdefault("ellipsis normalised", [])) < 12:
            ex["ellipsis normalised"].append((c0, c))
    toks = c.split(" ")
    n_stray = sum(t in STRAY and bool(NEVER_WORD.search(t)) for t in toks)
    if n_stray >= 3:
        return None, "broken spacing (>= 3 stray syllables)"
    if any(t in STRAY for t in toks):
        c1 = " ".join(fix_stray(toks, st))
        if rng.random() * 1000 < 1 and len(ex.setdefault("stray syllable merged/removed", [])) < 12:
            ex["stray syllable merged/removed"].append((c, c1))
        c = c1
    words = c.split()
    if len(words) < C.MIN_WORDS:
        return None, f"too short after cleaning (< {C.MIN_WORDS} words)"
    if len(words) < ARGS.headline_max_words and not c.endswith(TERMINAL):
        return None, f"headline / caption (< {ARGS.headline_max_words} words, no final punctuation)"
    if SP is not None and len(SP.encode(c)) < ARGS.min_tokens:
        return None, f"too few tokens (< {ARGS.min_tokens})"
    return c, None


def syl_count_chunk(task):
    path, s, e = task
    c, n = Counter(), 0
    for l in C.read_chunk(path, s, e):
        n += 1
        c.update(t for t in l.split() if SYL_RE.match(t))
    return c, n


PATH = None
ARGS = None
EXCLUDE: set = set()


def find_boundary(f, pos, size, header_len):
    if pos <= header_len:
        return header_len
    if pos >= size:
        return size
    w = pos - TERM_MAX
    while True:
        f.seek(w); b = f.read(1 << 20)
        for m in TERM_RE.finditer(b):
            if w + m.end() >= pos:
                return w + m.end()
        if len(b) < (1 << 20):
            return size
        w += len(b) - TERM_MAX


def iter_docs(start, end):
    size = os.path.getsize(PATH)
    with open(PATH, "rb") as f:
        header_len = len(f.readline())
        s, e = find_boundary(f, start, size, header_len), find_boundary(f, end, size, header_len)
        f.seek(s); buf = f.read(max(0, e - s))
    pos = 0
    for m in TERM_RE.finditer(buf):
        rec, src = buf[pos:m.start()], m.group(1).decode()
        pos = m.end()
        if len(rec) >= 2 and rec[:1] == b'"' and rec[-1:] == b'"':
            rec = rec[1:-1].replace(b'""', b'"')
        yield src, rec.decode("utf-8", errors="replace")


def doc_lines(src, text, st):
    """Corpus-specific pre-cleaning: document -> candidate lines (before the shared repairs)."""
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if MOJI_HINT.search(line):
            line = unmojibake(line); st["mojibake decoded (ptcp154)"] += 1
        line = strip_web(line, st)
        if latin_share(line) > ARGS.max_latin:
            st["_drop: mostly Latin / English"] += 1
            continue
        if LATIN_RE.search(line):
            line = LATIN_WORD.sub(" ", line); st["Latin words removed"] += 1
        line2 = DISALLOWED.sub(" ", line)
        if line2 != line:
            st["non-allowed chars removed (allow-list)"] += 1
        line = C.EMPTY_BRACKETS.sub(" ", EMPTY_PAREN.sub(" ", line2))
        line = C.WS.sub(" ", line).strip()
        if line:
            yield from split_long(line, ARGS.max_words)


def pass1(task):
    """Word counts per source; conjunct-site words are kept separate so ZWJ-stripped sources can be excluded."""
    i, s, e = task
    plain, site, syl, n = Counter(), defaultdict(Counter), Counter(), 0
    for src, text in iter_docs(s, e):
        for line in doc_lines(src, text, Counter()):
            line = C.normalize_chars(line); n += 1
            syl.update(t for t in line.split() if SYL_RE.match(t))
            for w in C.WORD_RE.findall(line):
                if C.SITE_RE.search(w):
                    site[src][w] += 1
                else:
                    plain[w] += 1
    return plain, dict(site), syl, n


def pass2(task):
    i, s, e = task
    rng = random.Random(i)
    st, ex, drops = Counter(), {}, Counter()
    by_src = defaultdict(Counter)
    out, keys, srcs = [], [], []
    drop_ex = defaultdict(list)
    for src, text in iter_docs(s, e):
        by_src[src]["docs"] += 1
        pre = Counter()
        cand = list(doc_lines(src, text, pre))
        for k, v in pre.items():
            if k.startswith("_drop: "):
                drops[k[7:]] += v; by_src[src]["dropped"] += v
            else:
                st[k] += v
        for line in cand:
            c, why = C.clean_line(line, st, ex, rng)
            if c is None:
                drops[why] += 1; by_src[src]["dropped"] += 1
                if len(drop_ex[why]) < 6 and rng.random() < 0.002:
                    drop_ex[why].append(f"[{src}] {line}")
                continue
            c, why = post_b(c, st, ex, rng)
            if c is None:
                drops[why] += 1; by_src[src]["dropped"] += 1
                if len(drop_ex[why]) < 6 and rng.random() < 0.01:
                    drop_ex[why].append(f"[{src}] {line}")
                continue
            out.append(c); keys.append(C.norm_key(c)); srcs.append(src)
    return i, out, keys, srcs, st, ex, drops, dict(drop_ex), {k: dict(v) for k, v in by_src.items()}


def hash_file_keys(task):
    path, s, e = task
    return [C.norm_key(l) for l in C.read_chunk(path, s, e) if l.strip()]


def main():
    global PATH, ARGS, EXCLUDE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/sinhala-1.5B-corpus.tsv")
    ap.add_argument("--output", default="data/sinhala-1.5B_clean.txt")
    ap.add_argument("--exclude", default=None, help="drop lines whose normalised key appears in this one-line-per-sample file")
    ap.add_argument("--with-source", action="store_true", help="write 'source<TAB>text' instead of plain text")
    ap.add_argument("--max-latin", type=float, default=0.3, help="drop lines whose Latin-letter share of non-space chars exceeds this")
    ap.add_argument("--max-words", type=int, default=150, help="split longer lines at sentence boundaries")
    ap.add_argument("--min-zwj-rate", type=float, default=0.2,
                    help="a source votes on ZWJ spellings only if >= this share of its conjunct words carry a ZWJ")
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--min-tokens", type=int, default=5, help="minimum HelaBERT SentencePiece tokens per line")
    ap.add_argument("--headline-max-words", type=int, default=8,
                    help="lines shorter than this without sentence-final punctuation are dropped (headlines, captions, menus)")
    ap.add_argument("--stray-reference", default="data/data_clean.txt",
                    help="corpus defining the normal rate of standalone one-syllable tokens (read only)")
    ap.add_argument("--stray-ratio", type=float, default=3.0, help="syllable is stray if its standalone rate is >= this x the reference rate")
    ap.add_argument("--stray-min-count", type=int, default=200)
    ap.add_argument("--tokenizer", default="tokenizer/unigram_32000_0.9995.model")
    ap.add_argument("--extra-lexicon", default="/ml/Datasets/UltraChat/data/sinhala_lexicon.pkl")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--chunk-mb", type=int, default=64)
    ap.add_argument("--examples", default="problems/cleaning_examples_1.5B.md")
    ARGS = ap.parse_args()
    PATH = ARGS.input
    assert os.path.abspath(ARGS.input) != os.path.abspath(ARGS.output)
    size = os.path.getsize(PATH)
    b = list(range(0, size, ARGS.chunk_mb << 20)) + [size]
    tasks = [(i, s, e) for i, (s, e) in enumerate(zip(b[:-1], b[1:]))]
    ctx = mp.get_context("fork")
    T0 = time.time()

    # pass 1: lexicon from this corpus (after corpus-specific pre-cleaning)
    words, site, syl_b, n_b = Counter(), defaultdict(Counter), Counter(), 0
    with ctx.Pool(ARGS.workers) as pool:
        for k, (wc, sc, sy, n) in enumerate(pool.imap_unordered(pass1, tasks), 1):
            words.update(wc); syl_b.update(sy); n_b += n
            for src, c in sc.items():
                site[src].update(c)
            print(f"\rpass 1: {k}/{len(tasks)}", end="", file=sys.stderr)
    # A source may vote on ZWJ spellings only if it actually preserves ZWJ (hplt_2 has them stripped:
    # letting it vote would make the broken ප්රකාශ the "dominant" spelling).
    zwj_rate, voters = {}, []
    for src, c in site.items():
        tot = sum(c.values())
        zwj_rate[src] = sum(n for w, n in c.items() if C.ZWJ in w) / max(tot, 1)
        if zwj_rate[src] >= ARGS.min_zwj_rate:
            voters.append(src); words.update(c)
    print(f"\npass 1: {time.time() - T0:.0f}s, {len(words):,} word types; ZWJ rate among conjunct words: "
          + ", ".join(f"{s}={r:.1%}" for s, r in sorted(zwj_rate.items(), key=lambda kv: -kv[1]))
          + f" -> ZWJ voters: {voters}", file=sys.stderr)
    del site
    if ARGS.extra_lexicon and os.path.exists(ARGS.extra_lexicon):
        with open(ARGS.extra_lexicon, "rb") as f:
            for w, n in pickle.load(f).items():
                words[C.normalize_chars(w)] += n
    C.W = dict(words); del words
    C.ZWJ_CLUSTERS = C.build_clusters(C.W)
    C.BOILER = set()                      # within-corpus repeats are handled by dedup
    C.MIN_WORDS = ARGS.min_words

    global STRAY, SP
    if ARGS.stray_reference and os.path.exists(ARGS.stray_reference):
        rs = os.path.getsize(ARGS.stray_reference); rb = list(range(0, rs, 64 << 20)) + [rs]
        syl_a, n_a = Counter(), 0
        with ctx.Pool(ARGS.workers) as pool:
            for c, n in pool.imap_unordered(syl_count_chunk, [(ARGS.stray_reference, x, y) for x, y in zip(rb[:-1], rb[1:])]):
                syl_a.update(c); n_a += n
        STRAY = {t for t, n in syl_b.items()
                 if n >= ARGS.stray_min_count and n / n_b >= ARGS.stray_ratio * (syl_a.get(t, 0) + 1) / n_a}
        print(f"stray syllables ({len(STRAY)}, >= {ARGS.stray_ratio}x the rate in {ARGS.stray_reference}): "
              + " ".join(sorted(STRAY, key=lambda t: -syl_b[t])[:40]), file=sys.stderr)
    if ARGS.tokenizer and os.path.exists(ARGS.tokenizer):
        import sentencepiece as spm
        SP = spm.SentencePieceProcessor(model_file=ARGS.tokenizer)

    seen, excl = set(), set()
    if ARGS.exclude:
        es = os.path.getsize(ARGS.exclude); eb = list(range(0, es, 64 << 20)) + [es]
        with ctx.Pool(ARGS.workers) as pool:
            for ks in pool.imap_unordered(hash_file_keys, [(ARGS.exclude, s, e) for s, e in zip(eb[:-1], eb[1:])]):
                excl.update(ks)
        print(f"exclude: {len(excl):,} keys from {ARGS.exclude}", file=sys.stderr)

    # pass 2
    T1 = time.time()
    st, drops, ex, drop_ex = Counter(), Counter(), {}, defaultdict(list)
    by_src = defaultdict(Counter)
    n_out = n_dup = n_excluded = 0
    kept_src = Counter()
    tmp = ARGS.output + ".tmp"
    with ctx.Pool(ARGS.workers) as pool, open(tmp, "w", encoding="utf-8") as fo:
        for k, (i, out, keys, srcs, s, e, d, dex, bs) in enumerate(pool.imap(pass2, tasks, chunksize=1), 1):
            st.update(s); drops.update(d)
            for src, c in bs.items():
                by_src[src].update(c)
            for name, pairs in e.items():
                ex.setdefault(name, []).extend(pairs)
            for name, ls in dex.items():
                drop_ex[name].extend(ls)
            buf = []
            for line, key, src in zip(out, keys, srcs):
                if key in excl:
                    n_excluded += 1; by_src[src]["already in --exclude"] += 1
                    continue
                if key in seen:
                    n_dup += 1; by_src[src]["duplicate"] += 1
                    continue
                seen.add(key); kept_src[src] += 1
                buf.append(f"{src}\t{line}" if ARGS.with_source else line)
            n_out += len(buf)
            fo.write("\n".join(buf) + ("\n" if buf else ""))
            print(f"\rpass 2: {k}/{len(tasks)} chunks, kept {n_out:,}", end="", file=sys.stderr)
    os.replace(tmp, ARGS.output)
    drops["duplicate (exact or normalised, within corpus)"] = n_dup
    if ARGS.exclude:
        drops[f"already in {ARGS.exclude}"] = n_excluded
    print(f"\npass 2: {time.time() - T1:.0f}s", file=sys.stderr)

    for src in SOURCES:
        by_src[src]["kept lines"] = kept_src[src]
    stats = {"input": ARGS.input, "output": ARGS.output, "exclude": ARGS.exclude, "lines_out": n_out,
             "per_source": {s: dict(by_src[s]) for s in SOURCES}, "dropped": dict(drops.most_common()),
             "line_fixes": dict(st.most_common()), "seconds": round(time.time() - T0),
             "params": {"max_latin": ARGS.max_latin, "max_words": ARGS.max_words, "min_zwj_rate": ARGS.min_zwj_rate},
             "zwj_rate_by_source": zwj_rate, "zwj_voters": voters,
             "stray_syllables": sorted(STRAY, key=lambda t: -syl_b[t])}
    with open(ARGS.output + ".stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    rnd = random.Random(0)
    cut = lambda x: (x[:220] + "…" if len(x) > 220 else x).replace("|", "\\|")
    with open(ARGS.examples, "w", encoding="utf-8") as f:
        f.write(f"# Cleaning examples — `{ARGS.input}` → `{ARGS.output}`\n\n"
                "Random before/after pairs for the shared repairs (the *before* is after corpus-specific pre-cleaning), "
                "and examples of dropped lines. ZWJ is invisible.\n\n## Fixes\n\n")
        for name, pairs in sorted(ex.items(), key=lambda kv: -st[kv[0]]):
            f.write(f"### {name} — {st[name]:,} lines\n\n| before | after |\n|---|---|\n")
            for a_, b_ in rnd.sample(pairs, min(5, len(pairs))):
                f.write(f"| {cut(a_)} | {cut(b_)} |\n")
            f.write("\n")
        f.write("## Dropped lines\n\n")
        for name, n in drops.most_common():
            f.write(f"### {name} — {n:,} lines\n\n")
            for l in rnd.sample(drop_ex.get(name, []), min(5, len(drop_ex.get(name, [])))):
                f.write(f"- {cut(l)}\n")
            f.write("\n")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
