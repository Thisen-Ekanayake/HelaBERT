#!/usr/bin/env python3
"""Per-source content of the combined corpus (lines, words, SentencePiece tokens).

A = data/data_clean.txt has no source labels. Each A line is matched to the raw corpora data.txt was
built from (MADLAD-400, CulturaX, the custom Sinhala corpus) by an attribution key: blake2b-64 of the
NFC text with only Sinhala letters (U+0D80-U+0DFF) kept, used when >= 10 letters remain. A line can
match several sources (they overlap), so every source combination is counted separately. Lines the
cleaner changed letter-by-letter (vowel/diacritic re-ordering, removed numbers) can stay unmatched.

B = the 1.5B corpus cleaner re-run with --with-source ('source<TAB>text', same lines as
data/sinhala-1.5B_clean.txt). The combine step is replayed exactly (C.norm_key, A first), so the new-B
rows are the lines that are in data/helabert_combined.txt.

Needs pyarrow (CulturaX parquet). All inputs are only read.

  python preprocessing/source_breakdown.py --b-tagged data/analysis_cache/b_tagged.txt \
      --out problems/source_breakdown.json
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clean_data_txt as C  # noqa: E402

NON_SIN = re.compile(r"[^඀-෿]+")
A_SOURCES = ["custom", "MADLAD-400", "CulturaX"]
SP = None


def akey(s):
    k = NON_SIN.sub("", unicodedata.normalize("NFC", s))
    return int.from_bytes(hashlib.blake2b(k.encode(), digest_size=8).digest(), "little") if len(k) >= 10 else 0


def keys_of(lines):
    a = np.fromiter((akey(l) for l in lines), dtype=np.uint64)
    return np.unique(a[a != 0])


def u64(b):
    return int.from_bytes(b, "little")


# --- raw source readers (each returns unique attribution keys of its lines) ---------------------
def raw_text_chunk(task):
    path, s, e = task
    return keys_of(C.read_chunk(path, s, e))


def raw_madlad_chunk(task):
    path, s, e = task
    out = []
    for l in C.read_chunk(path, s, e):
        try:
            t = json.loads(l)["text"]
        except Exception:
            continue
        out.extend(t.replace("\\n", "\n").split("\n"))
    return keys_of(out)


def raw_culturax_rg(task):
    import pyarrow.parquet as pq
    path, rg = task
    col = pq.ParquetFile(path).read_row_group(rg, columns=["text"]).column(0)
    out = []
    for t in col.to_pylist():
        out.extend((t or "").split("\n"))
    return keys_of(out)


def ranges(path, mb=64):
    size = os.path.getsize(path)
    b = list(range(0, size, mb << 20)) + [size]
    return [(path, s, e) for s, e in zip(b[:-1], b[1:])]


# --- corpus passes ------------------------------------------------------------------------------
def init_sp(model):
    global SP
    import sentencepiece as spm
    SP = spm.SentencePieceProcessor(model_file=model)


def a_chunk(task):
    lines = [l for l in C.read_chunk(*task) if l.strip()]
    toks = np.array([len(t) for t in SP.encode(lines)], dtype=np.int64)
    words = np.array([len(l.split()) for l in lines], dtype=np.int64)
    ak = np.fromiter((akey(l) for l in lines), dtype=np.uint64, count=len(lines))
    nk = np.fromiter((u64(C.norm_key(l)) for l in lines), dtype=np.uint64, count=len(lines))
    return ak, nk, toks, words


def b_chunk(task):
    srcs, lines = [], []
    for l in C.read_chunk(*task):
        if not l.strip():
            continue
        src, _, text = l.partition("\t")
        srcs.append(src); lines.append(text)
    toks = np.array([len(t) for t in SP.encode(lines)], dtype=np.int64)
    words = np.array([len(l.split()) for l in lines], dtype=np.int64)
    nk = np.fromiter((u64(C.norm_key(l)) for l in lines), dtype=np.uint64, count=len(lines))
    return srcs, nk, toks, words


def collect(pool, fn, tasks, label):
    parts = []
    for k, r in enumerate(pool.imap(fn, tasks), 1):
        parts.append(r)
        print(f"\r{label}: {k}/{len(tasks)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="data/data_clean.txt")
    ap.add_argument("--b-tagged", required=True)
    ap.add_argument("--combined-stats", default="data/helabert_combined.txt.stats.json")
    ap.add_argument("--madlad", default="data/MADLAD_400/si_clean_0000.jsonl")
    ap.add_argument("--culturax", nargs="+", default=["data/CulturaX/si_part_00000.parquet", "data/CulturaX/si_part_00001.parquet"])
    ap.add_argument("--custom", default="/ml/Sinhala Data Set/All-Text_8696658_147190824.txt")
    ap.add_argument("--tokenizer", default="tokenizer/unigram_32000_0.9995.model")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, initializer=init_sp, initargs=(a.tokenizer,)) as pool:
        raw = {}
        raw["custom"] = collect(pool, raw_text_chunk, ranges(a.custom), "custom")
        raw["MADLAD-400"] = collect(pool, raw_madlad_chunk, ranges(a.madlad), "MADLAD-400")
        cx = [(p, i) for p in a.culturax for i in range(pq.ParquetFile(p).metadata.num_row_groups)]
        raw["CulturaX"] = collect(pool, raw_culturax_rg, cx, "CulturaX")
        raw = {k: np.unique(np.concatenate(v)) for k, v in raw.items()}
        A = collect(pool, a_chunk, ranges(a.a), "A")
        B = collect(pool, b_chunk, ranges(a.b_tagged), "B")

    ak = np.concatenate([r[0] for r in A]); a_nk = np.concatenate([r[1] for r in A])
    a_tok = np.concatenate([r[2] for r in A]); a_w = np.concatenate([r[3] for r in A])
    mask = np.zeros(len(ak), dtype=np.int64)
    for bit, name in enumerate(A_SOURCES):
        mask |= np.isin(ak, raw[name]).astype(np.int64) << bit
    mask[ak == 0] = -1  # too few Sinhala letters to attribute
    a_rows = {}
    for m in np.unique(mask):
        sel = mask == m
        name = "too short to attribute" if m < 0 else (" + ".join(n for i, n in enumerate(A_SOURCES) if m >> i & 1) or "no raw match")
        a_rows[name] = {"lines": int(sel.sum()), "words": int(a_w[sel].sum()), "tokens": int(a_tok[sel].sum())}
    a_any = {n: {"lines": int(((mask >= 0) & (mask >> i & 1 == 1)).sum()),
                 "tokens": int(a_tok[(mask >= 0) & (mask >> i & 1 == 1)].sum())} for i, n in enumerate(A_SOURCES)}

    # replay combine_corpora.py: a B line is kept if its norm_key is new (A first, then B in order)
    seen = set(a_nk.tolist())
    b_rows = defaultdict(Counter)
    for srcs, nk, tok, w in B:
        for src, k, t, ww in zip(srcs, nk.tolist(), tok.tolist(), w.tolist()):
            r = b_rows[src]; r["lines_clean"] += 1; r["tokens_clean"] += t
            if k in seen:
                r["in_A"] += 1
                continue
            seen.add(k); r["lines"] += 1; r["words"] += ww; r["tokens"] += t
    b_kept = sum(r["lines"] for r in b_rows.values())
    expect = json.load(open(a.combined_stats, encoding="utf-8"))["inputs"]
    exp_b = [v["kept"] for k, v in expect.items() if os.path.abspath(k) != os.path.abspath(a.a)][0]
    out = {"A": {"path": a.a, "lines": int(len(ak)), "words": int(a_w.sum()), "tokens": int(a_tok.sum()),
                 "by_source_combination": dict(sorted(a_rows.items(), key=lambda x: -x[1]["lines"])),
                 "any_match": a_any, "raw_unique_keys": {k: int(len(v)) for k, v in raw.items()}},
           "B_new": {"path": a.b_tagged, "lines": b_kept, "expected_from_combine": exp_b, "match": b_kept == exp_b,
                     "by_source": {k: dict(v) for k, v in sorted(b_rows.items(), key=lambda x: -x[1]["lines"])}},
           "seconds": round(time.time() - t0)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
