#!/usr/bin/env python3
"""Package a HelaBERT checkpoint as a plain Hugging Face model folder, for Sinhala-GLUE fine-tuning.

Pretraining tokenized with the raw SentencePiece model (sp.encode, no BOS/EOS). The tokenizer here is
`BertGenerationTokenizer`, a thin transformers wrapper whose tokenize() is `sp.encode(text, out_type=str)` on the same
.model file, so it gives exactly the pretraining pieces. (A converted fast tokenizer.json does not: the HF port of the
SentencePiece charsmap normalizer misses some Sinhala vowel-sign compositions, e.g. ෙ + ් -> ේ, ~1% of texts.)
[CLS]/[SEP]/[MASK]/<pad>/<unk> map to the model's ids 4/5/6/0/1. The script checks tokenize() against SentencePiece on
every text and word of every Sinhala-GLUE task and fails on any difference.

BertGenerationTokenizer itself adds no special tokens, while pretraining windows are [CLS] + 510 pieces + [SEP]. The
folder therefore gets HelaBertTokenizer (eval/tokenization_helabert.py, copied in and registered with AutoTokenizer),
which frames inputs as [CLS] a [SEP] / [CLS] a [SEP] b [SEP]. Load it with
AutoTokenizer.from_pretrained(folder, trust_remote_code=True).

  eval/.venv/bin/python eval/make_hf_model.py \
      --checkpoint bert_checkpoints/helabert_base/final --out eval/models/helabert_base
"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys

import sentencepiece as spm
from transformers import AutoModelForMaskedLM, AutoTokenizer

from tokenization_helabert import HelaBertTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv.field_size_limit(sys.maxsize)


def build_tokenizer(sp_model, cls="[CLS]", sep="[SEP]", mask="[MASK]"):
    HelaBertTokenizer.register_for_auto_class("AutoTokenizer")  # save_pretrained copies the class file + auto_map
    return HelaBertTokenizer(
        vocab_file=sp_model, unk_token="<unk>", pad_token="<pad>", cls_token=cls, sep_token=sep,
        mask_token=mask, bos_token=cls, eos_token=sep, model_max_length=512)


def glue_texts():
    """Every text field the Sinhala-GLUE tasks feed to the tokenizer (whole texts and single words)."""
    d = os.path.join(ROOT, "data/sinhala-glue")
    texts, words = [], []
    for f in glob.glob(f"{d}/*/*.tsv"):
        with open(f, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                for k in ("comment_phrase", "body", "news_content", "headline", "sentence1", "sentence2", "text"):
                    if row.get(k):
                        texts.append(row[k])
                if "ner_tags" in row:  # NER: "[w1, w2, ...]"
                    words += row["tokens"][1:-1].split(", ")
                elif "rationales" in row:  # SOLD tokens column: space separated
                    words += row["tokens"].split(" ")
    return texts, words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "bert_checkpoints/helabert_base/final"))
    ap.add_argument("--sp-model", default=os.path.join(ROOT, "tokenizer/unigram_32000_1.0_bert.model"))
    ap.add_argument("--out", default=os.path.join(ROOT, "eval/models/helabert_base"))
    # older HelaBERT small/large tokenizer (unigram_32000_0.9995) has no [CLS]/[SEP]: use --cls "<s>" --sep "</s>"
    ap.add_argument("--cls", default="[CLS]")
    ap.add_argument("--sep", default="[SEP]")
    ap.add_argument("--mask", default="[MASK]")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    for f in ("config.json", "model.safetensors"):
        shutil.copy(os.path.join(a.checkpoint, f), a.out)
    build_tokenizer(a.sp_model, a.cls, a.sep, a.mask).save_pretrained(a.out)
    with open(os.path.join(a.out, "source.json"), "w") as f:
        json.dump({"checkpoint": os.path.abspath(a.checkpoint), "sp_model": os.path.abspath(a.sp_model)}, f, indent=1)

    # check what the GLUE code will actually load: AutoTokenizer on the saved folder
    sp = spm.SentencePieceProcessor(model_file=a.sp_model)
    tok = AutoTokenizer.from_pretrained(a.out, trust_remote_code=True)
    print("tokenizer class:", type(tok).__name__)
    assert type(tok).__name__ == "HelaBertTokenizer", type(tok)
    assert len(tok) == sp.get_piece_size(), (len(tok), sp.get_piece_size())
    for t in (a.cls, a.sep, a.mask, "<pad>"):  # each must be a real control piece, not mapped to <unk>
        i = sp.piece_to_id(t)
        assert sp.is_control(i) and tok.convert_tokens_to_ids(t) == i, t
        print(f"  {t} -> {i}")
    assert tok.convert_tokens_to_ids("<unk>") == sp.unk_id() == 1
    assert (tok.cls_token, tok.sep_token, tok.pad_token) == (a.cls, a.sep, "<pad>")
    # input framing, as in the pretraining windows
    x, y = sp.encode("අද"), sp.encode("හෙට")
    c, s = sp.piece_to_id(a.cls), sp.piece_to_id(a.sep)
    assert tok("අද")["input_ids"] == [c] + x + [s]
    assert tok("අද", "හෙට")["input_ids"] == [c] + x + [s] + y + [s]
    assert tok("අද", add_special_tokens=False)["input_ids"] == x
    print(f"  framing: {tok.convert_ids_to_tokens(tok('අද', 'හෙට')['input_ids'])}")

    texts, words = glue_texts()
    bad = 0
    for kind, items in (("texts", texts), ("words", words)):
        n_bad = 0
        for s in items:
            if tok.tokenize(s) != sp.encode(s, out_type=str):
                n_bad += 1
                if n_bad <= 3:
                    print(f"MISMATCH ({kind}): {s[:80]!r}\n  hf {tok.tokenize(s)[:12]}\n  sp {sp.encode(s, out_type=str)[:12]}")
        print(f"{kind}: {len(items):,} checked, {n_bad} differ from SentencePiece")
        bad += n_bad
    if bad:
        raise SystemExit("tokenizer does not match SentencePiece")

    AutoModelForMaskedLM.from_pretrained(a.out)
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()
