#!/usr/bin/env python3
"""Encoders of the types BERT, ELECTRA and RoBERTa from download to head, with tiny random models (CPU, about half a minute):
add_encoder.py makes a folder that loads with every weight; the token types computed from the ids are those of the tokenizer; the solved head sees the same states when it is
solved and when it is trained; a saved classifier gives the same outputs again; the lab trainer's encoder does the same. python check_encoders.py [KEEP_FOLDER]"""
import copy
import json
import os
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import save_file
from tokenizers import BertWordPieceTokenizer, ByteLevelBPETokenizer
from transformers import AutoTokenizer, BertConfig, BertForPreTraining, ElectraConfig, ElectraForPreTraining, RobertaConfig, RobertaForMaskedLM, logging

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from dual_pooling_em import EM_VARIANTS, EMDualPoolingClassifier  # noqa: E402
from dual_pooling_head import _load_encoder, marks_second_text, token_types, with_token_types  # noqa: E402

logging.set_verbosity_error()
torch.manual_seed(0)
words = "මම පාසල් යනවා ඔහු ගෙදර සිටී අද වැස්ස තද හෙට රට වෙළඳපොළ පුවත් කතාව හොඳ නරක ලොකු පොඩි ගම නගරය".split()
TEXTS = [" ".join(words[(i * k + 3 * k) % len(words)] for k in range(1, 4 + i % 9)) for i in range(120)]


def download(kind, d):
    """A folder as it comes from a model hub: config, tokenizer files of the old kind, weights as pytorch_model.bin or safetensors."""
    os.makedirs(d)
    size = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=514)
    if kind == "roberta":
        t = ByteLevelBPETokenizer()
        t.train_from_iterator(TEXTS, vocab_size=400, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
        t.save_model(d)
        net = RobertaForMaskedLM(RobertaConfig(vocab_size=t.get_vocab_size(), type_vocab_size=1, **size))
    else:
        t = BertWordPieceTokenizer(lowercase=False, strip_accents=False)
        t.train_from_iterator(TEXTS, vocab_size=300, min_frequency=1)
        t.save_model(d)                                                      # vocab.txt only
        with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
            json.dump({"do_lower_case": False}, f)
        config = dict(vocab_size=t.get_vocab_size(), type_vocab_size=2, **size)
        net = BertForPreTraining(BertConfig(**config)) if kind == "bert" else ElectraForPreTraining(ElectraConfig(embedding_size=16, **config))
        with torch.no_grad():                                                # make the mark of the second text large, so that forgetting it shows
            next(p for n, p in net.named_parameters() if "token_type_embeddings" in n)[1] += 1.0
    net.config.save_pretrained(d)
    weights = {k: v.contiguous().clone() for k, v in net.state_dict().items()}
    if kind == "electra":
        torch.save(weights, os.path.join(d, "pytorch_model.bin"))
    else:
        save_file({k: v for k, v in weights.items() if "decoder" not in k}, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})


def batch(tok, a, b=None, **kw):
    return tok(a, b, padding=True, return_tensors="pt", **kw) if b else tok(a, padding=True, return_tensors="pt", **kw)


def check(kind, root):
    src, dst = os.path.join(root, kind + "_hub"), os.path.join(root, kind)
    download(kind, src)
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "../server/add_encoder.py"), src, dst], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    tok, enc = AutoTokenizer.from_pretrained(dst), _load_encoder(dst).eval()
    marked = marks_second_text(enc, tok)
    assert marked == (kind != "roberta") and type(enc).__name__.lower() == kind + "model"
    one, two = TEXTS[:40], TEXTS[40:80]
    for x in (batch(tok, one), batch(tok, one, two), batch(tok, one, two, truncation=True, max_length=14)):
        mine = token_types(x["input_ids"], x["attention_mask"], tok.sep_token_id)
        if marked:
            assert torch.equal(mine, x["token_type_ids"])
        else:
            assert "token_type_ids" not in x
    x = batch(tok, one, two)
    with torch.no_grad():
        states = enc(**x).last_hidden_state                                  # with the tokenizer's own marks
        bare = enc(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
        real = x["attention_mask"].bool()
        assert torch.equal(states[real], bare[real]) != marked               # without them the states are others
        lab = copy.deepcopy(with_token_types(_load_encoder(dst).eval(), tok))        # as lab.py does it: a copy per run
        assert torch.equal(lab(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state[real], states[real])
    torch.manual_seed(1)
    model = EMDualPoolingClassifier.from_pretrained(dst, num_labels=2, pair=True, tokenizer=tok, dropout=0.0, **EM_VARIANTS["V3"])
    ids = tok(TEXTS[:60], TEXTS[60:120], truncation=True, max_length=40)["input_ids"]
    seen = []
    keep = model.encoder.register_forward_hook(lambda m, a, k, o: seen.append((k["input_ids"], o.last_hidden_state)), with_kwargs=True)
    model.fit_start(ids, [i % 2 for i in range(60)], tok.pad_token_id)       # solves the head on these states ...
    keep.remove()
    solved = {tuple(i[i != tok.pad_token_id].tolist()): h[i != tok.pad_token_id] for a, b in seen for i, h in zip(a, b)}
    model.eval()
    rows = tok.pad({"input_ids": ids}, return_tensors="pt")
    with torch.no_grad():
        given = {"token_type_ids": token_types(rows["input_ids"], rows["attention_mask"], tok.sep_token_id)} if marked else {}
        h = model.encoder(input_ids=rows["input_ids"], attention_mask=rows["attention_mask"], **given).last_hidden_state
        for r, i in enumerate(ids):                                          # ... which are the ones that it is given in training
            assert torch.allclose(h[r, :len(i)], solved[tuple(i)], atol=1e-5)
        out = model(rows["input_ids"], rows["attention_mask"]).logits
        assert torch.equal(out, model(rows["input_ids"], rows["attention_mask"], **given).logits)
        model.save_pretrained(os.path.join(root, kind + "_trained"))
        again = EMDualPoolingClassifier.from_pretrained(os.path.join(root, kind + "_trained")).eval()
        assert again.token_types == marked and torch.allclose(again(rows["input_ids"], rows["attention_mask"]).logits, out, atol=1e-5 * float(out.abs().max()))      # another attention kernel: rounding
    print(f"{kind}: folder made, every weight loaded, second text marked: {marked}; head solved and used on the same states; saved and loaded again")


with tempfile.TemporaryDirectory() as d:
    root = sys.argv[1] if len(sys.argv) > 1 else d
    for kind in ("bert", "electra", "roberta"):
        check(kind, root)
print("OK")
