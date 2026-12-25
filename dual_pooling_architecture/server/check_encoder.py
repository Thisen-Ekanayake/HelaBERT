#!/usr/bin/env python3
"""Is a downloaded encoder really trained, and does its tokenizer suit the benchmark? Training rows only, CPU or GPU, about a minute per encoder.

    python check_encoder.py MODEL_FOLDER [N]        (N texts for the masked words, 200)

(1) The tokenizer on the training texts of the four tasks: pieces per word, share of unknown pieces, texts with more than 512 pieces, share of the Sinhala vowel signs it keeps.
(2) Masked words: 15% of the pieces of N training texts (up to 128 pieces) are replaced by the mask; how often is the right piece the first guess, how often among the first five,
    and the loss, next to always guessing by frequency. A model that was never trained is at the level of the frequencies or below.
    ELECTRA is not trained to fill in masks: there 15% of the pieces are replaced by others (drawn by frequency), and the question is how well its output tells them from the
    original ones (AUC: 50% without training).
    Some files come without the head that names the masked word (info-XLM). Then a linear map from the state at the masked place to the word embeddings is fitted on 80% of the
    masked words and read on the others; the same encoder with random weights is the control.
(3) Token types: length of the two segment embeddings (0.55 is what an untouched random start of width 768 has)."""
import os
import sys
import time
import unicodedata

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForMaskedLM, AutoModelForPreTraining, AutoTokenizer, logging

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../../eval")]
import run_sinhala_glue as G  # noqa: E402

logging.set_verbosity_error()
path, n, t0 = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200, time.time()
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
texts, firsts = {}, {}
for task, load in (("sa", G.data_sa), ("old", G.data_old), ("nhp", G.data_nhp), ("sts", G.data_sts)):
    train = load()[0]
    texts[task] = [f"{a} {b}" for a, b in zip(train["text_a"], train["text_b"])] if "text_a" in train else train["text"].astype(str).tolist()
    firsts[task] = train["text_a" if "text_a" in train else "text"].astype(str).tolist()
    ids = tok(texts[task], add_special_tokens=False)["input_ids"]
    words, pieces = sum(len(t.split()) for t in texts[task]), sum(map(len, ids))
    print(f"{task}: {pieces / words:.2f} pieces per word, unknown {100 * sum(i == tok.unk_token_id for x in ids for i in x) / pieces:.2f}%, longer than 512: "
          f"{100 * np.mean([len(x) > 510 for x in ids]):.1f}%, median length {np.median([len(x) for x in ids]):.0f}")
marks = lambda s: sum("\u0d80" <= c <= "\u0dff" and unicodedata.category(c) == "Mn" for c in s)                                              # noqa: E731
sample = texts["old"][:500]
kept = sum(marks("".join(tok.convert_ids_to_tokens(x))) for x in tok(sample, add_special_tokens=False)["input_ids"]) if "bpe" not in str(getattr(tok, "backend_tokenizer", None) and tok.backend_tokenizer.model).lower() else -1
print(f"vowel signs (Unicode class Mn) of 500 texts that are left in the pieces: {f'{kept} of {sum(map(marks, sample))}' if kept >= 0 else 'not visible (byte pieces)'}")
probe = "මම පාසල් යනවා. ඔහු ගෙදර සිටී."
print("example:", tok.convert_ids_to_tokens(tok(probe)["input_ids"])[:24])

config = AutoConfig.from_pretrained(path, trust_remote_code=True)
electra = config.model_type == "electra"
model, info = (AutoModelForPreTraining if electra else AutoModelForMaskedLM).from_pretrained(path, trust_remote_code=True, output_loading_info=True)
print("detector of replaced words: missing" if electra else "masked-word model: missing", info["missing_keys"], "unexpected", len(info["unexpected_keys"]))
dev = "cuda" if torch.cuda.is_available() and "--cpu" not in sys.argv else "cpu"
model = model.to(dev).eval()
rng = np.random.RandomState(0)
pool = [t for k in ("sa", "nhp", "old") for t in texts[k]]
chosen = [pool[i] for i in rng.permutation(len(pool))[:n]]
freq = np.bincount(np.concatenate([np.array(x) for x in tok(pool[::3], add_special_tokens=False)["input_ids"]]), minlength=config.vocab_size) + 0.1
logp = np.log(freq / freq.sum())


def replaced():
    """ELECTRA: area under the curve for telling replaced pieces from original ones."""
    from sklearn.metrics import roc_auc_score
    rng, out, truth = np.random.RandomState(1), [], []
    for i in range(0, n, 16):
        enc = tok(chosen[i:i + 16], truncation=True, max_length=128, padding=True, return_tensors="np")
        x, mask = enc["input_ids"], enc["attention_mask"]
        free = (mask == 1) & ~np.isin(x, tok.all_special_ids)
        other = rng.choice(len(freq), size=x.shape, p=freq / freq.sum())
        new = np.where((rng.rand(*x.shape) < 0.15) & free, other, x)
        with torch.no_grad():
            z = model(input_ids=torch.tensor(new, device=dev), attention_mask=torch.tensor(mask, device=dev)).logits.float().cpu().numpy()
        out.append(z[free])
        truth.append((new != x)[free])
    out, truth = np.concatenate(out), np.concatenate(truth)
    print(f"replaced words: AUC {100 * roc_auc_score(truth, out):.1f}% (50%: not trained); {truth.sum()} of {len(truth)} pieces replaced")


def nearest_word(net, title, share=0.8, rows=900):
    """No head in the file: which word embedding is nearest to the state at the masked place, after a ridge map fitted on other masked words?"""
    rng, H, Y = np.random.RandomState(0), [], []
    E, texts = net.get_input_embeddings().weight.detach().float().cpu(), texts_of_one()
    chosen = [texts[i] for i in rng.permutation(len(texts))[:rows]]
    for i in range(0, rows, 16):
        enc = tok(chosen[i:i + 16], truncation=True, max_length=96, padding=True, return_tensors="pt")
        x, mask = enc["input_ids"], enc["attention_mask"]
        pick = torch.tensor(rng.rand(*x.shape) < 0.15) & (mask == 1) & ~torch.isin(x, torch.tensor(tok.all_special_ids))
        with torch.no_grad():
            H.append(net(input_ids=x.masked_fill(pick, tok.mask_token_id).to(dev), attention_mask=mask.to(dev)).last_hidden_state.float().cpu()[pick])
        Y.append(x[pick])
    H, Y, k = torch.cat(H), torch.cat(Y), torch.nonzero(torch.tensor(freq) > 1).squeeze(1)                                            # k: words that occur
    m = int(share * len(Y))
    X, mid = torch.cat([H - H[:m].mean(0), torch.ones(len(H), 1)], 1), E[k].mean(0)
    A = X[:m].T @ X[:m]
    W = torch.linalg.solve(A + 0.1 * A.diagonal().mean() * torch.eye(len(A)), X[:m].T @ (E[Y[:m]] - mid))
    sim = torch.nn.functional.normalize(X[m:] @ W, dim=1) @ torch.nn.functional.normalize(E[k] - mid, dim=1).T
    guess, often = k[sim.topk(5).indices], torch.tensor(np.argsort(-freq)[:5].copy())
    print(f"masked words, nearest embedding, {title}: first guess right {100 * (guess[:, 0] == Y[m:]).float().mean():.1f}% (frequency: {100 * (Y[m:] == often[0]).float().mean():.1f}%), "
          f"among five {100 * (guess == Y[m:, None]).any(1).float().mean():.1f}% ({100 * torch.isin(Y[m:], often).float().mean():.1f}%); {len(Y) - m} words, map fitted on {m}")


def texts_of_one():
    return texts["old"] + [t for k in ("sts", "nhp") for t in firsts[k]]


headless = not electra and any(k.startswith(("lm_head.dense", "cls.predictions.transform", "vocab_transform")) for k in info["missing_keys"])
if electra:
    replaced()
elif headless:
    print("the file has no head that names the masked word")
    body = model.base_model
    nearest_word(body, "this encoder")
    blank = type(body)(config).to(dev).eval()
    blank.get_input_embeddings().weight.data.copy_(body.get_input_embeddings().weight.data)
    nearest_word(blank, "control with random weights")
top5, hit1, hit5, loss, base1, base5, base_loss, total = np.argsort(-freq)[:5], 0, 0, 0.0, 0, 0, 0.0, 0
for special in () if electra or headless else (True, False):
    hit1 = hit5 = base1 = base5 = total = 0
    loss = base_loss = 0.0
    rng = np.random.RandomState(1)
    for i in range(0, n, 16):
        enc = [np.array(x) for x in tok(chosen[i:i + 16], truncation=True, max_length=128, add_special_tokens=special)["input_ids"]]
        L = max(map(len, enc))
        x, mask = np.full((len(enc), L), tok.pad_token_id), np.zeros((len(enc), L), int)
        for r, v in enumerate(enc):
            x[r, :len(v)], mask[r, :len(v)] = v, 1
        pick = (rng.rand(*x.shape) < 0.15) & (mask == 1) & ~np.isin(x, tok.all_special_ids)
        if not pick.any():
            continue
        y, x2 = x[pick], np.where(pick, tok.mask_token_id, x)
        with torch.no_grad():
            z = model(input_ids=torch.tensor(x2, device=dev), attention_mask=torch.tensor(mask, device=dev)).logits.float().cpu()[torch.tensor(pick)]
        guess = z.topk(5).indices.numpy()
        hit1, hit5, total = hit1 + (guess[:, 0] == y).sum(), hit5 + (guess == y[:, None]).any(1).sum(), total + len(y)
        loss += torch.nn.functional.cross_entropy(z, torch.tensor(y), reduction="sum").item()
        base1, base5, base_loss = base1 + (y == top5[0]).sum(), base5 + np.isin(y, top5).sum(), base_loss - logp[y].sum()
    print(f"masked words {'with' if special else 'without'} the special tokens at both ends: first guess right {100 * hit1 / total:.1f}% (frequency: {100 * base1 / total:.1f}%), "
          f"among five {100 * hit5 / total:.1f}% ({100 * base5 / total:.1f}%), loss {loss / total:.2f} ({base_loss / total:.2f}); {total} words")
types = [p for k, p in model.named_parameters() if "token_type_embeddings" in k]
if types:
    print("segment embeddings, length of each:", [round(float(r.norm()), 3) for r in types[0]])
print(f"{sum(p.numel() for p in model.parameters()):,} weights, {time.time() - t0:.0f} s on {dev}")
