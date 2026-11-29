"""Data loading and MLM masking for HelaBERT pretraining.

Reads the packed windows written by preprocessing/tokenize_corpus.py: raw uint16 files of shape (N, seq_len),
each row = [CLS] + tokens + [SEP], no padding. Masking follows BERT (Devlin et al. 2019, Sec. 3.1): 15% of
positions are chosen, of those 80% -> [MASK], 10% -> random token, 10% -> unchanged.

- Train: masks are drawn fresh for every batch (dynamic masking, RoBERTa), in the collator.
- Val/test: masks are fixed per window (seeded by index), so eval loss is comparable across evaluations.
- Optional whole-word masking: a word is a piece starting with "▁" plus the pieces after it.
"""
import json
import os

import numpy as np
import sentencepiece as spm
import torch
from torch.utils.data import Dataset


class TokenInfo:
    """Special ids and per-piece tables from the SentencePiece model."""

    def __init__(self, model_path):
        sp = spm.SentencePieceProcessor(model_file=model_path)
        self.vocab_size = sp.get_piece_size()
        self.pad_id, self.unk_id = sp.pad_id(), sp.unk_id()
        self.cls_id, self.sep_id, self.mask_id = (sp.piece_to_id(t) for t in ("[CLS]", "[SEP]", "[MASK]"))
        special = [sp.is_control(i) or sp.is_unknown(i) for i in range(self.vocab_size)]
        # random replacements are drawn from normal pieces only
        self.normal_ids = torch.tensor([i for i, s in enumerate(special) if not s], dtype=torch.long)
        self.is_special = torch.tensor(special, dtype=torch.bool)
        self.is_word_start = torch.tensor([sp.id_to_piece(i).startswith("▁") for i in range(self.vocab_size)])


def mask_tokens(input_ids, info, mlm_prob=0.15, whole_word=False, generator=None):
    """BERT 80/10/10 masking. input_ids: (B, L) long. Returns (masked_ids, labels) with labels -100 if unmasked."""
    ids = input_ids.clone()
    labels = input_ids.clone()
    special = info.is_special[ids]  # [CLS], [SEP], pad, unk are never masked
    r = torch.rand(ids.shape, generator=generator)
    if whole_word:
        # every token takes the random number of the first token of its word
        start = info.is_word_start[ids] | special
        start[:, 0] = True
        pos = torch.arange(ids.shape[1]).expand_as(ids)
        start_pos = torch.where(start, pos, torch.zeros_like(pos)).cummax(dim=1).values
        r = r.gather(1, start_pos)
    chosen = (r < mlm_prob) & ~special
    labels[~chosen] = -100

    action = torch.rand(ids.shape, generator=generator)
    to_mask = chosen & (action < 0.8)
    to_random = chosen & (action >= 0.8) & (action < 0.9)
    ids[to_mask] = info.mask_id
    rand_idx = torch.randint(len(info.normal_ids), ids.shape, generator=generator)
    ids[to_random] = info.normal_ids[rand_idx][to_random]
    return ids, labels


class PackedWindows(Dataset):
    """Windows from a {split}.bin file. With `fixed_masks`, items come pre-masked (deterministic per index)."""

    def __init__(self, path, seq_len, info=None, fixed_masks=False, mlm_prob=0.15, whole_word=False, seed=1234,
                 limit=None):
        self.path, self.seq_len = path, seq_len
        n = os.path.getsize(path) // (2 * seq_len)
        assert n * 2 * seq_len == os.path.getsize(path), f"{path} size is not a multiple of {seq_len} uint16"
        self.n = min(n, limit) if limit else n
        self.info, self.fixed_masks = info, fixed_masks
        self.mlm_prob, self.whole_word, self.seed = mlm_prob, whole_word, seed
        self._arr = None  # opened lazily, so each dataloader worker maps the file itself

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self._arr is None:
            self._arr = np.memmap(self.path, dtype=np.uint16, mode="r").reshape(-1, self.seq_len)
        ids = torch.from_numpy(self._arr[i].astype(np.int64))
        if not self.fixed_masks:
            return {"input_ids": ids}
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i)
        m, lab = mask_tokens(ids[None], self.info, self.mlm_prob, self.whole_word, g)
        return {"input_ids": m[0], "labels": lab[0]}


class MLMCollator:
    """Stacks windows; masks them unless they are already masked (fixed-mask eval items)."""

    def __init__(self, info, mlm_prob=0.15, whole_word=False):
        self.info, self.mlm_prob, self.whole_word = info, mlm_prob, whole_word

    def __call__(self, features):
        ids = torch.stack([f["input_ids"] for f in features])
        if "labels" in features[0]:
            return {"input_ids": ids, "labels": torch.stack([f["labels"] for f in features])}
        ids, labels = mask_tokens(ids, self.info, self.mlm_prob, self.whole_word)
        return {"input_ids": ids, "labels": labels}


def load_meta(data_dir):
    with open(os.path.join(data_dir, "meta.json"), encoding="utf-8") as f:
        return json.load(f)
