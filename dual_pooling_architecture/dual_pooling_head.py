"""Dual pooling classification head for BERT-style encoders (BERT, RoBERTa, XLM-R).

The head keeps the [CLS] vector c and adds two pooled views of the content tokens, i.e. every position
except [CLS], [SEP]-type special tokens and padding:

    s_i   = w^T tanh(W_k h_i + W_q c + b)        W_k, W_q: H -> d (d = H/4), b: d, w: d
    alpha = softmax of s over the content tokens
    p_att = sum_i alpha_i h_i                    view 1: [CLS]-guided attention pooling (selective, learned)
    p_avg = sum_i m_i h_i / sum_i m_i            view 2: mean pooling (uniform, no parameters)
    f     = [c ; LN(p_att) ; LN(p_avg)]          3H
    y     = Linear(Dropout(f))                   C logits (C = 1: regression)

With the classifier columns of the two pooled views at zero this is exactly the standard head
y = Linear(Dropout(c)), so the head can only add to it.

Every ablation runs through the same code:
    views       any non-empty subset of ("cls", "attn", "mean"); ("cls",) is the standard head
    query       "cls": the scores see c; "none": W_q is dropped and w acts as a learned global context
                vector, as in hierarchical attention networks (Yang et al., 2016)
    classifier  "linear", or "mlp" (Linear -> GELU -> Dropout -> Linear) with mlp_hidden an int or
                "match": sized so the head has as many parameters as the full linear head
                (views=("cls",), classifier="mlp" is the parameter-matched [CLS]-MLP control)

Usage with a Hugging Face encoder and the Trainer:

    model = DualPoolingClassifier.from_pretrained(path, num_labels=3,
                                                  special_token_ids=special_token_ids(tokenizer))
    out = model(input_ids, attention_mask, labels=labels)          # out.loss, out.logits

Inputs must start with [CLS] (<s> for RoBERTa/XLM-R) and mark segments with [SEP], as in pretraining. Load
HelaBERT folders made by eval/make_hf_model.py with AutoTokenizer.from_pretrained(path, trust_remote_code=True),
which gives HelaBertTokenizer. Raw sp.encode and plain BertGenerationTokenizer add neither, so position 0 is then
the first word; DualPoolingClassifier raises on such batches (require_cls).

Take the special token ids from the tokenizer, not from config.json: the bos/eos ids in some HelaBERT
configs do not match the tokenizer (old HelaBERT-Small: config bos/eos = 1/2, tokenizer <s>/</s> = 2/3).
"""
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

VIEWS = ("cls", "attn", "mean")


def special_token_ids(tokenizer) -> list:
    """[CLS]/<s>, [SEP]/</s> and padding ids of a Hugging Face tokenizer. [UNK] is kept: it is content."""
    attrs = ("cls_token_id", "sep_token_id", "pad_token_id", "bos_token_id", "eos_token_id")
    return sorted({i for i in (getattr(tokenizer, a, None) for a in attrs) if i is not None})


def content_mask(input_ids: torch.Tensor, attention_mask: torch.Tensor, special_ids: torch.Tensor) -> torch.Tensor:
    """(B, n) bool, True at real tokens whose id is not in special_ids ([CLS], [SEP], padding)."""
    return attention_mask.to(torch.bool) & ~torch.isin(input_ids, special_ids.to(input_ids.device))


def _n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class DualPoolingHead(nn.Module):
    """Maps final encoder states (B, n, H) and a content mask (B, n) to logits (B, C)."""

    def __init__(self, hidden_size: int, num_labels: int, views: Iterable[str] = VIEWS, query: str = "cls",
                 score_dim: Optional[int] = None, pool_norm: bool = True, classifier: str = "linear",
                 mlp_hidden="match", dropout: float = 0.1):
        super().__init__()
        views = set(views)
        if not views or not views <= set(VIEWS):
            raise ValueError(f"views must be a non-empty subset of {VIEWS}, got {sorted(views)}")
        if query not in ("cls", "none"):
            raise ValueError(f"query must be 'cls' or 'none', got {query!r}")
        if classifier not in ("linear", "mlp"):
            raise ValueError(f"classifier must be 'linear' or 'mlp', got {classifier!r}")
        H = hidden_size
        d = score_dim or H // 4
        self.views = tuple(v for v in VIEWS if v in views)
        self.query_mode = query

        if "attn" in self.views:
            self.key = nn.Linear(H, d)                                       # W_k, b
            self.query = nn.Linear(H, d, bias=False) if query == "cls" else None  # W_q
            self.score = nn.Linear(d, 1, bias=False)                         # w (softmax is shift-invariant)
            self.norm_attn = nn.LayerNorm(H) if pool_norm else nn.Identity()
        if "mean" in self.views:
            self.norm_mean = nn.LayerNorm(H) if pool_norm else nn.Identity()

        in_dim = H * len(self.views)
        self.dropout = nn.Dropout(dropout)
        if classifier == "linear":
            self.classifier = nn.Linear(in_dim, num_labels)
        else:
            if mlp_hidden == "match":
                target = _n_params(DualPoolingHead(H, num_labels, score_dim=d))
                mlp_hidden = max(1, round((target - _n_params(self) - num_labels) / (in_dim + 1 + num_labels)))
            self.classifier = nn.Sequential(nn.Linear(in_dim, int(mlp_hidden)), nn.GELU(), nn.Dropout(dropout),
                                            nn.Linear(int(mlp_hidden), num_labels))

    def extra_repr(self) -> str:
        return f"views={self.views}, query={self.query_mode!r}"

    def forward(self, hidden: torch.Tensor, pool_mask: torch.Tensor):
        """hidden: (B, n, H), position 0 is [CLS]. pool_mask: (B, n) bool from content_mask.
        Returns (logits (B, C), alpha (B, n) or None). A row with no content token pools to zeros."""
        c = hidden[:, 0]
        feats, alpha = [], None
        if "cls" in self.views:
            feats.append(c)
        if "attn" in self.views or "mean" in self.views:
            m = pool_mask.to(torch.bool)
            h = hidden.float()                                               # pool in fp32 under fp16
        if "attn" in self.views:
            k = self.key(hidden)
            if self.query is not None:
                k = k + self.query(c).unsqueeze(1)
            s = self.score(torch.tanh(k)).squeeze(-1).float()               # (B, n)
            s = s.masked_fill(~m, torch.finfo(s.dtype).min)
            alpha = torch.softmax(s, dim=-1) * m
            p_att = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)
            feats.append(self.norm_attn(p_att.to(hidden.dtype)))
        if "mean" in self.views:
            mf = m.unsqueeze(-1).to(h.dtype)
            p_avg = (h * mf).sum(1) / mf.sum(1).clamp(min=1.0)
            feats.append(self.norm_mean(p_avg.to(hidden.dtype)))
        logits = self.classifier(self.dropout(torch.cat(feats, dim=-1)))
        return logits, alpha


@dataclass
class DualPoolingOutput(SequenceClassifierOutput):
    pool_weights: Optional[torch.FloatTensor] = None                         # alpha, only on request


class DualPoolingClassifier(nn.Module):
    """A Hugging Face encoder plus DualPoolingHead. Cross-entropy loss, or MSE when num_labels == 1.

    require_cls: raise if any input does not start with a special token, i.e. the tokenizer added no [CLS].
    """

    def __init__(self, encoder: nn.Module, num_labels: int, special_token_ids: Iterable[int],
                 require_cls: bool = True, **head_kwargs):
        super().__init__()
        self.encoder = encoder
        self.num_labels = num_labels
        self.require_cls = require_cls
        self.register_buffer("special_ids", torch.tensor(sorted(set(special_token_ids)), dtype=torch.long),
                             persistent=False)
        head_kwargs.setdefault("dropout", getattr(encoder.config, "hidden_dropout_prob", 0.1))
        self.head = DualPoolingHead(encoder.config.hidden_size, num_labels, **head_kwargs)

    @classmethod
    def from_pretrained(cls, path: str, num_labels: int, special_token_ids: Iterable[int], **head_kwargs):
        try:
            encoder = AutoModel.from_pretrained(path, add_pooling_layer=False)  # the pooler is never used
        except TypeError:
            encoder = AutoModel.from_pretrained(path)
        return cls(encoder, num_labels, special_token_ids, **head_kwargs)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None, return_pool_weights=False):
        if self.require_cls and not torch.isin(input_ids[:, 0], self.special_ids).all():
            raise ValueError("position 0 is not a special token: the tokenizer added no [CLS]/<s>. Prepend [CLS] "
                             "and end each segment with [SEP], as in pretraining, or pass require_cls=False.")
        extra = {} if token_type_ids is None else {"token_type_ids": token_type_ids}
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **extra).last_hidden_state
        logits, alpha = self.head(hidden, content_mask(input_ids, attention_mask, self.special_ids))
        loss = None
        if labels is not None:
            if self.num_labels == 1:
                loss = F.mse_loss(logits.squeeze(-1).float(), labels.float())
            else:
                loss = F.cross_entropy(logits.float(), labels)
        return DualPoolingOutput(loss=loss, logits=logits, pool_weights=alpha if return_pool_weights else None)
