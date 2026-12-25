"""Dual pooling classification head for BERT-style encoders (BERT, RoBERTa, XLM-R).

The head keeps the [CLS] vector c and adds pooled views of the content tokens, i.e. every position except [CLS],
[SEP]-type special tokens and padding ([UNK] counts as content):

    t_i   = tanh(W_k h_i + b)                    W_k: H -> d (d = H/4), b: d
    u     = w + W_q c                            context vector; w: d, W_q: H -> d, W_q starts at zero
    s_i   = u^T t_i
    alpha = softmax of s over the content tokens
    p_att = sum_i alpha_i h_i                    view 1: attention pooling (selective, learned; c sets u)
    p_avg = sum_i m_i h_i / sum_i m_i            view 2: mean pooling (uniform, no parameters)
    f     = [c ; LN(p_att) ; LN(p_avg)]          3H
    y     = Linear(Dropout(f))                   C logits (C = 1: regression)

With W_q = 0, u = w is one context vector for every input, as in hierarchical attention networks (Yang et al.,
2016); training lets c move it per input. c enters u, not the tanh: a term inside the tanh is the same for every
token of an input, so where tanh is near-linear it adds a constant to every s_i, which the softmax cancels. With
the classifier columns of the pooled views at zero, the head is exactly the standard head y = Linear(Dropout(c)).

Every ablation runs through the same code, and VARIANTS names them (A-J, A0):
    views       any non-empty subset of ("cls", "attn", "max", "mean"), concatenated in that order;
                ("cls",) is the standard head, ("cls", "max", "mean") is ULMFiT's concat pooling
                (Howard and Ruder, 2018) with max and mean taken over the content tokens
    query       "cls": u = w + W_q c; "none": W_q is dropped, so u = w for every input
    classifier  "linear", "zero" (linear, all weights start at zero), or "mlp" (Linear -> GELU -> Dropout -> Linear) with mlp_hidden an int or
                "match": sized so the head has as many parameters as the full linear head (variant F)

Usage with a Hugging Face encoder:

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = DualPoolingClassifier.from_pretrained(path, num_labels=3, tokenizer=tok, **VARIANTS["F"])
    out = model(input_ids, attention_mask, labels=labels)          # out.loss, out.logits
    model.save_pretrained(out_dir)                                 # encoder + dual_pooling.json + head weights
    model = DualPoolingClassifier.from_pretrained(out_dir)         # the trained head, settings from the folder

Inputs must start with [CLS] (<s> for RoBERTa/XLM-R) and mark segments with [SEP], as in pretraining. Load
HelaBERT folders made by eval/make_hf_model.py with AutoTokenizer.from_pretrained(path, trust_remote_code=True),
which gives HelaBertTokenizer. Raw sp.encode and plain BertGenerationTokenizer add neither, so position 0 is then
the first word. DualPoolingClassifier raises on any batch whose position 0 is not the [CLS] id (require_cls),
which also catches left padding.

Take the special token ids from the tokenizer, not from config.json: for HelaBERT small_new and base, config.json
says bos/eos = 2/3 while [CLS]/[SEP] are 4/5.
"""
import json
import os
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

VIEWS = ("cls", "attn", "max", "mean")
DEFAULT_VIEWS = ("cls", "attn", "mean")
HEAD_CONFIG = "dual_pooling.json"
HEAD_WEIGHTS = "dual_pooling_head.safetensors"

# The ablation variants (head parameters at C = 3 for H = 384 / 768 in dual_pooling_redesign.md).
VARIANTS = {
    "A": dict(views=("cls",)),                       # standard head
    "A0": dict(views=("cls",), classifier="zero"),   # the same with the classifier starting at zero
    "B": dict(views=("cls",), classifier="mlp"),     # [CLS]-MLP, parameter-matched to F
    "C": dict(views=("mean",)),                      # mean only
    "D": dict(views=("cls", "mean")),                # c + mean
    "E": dict(views=("cls", "attn")),                # c + attention
    "F": dict(),                                     # full: c + attention + mean
    "G": dict(query="none"),                         # full, no query (u = w for every input)
    "H": dict(views=("attn", "mean")),               # attention + mean, no c
    "J": dict(views=("cls", "max", "mean")),         # c + max + mean (ULMFiT concat pooling)
}


def special_token_ids(tokenizer) -> list:
    """[CLS]/<s>, [SEP]/</s> and padding ids of a Hugging Face tokenizer. [UNK] is kept: it is content."""
    attrs = ("cls_token_id", "sep_token_id", "pad_token_id", "bos_token_id", "eos_token_id")
    return sorted({i for i in (getattr(tokenizer, a, None) for a in attrs) if i is not None})


_tokenizer_special_ids = special_token_ids  # from_pretrained has a parameter of the same name


def content_mask(input_ids: torch.Tensor, attention_mask: torch.Tensor, special_ids: torch.Tensor) -> torch.Tensor:
    """(B, n) bool, True at real tokens whose id is not in special_ids ([CLS], [SEP], padding)."""
    return attention_mask.to(torch.bool) & ~torch.isin(input_ids, special_ids.to(input_ids.device))


def _n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class _ZeroLinear(nn.Linear):
    """nn.Linear that starts at zero and draws no random numbers, so the rest of the head gets the same initial
    values with and without it: under one seed, variants F and G start as the same function."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class DualPoolingHead(nn.Module):
    """Maps final encoder states (B, n, H) and a content mask (B, n) to logits (B, C)."""

    def __init__(self, hidden_size: int, num_labels: int, views: Iterable[str] = DEFAULT_VIEWS, query: str = "cls",
                 score_dim: Optional[int] = None, pool_norm: bool = True, classifier: str = "linear",
                 mlp_hidden="match", dropout: float = 0.1):
        super().__init__()
        views = set(views)
        if not views or not views <= set(VIEWS):
            raise ValueError(f"views must be a non-empty subset of {VIEWS}, got {sorted(views)}")
        if query not in ("cls", "none"):
            raise ValueError(f"query must be 'cls' or 'none', got {query!r}")
        if classifier not in ("linear", "zero", "mlp"):
            raise ValueError(f"classifier must be 'linear', 'zero' or 'mlp', got {classifier!r}")
        H = hidden_size
        d = score_dim or H // 4
        self.views = tuple(v for v in VIEWS if v in views)
        self.query_mode = query
        self.classifier_mode = classifier

        if "attn" in self.views:
            self.key = nn.Linear(H, d)                                           # W_k, b
            self.context = nn.Parameter(torch.empty(d))                          # w
            nn.init.uniform_(self.context, -d ** -0.5, d ** -0.5)               # as nn.Linear(d, 1) draws it
            self.query = _ZeroLinear(H, d, bias=False) if query == "cls" else None   # W_q
            self.norm_attn = nn.LayerNorm(H) if pool_norm else nn.Identity()
        if "max" in self.views:
            self.norm_max = nn.LayerNorm(H) if pool_norm else nn.Identity()
        if "mean" in self.views:
            self.norm_mean = nn.LayerNorm(H) if pool_norm else nn.Identity()

        in_dim = H * len(self.views)
        self.dropout = nn.Dropout(dropout)
        self.mlp_hidden = None
        if classifier != "mlp":
            self.classifier = (_ZeroLinear if classifier == "zero" else nn.Linear)(in_dim, num_labels)
        else:
            if mlp_hidden == "match":
                target = _n_params(DualPoolingHead(H, num_labels, score_dim=d))
                mlp_hidden = max(1, round((target - _n_params(self) - num_labels) / (in_dim + 1 + num_labels)))
            self.mlp_hidden = int(mlp_hidden)
            self.classifier = nn.Sequential(nn.Linear(in_dim, self.mlp_hidden), nn.GELU(), nn.Dropout(dropout),
                                            nn.Linear(self.mlp_hidden, num_labels))

    def extra_repr(self) -> str:
        return f"views={self.views}, query={self.query_mode!r}"

    def context_vector(self, c: torch.Tensor) -> torch.Tensor:
        """u = w + W_q c, (B, d); without the query, w, (d,)."""
        return self.context if self.query is None else self.context + self.query(c)

    def features(self, hidden: torch.Tensor, pool_mask: torch.Tensor, context: Optional[torch.Tensor] = None):
        """The blocks of f, one per view (each (B, H)), and alpha ((B, n), or None without the attention view).
        context replaces the context vector u ((B, d) or (d,)), for diagnostics.

        The softmax and the three poolings run in fp32, also under fp16 autocast. A row with no content token
        pools to zeros in every view."""
        c = hidden[:, 0]
        blocks, alpha = [], None
        if "cls" in self.views:
            blocks.append(c)
        if any(v != "cls" for v in self.views):
            m = pool_mask.to(torch.bool)
            h = hidden.float()
        if "attn" in self.views:
            t = torch.tanh(self.key(hidden))                                     # (B, n, d)
            u = self.context_vector(c) if context is None else context           # (B, d) or (d,)
            s = (t.float() * u.float().unsqueeze(-2)).sum(-1)                   # (B, n)
            s = s.masked_fill(~m, torch.finfo(s.dtype).min)
            alpha = torch.softmax(s, dim=-1) * m
            p_att = (alpha.unsqueeze(-1) * h).sum(1)
            blocks.append(self.norm_attn(p_att.to(hidden.dtype)))
        if "max" in self.views:
            p_max = h.masked_fill(~m.unsqueeze(-1), float("-inf")).amax(1)
            p_max = torch.where(m.any(1, keepdim=True), p_max, torch.zeros_like(p_max))
            blocks.append(self.norm_max(p_max.to(hidden.dtype)))
        if "mean" in self.views:
            mf = m.unsqueeze(-1).to(h.dtype)
            p_avg = (h * mf).sum(1) / mf.sum(1).clamp(min=1.0)
            blocks.append(self.norm_mean(p_avg.to(hidden.dtype)))
        return blocks, alpha

    def forward(self, hidden: torch.Tensor, pool_mask: torch.Tensor):
        """hidden: (B, n, H), position 0 is [CLS]. pool_mask: (B, n) bool from content_mask.
        Returns (logits (B, C), alpha (B, n) or None)."""
        blocks, alpha = self.features(hidden, pool_mask)
        return self.classifier(self.dropout(torch.cat(blocks, dim=-1))), alpha


@dataclass
class DualPoolingOutput(SequenceClassifierOutput):
    pool_weights: Optional[torch.FloatTensor] = None                             # alpha, only on request


def _load_encoder(path: str, **kwargs):
    try:
        return AutoModel.from_pretrained(path, add_pooling_layer=False, **kwargs)          # the pooler is never used
    except TypeError:                                                            # ELECTRA and others have none
        return AutoModel.from_pretrained(path, **kwargs)


def marks_second_text(encoder: nn.Module, tokenizer) -> bool:
    """True for encoders with segment embeddings that their tokenizer uses (BERT, ELECTRA): the second text of a pair has token type 1."""
    return getattr(encoder.config, "type_vocab_size", 1) > 1 and "token_type_ids" in tokenizer("a", "b")


def token_types(input_ids: torch.Tensor, attention_mask: torch.Tensor, sep_token_id: int) -> torch.Tensor:
    """The token types that the tokenizers of BERT and ELECTRA give, from the ids alone: 1 after the first [SEP] up to the second, else 0."""
    sep = (input_ids == sep_token_id).int()
    return ((torch.cumsum(sep, 1) - sep == 1) & attention_mask.to(torch.bool)).long()


def with_token_types(encoder: nn.Module, tokenizer) -> nn.Module:
    """For code that calls the encoder with ids and mask only: if the tokenizer marks the second text, the encoder computes the marks itself."""
    if marks_second_text(encoder, tokenizer):
        sep = tokenizer.sep_token_id

        def add(module, args, kwargs):
            if kwargs.get("token_type_ids") is None:
                kwargs = dict(kwargs, token_type_ids=token_types(kwargs["input_ids"], kwargs["attention_mask"], sep))
            return args, kwargs
        encoder.register_forward_pre_hook(add, with_kwargs=True)
    return encoder


class DualPoolingClassifier(nn.Module):
    """A Hugging Face encoder plus DualPoolingHead. Cross-entropy loss, or MSE when num_labels == 1.

    cls_token_id: the id the tokenizer puts at position 0 ([CLS], or <s> for RoBERTa/XLM-R). With require_cls,
    a batch whose position 0 holds anything else (no [CLS] added, or left padding) raises.
    """

    def __init__(self, encoder: nn.Module, num_labels: int, special_token_ids: Iterable[int], cls_token_id: int,
                 require_cls: bool = True, **head_kwargs):
        super().__init__()
        special = sorted({int(i) for i in special_token_ids})
        if int(cls_token_id) not in special:
            raise ValueError(f"cls_token_id {cls_token_id} must be one of the special token ids {special}")
        self.encoder = encoder
        self.num_labels = num_labels
        self.cls_token_id = int(cls_token_id)
        self.require_cls = require_cls
        self.register_buffer("special_ids", torch.tensor(special, dtype=torch.long), persistent=False)
        head_kwargs.setdefault("dropout", getattr(encoder.config, "hidden_dropout_prob", 0.1))
        if "views" in head_kwargs:
            head_kwargs["views"] = tuple(head_kwargs["views"])                   # a list after a JSON round trip
        self.head = DualPoolingHead(encoder.config.hidden_size, num_labels, **head_kwargs)
        self.head_kwargs = dict(head_kwargs)
        if self.head.mlp_hidden is not None:
            self.head_kwargs["mlp_hidden"] = self.head.mlp_hidden                # saved resolved, not as "match"

    @classmethod
    def from_pretrained(cls, path: str, num_labels: Optional[int] = None, tokenizer=None,
                        special_token_ids: Optional[Iterable[int]] = None, cls_token_id: Optional[int] = None,
                        **head_kwargs):
        """A folder written by save_pretrained gives back the trained classifier, with the head settings stored
        there (num_labels, if given, must match; no head_kwargs). Any other encoder folder gets a new head: give
        num_labels, and the tokenizer (or special_token_ids and cls_token_id)."""
        cfg_path = os.path.join(path, HEAD_CONFIG)
        if os.path.isfile(cfg_path):
            with open(cfg_path) as f:
                cfg = json.load(f)
            if head_kwargs or num_labels not in (None, cfg["num_labels"]):
                raise ValueError(f"{path} holds a trained head; its settings come from {HEAD_CONFIG}")
            model = cls(_load_encoder(path), cfg["num_labels"], cfg["special_token_ids"], cfg["cls_token_id"],
                        require_cls=cfg["require_cls"], **cfg["head_kwargs"])
            model.head.load_state_dict(load_file(os.path.join(path, HEAD_WEIGHTS)))
            return model
        if num_labels is None:
            raise ValueError("num_labels is needed for a new head")
        if tokenizer is not None:
            special_token_ids = special_token_ids or _tokenizer_special_ids(tokenizer)
            cls_token_id = tokenizer.cls_token_id if cls_token_id is None else cls_token_id
        if special_token_ids is None or cls_token_id is None:
            raise ValueError("give the tokenizer, or both special_token_ids and cls_token_id")
        return cls(_load_encoder(path), num_labels, special_token_ids, cls_token_id, **head_kwargs)

    def save_pretrained(self, path: str, **kwargs):
        """Writes the encoder (its config.json and weights, through its own save_pretrained; kwargs go there) and
        the head (dual_pooling.json with its settings, dual_pooling_head.safetensors with its weights)."""
        os.makedirs(path, exist_ok=True)
        self.encoder.save_pretrained(path, **kwargs)
        head_kwargs = {k: list(v) if isinstance(v, tuple) else v for k, v in self.head_kwargs.items()}
        cfg = {"num_labels": self.num_labels, "special_token_ids": self.special_ids.tolist(),
               "cls_token_id": self.cls_token_id, "require_cls": self.require_cls, "head_kwargs": head_kwargs}
        with open(os.path.join(path, HEAD_CONFIG), "w") as f:
            json.dump(cfg, f, indent=1)
        save_file({k: v.detach().contiguous().cpu() for k, v in self.head.state_dict().items()},
                  os.path.join(path, HEAD_WEIGHTS))

    def check_inputs(self, input_ids: torch.Tensor):
        if self.require_cls and not (input_ids[:, 0] == self.cls_token_id).all():
            raise ValueError(f"position 0 is not the [CLS]/<s> id ({self.cls_token_id}): the tokenizer added no "
                             "[CLS]/<s>, or the batch is padded on the left. Prepend [CLS], end each segment with "
                             "[SEP] as in pretraining, and pad on the right; or pass require_cls=False.")

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None, return_pool_weights=False):
        self.check_inputs(input_ids)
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


@torch.no_grad()
def pool_stats(model: DualPoolingClassifier, input_ids: torch.Tensor, attention_mask: torch.Tensor,
               mean_context: Optional[torch.Tensor] = None, return_context: bool = False) -> dict:
    """Per-example diagnostics for one batch, in eval mode (call model.eval() first). Lists of length B:
      n_content       content tokens
      pred            argmax class, or the regression value
      alpha_entropy   H(alpha) / log(n_content), 1 = uniform (attention view; nan for n_content < 2)
      alpha_eff       exp(H(alpha)), the effective number of pooled tokens
      alpha_max       the largest weight
      query_ratio     |W_q c| / |w|: how far c moves the context vector (query "cls" only)
      steer_tv        with mean_context (d,), e.g. the test-set mean of u: the total variation between alpha under
                      this input's u and under mean_context, i.e. the share of attention mass that moves because u
                      depends on this input's c (0: c only acts as a constant bias on u)
      logit_<view>    that view's block of the linear classifier applied to its features, U_v f_v (C values each),
                      for the analysis of how much the logits lean on each view (linear classifier only)
    With return_context, "context" holds the context vectors u as a (B, d) float tensor (not a list).
    """
    model.check_inputs(input_ids)
    head = model.head
    hidden = model.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    m = content_mask(input_ids, attention_mask, model.special_ids)
    blocks, alpha = head.features(hidden, m)
    f = torch.cat(blocks, dim=-1)
    logits = head.classifier(f).float()
    n = m.sum(1)
    out = {"n_content": n.tolist(),
           "pred": (logits.squeeze(-1) if model.num_labels == 1 else logits.argmax(-1)).tolist()}
    if alpha is not None:
        ent = -(alpha * torch.log(alpha.clamp_min(1e-30))).sum(1)
        norm = torch.log(n.float()).where(n > 1, torch.full_like(ent, float("nan")))
        out.update(alpha_entropy=(ent / norm).tolist(), alpha_eff=ent.exp().tolist(),
                   alpha_max=alpha.max(1).values.tolist())
        if head.query is not None:
            qc = head.query(hidden[:, 0]).float()
            out["query_ratio"] = (qc.norm(dim=-1) / head.context.float().norm()).tolist()
            if mean_context is not None:
                alpha_bar = head.features(hidden, m, context=mean_context.to(hidden.device))[1]
                out["steer_tv"] = (0.5 * (alpha - alpha_bar).abs().sum(1)).tolist()
        if return_context:
            out["context"] = head.context_vector(hidden[:, 0]).float().expand(len(hidden), -1).cpu()
    if isinstance(head.classifier, nn.Linear):
        W, H = head.classifier.weight.float(), hidden.shape[-1]
        for j, (v, blk) in enumerate(zip(head.views, blocks)):
            out[f"logit_{v}"] = (blk.float() @ W[:, j * H:(j + 1) * H].T).tolist()
    return out
