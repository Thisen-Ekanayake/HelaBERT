"""Dual pooling v3: segment-aware dual pooling of tokens and token relations, started by a closed-form EM round.

Why v1 / v2.1 did not beat the standard head, and what changes here (measurements and proofs: dual_pooling_v3.md):
  1. At the usual learning rate of 2e-5 a classification head hardly learns. Adam moves an entry by at most about the
     learning rate per step, and after a whole run every trained head still has cosine 0.998 or more with its random start
     (0.9998 for the standard head). So it is the encoder that adapts its states to a random readout, and to queries that
     first look in random places. With enough data it gets there, and then all heads tie; with little data it does not.
     Here the attention queries and the classifier START at a closed-form solution on the pretrained features (train rows
     only), and fine-tuning only has to add what the features lack.
  2. For a pair of texts, one pooling over both dilutes the short text by its share of the tokens, and no function that
     adds up what each text says alone can tell whether two texts match. Here every segment is pooled separately, and each
     token is compared with its best match in the other segment BEFORE pooling.

Streams X of token vectors, for each segment s (a single text has one segment and only the first kind of stream):
    h_i                                the encoder's states at the depths `tok`: the last layer, or embeddings, middle and
                                       last layer (depths="loo": whichever the leave-one-out loss of the start prefers)
    r_i = [|x_i - g_i| ; x_i * g_i]    x_i compared with its soft match g_i = sum_j softmax_j(cos(x_i, x_j) / t) x_j in the
                                       other segment; x are the token embeddings ("emb") and the last states ("last")
Two views of every stream, the two limiting cases of where the evidence for a label can sit:
    mean        m = mean_i X_i                                                    spread over many tokens
    attention   a_k = sum_i alpha_ik X_i,  alpha_.k = softmax_i(q_k . (X_i - m))   in one token at an unknown place
f = [c ; every m ; every a], standardised with one mean and scale per feature;  logits = W f + b.

fit_start(): M-step: ridge classifier on [c ; every m]; its class directions delta_k are the first queries.
    E-step: q_k = sharp * delta_k / sd(delta_k . (X_i - m)), so alpha_ik is the posterior that token i carries the evidence.
    M-step: ridge classifier on all of f gives W, b. `rounds` repeats E and M. The exact leave-one-out loss on the train
    rows chooses the ridge penalty, the round and the depths, so nothing is tuned by hand and no dev or test row is used.
interpolate(start, best, w): the start and the fine-tuned model are two working models with the same architecture, and weights
    between them can be better than both (--mix of eval/run_sinhala_glue.py chooses w on dev). A random start has no such path.
"""
import json
import os
from typing import Callable, Iterable, Optional, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from dual_pooling_head import DualPoolingOutput, _load_encoder, _tokenizer_special_ids, content_mask

EM_CONFIG, EM_WEIGHTS = "dual_pooling_em.json", "dual_pooling_em.safetensors"
LAYERS = {"emb": 0.0, "last": 1.0}                                          # depth in the encoder; 0.5 is its middle layer
DEPTH_SETS = ({"tok": ("last",)}, {"tok": ("emb", 0.5, "last")})            # depths="loo": see EMDualPoolingClassifier
# heads of the evaluation (--head of eval/run_sinhala_glue.py). NOT FROZEN YET: V3's settings follow the dev screen.
V3 = dict(rounds=2, one_se=True, depths="loo")
EM_VARIANTS = {
    "V3": V3,                                                               # the full head
    "V3mean": dict(V3, em_tok=False, em_rel=False),                         # mean views only: what the attention adds
    "V3rand": dict(V3, rand_q=True, rounds=1),                              # attention in random directions
    "V3norel": dict(V3, rel=()),                                            # no token relations
    "V3last": dict(rounds=2, one_se=True, tok=("last",)),                   # token states of the last layer only
    "V3deep": dict(rounds=2, one_se=True, tok=("emb", 0.5, "last")),        # token states at three depths on every task
    "V3cold": dict(V3, cold=True),                                          # classifier from random numbers
    "V3cls": dict(one_se=True, tok=(), rel=()),                             # the standard head with the closed-form start
}


# ---------------------------------------------------------------- closed-form classifier

def standardise(X: torch.Tensor):
    mu, sd = X.mean(0), X.std(0)
    return mu, torch.where(sd > 1e-6, sd, torch.ones_like(sd))


@torch.enable_grad()
def _calibrate(S: torch.Tensor, y: torch.Tensor, steps: int = 100):
    """argmin over (a > 0, b) of the log loss of a S + b, by L-BFGS on (log a, b)."""
    scale = S.std().clamp(min=1e-12)
    S = S / scale
    th = torch.zeros(1 + S.shape[1], dtype=torch.double, device=S.device, requires_grad=True)
    opt = torch.optim.LBFGS([th], max_iter=steps, line_search_fn="strong_wolfe")

    def nll():
        return F.cross_entropy(th[0].exp() * S + th[1:], y)

    def closure():
        opt.zero_grad()
        loss = nll()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return nll().item(), th[0].exp() / scale, th[1:].detach()


@torch.no_grad()
def ridge_loo(X: torch.Tensor, y: torch.Tensor, C: int, grid=tuple(10.0 ** (k / 2) for k in range(-4, 11)),
              one_se: bool = False):
    """Closed-form linear classifier (C >= 2) or regressor (C = 1) on features X (n, D): W (C, D), b (C), info.

    Least squares on one-hot targets T (its solution spans the LDA directions) with an L2 penalty lam. The leave-one-out
    scores are exact and need one eigendecomposition: with the hat matrix H(lam), intercept included,
    s_i^loo = (s_i - H_ii t_i) / (1 - H_ii), i.e. the intercept is refitted without row i as well. (With a centring kept
    fixed, the centred rows sum to zero, so for D > n the other rows would give row i's label away.) lam has the lowest
    leave-one-out loss: squared error, or for classes the log loss after a calibration logits = a s^loo + b with one
    slope a > 0 and C biases (a free sign could exploit that a class mean without row i is anti-correlated with row i's
    label).

    The residuals on the rows themselves are (1 - H_ii) times the leave-one-out ones, so a fit with a high leverage leaves
    the encoder little to learn from. one_se takes the largest lam whose leave-one-out loss is within one standard error
    of the lowest (the usual one-standard-error rule): as good as can be told, and with a lower leverage."""
    Z, n = X.double(), len(X)                                               # one copy, standardised in place: D can be 40,000
    T = (F.one_hot(y, C) if C > 1 else y[:, None]).double()
    mu, sd = standardise(Z)
    Z, t0 = Z.sub_(mu).div_(sd) if Z is not X else (Z - mu) / sd, T.mean(0)
    if Z.shape[1] <= n:
        e, V = torch.linalg.eigh(Z.T @ Z)
        U = Z @ V / e.clamp(min=1e-9).sqrt()
    else:
        e, U = torch.linalg.eigh(Z @ Z.T)
    keep = e > e.max() * 1e-10
    e, U = e[keep], U[:, keep]
    UT, U2, fits = U.T @ (T - t0), U ** 2, []
    for lam in grid:
        lam = lam * Z.shape[1]                                              # per feature, so the grid is width-free
        f = e / (e + lam)
        S, h = U @ (f[:, None] * UT) + t0, (U2 @ f + 1 / n).clamp(max=1 - 1e-6)[:, None]
        loo = (S - h * T) / (1 - h)
        if C == 1:
            a, b, row = 1.0, torch.zeros(1).to(T), ((loo - T) ** 2)[:, 0].cpu()
        else:
            S_, y_ = loo.cpu(), y.cpu()                                     # C + 1 numbers: 50x faster than on the GPU
            _, a, b = _calibrate(S_, y_)
            row = F.cross_entropy(a * S_ + b, y_, reduction="none")
        fits.append((row.mean().item(), lam, a, b, h.mean().item(), (row.std() / n ** 0.5).item()))
    best = min(fits, key=lambda x: x[0])
    if one_se:
        best = max((x for x in fits if x[0] <= best[0] + best[5]), key=lambda x: x[1])
    loss, lam, a, b, lev, _ = best
    a, b = (v.to(T) if torch.is_tensor(v) else v for v in (a, b))
    W = (Z.T @ (U @ (UT / (e + lam)[:, None]))).T                            # (C, D) on standardised features
    W_raw = a * W / sd
    return W_raw.float(), (a * t0 + b - W_raw @ mu).float(), {"loo_loss": loss, "lam": lam, "slope": float(a),
                                                              "leverage": lev}


# ---------------------------------------------------------------- the start and the fine-tuned model in one model

def calibrated_loss(y, z) -> float:
    """The lowest log loss of a z + b over a >= 0 and one bias per class (for one output: the lowest squared error over a >= 0
    and b, relative to the variance of y). It ranks score matrices by what they know, not by how confident they are."""
    z = torch.as_tensor(z).double().reshape(len(y), -1)
    if z.shape[1] == 1:
        y, z = torch.as_tensor(y).double(), z[:, 0]
        c = ((y - y.mean()) * (z - z.mean())).mean() / (y.std(correction=0) * z.std(correction=0)).clamp(min=1e-12)
        return float(1 - c.clamp(min=0) ** 2)
    y = torch.as_tensor(y).long()
    z = z - z.mean(1, keepdim=True)
    if z.abs().max() > 1e-12:
        loss, _, _ = _calibrate(z / z.std(), y)
    else:                                                                   # constant scores: the class shares
        loss = F.cross_entropy(torch.bincount(y, minlength=z.shape[1]).double().clamp(min=1e-9).log().expand(len(y), -1), y)
    return float(loss)


def interpolate(start, end, a: float):
    """(1 - a) start + a end of two state dicts of the same model; what is not a float comes from end."""
    return {k: torch.lerp(start[k].to(v), v, a) if v.is_floating_point() else v for k, v in end.items()}


# ---------------------------------------------------------------- pooling

def mean_pool(h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    w = m.unsqueeze(-1).float()
    return (h.float() * w).sum(1) / w.sum(1).clamp(min=1)


def soft_match(h: torch.Tensor, m_other: torch.Tensor, t: float):
    """g_i = sum_j softmax_j(cos(h_i, h_j) / t) h_j over the other segment (B, n, H), and the best cosine (B, n)."""
    u = F.normalize(h, dim=-1)
    s = (u @ u.transpose(1, 2)).masked_fill(~m_other[:, None, :], -1e4)
    return (torch.softmax(s / t, -1) * m_other[:, None, :]) @ h, s.amax(-1)


def segment_masks(input_ids: torch.Tensor, attention_mask: torch.Tensor, special_ids: torch.Tensor, sep_id: int):
    """Content tokens of segment a (before the first separator) and segment b (after it; empty for a single text).
    Works for [CLS] a [SEP] b [SEP] and <s> a </s></s> b </s>."""
    content = content_mask(input_ids, attention_mask, special_ids)
    sep = (input_ids == sep_id).int()
    after = torch.cumsum(sep, 1) - sep > 0
    return content & ~after, content & after


class EMDualPoolingHead(nn.Module):
    """See the module docstring. forward(hidden, mask_a, mask_b) -> logits (B, C); hidden is the tuple of all hidden
    states if needs_layers, else the last one. num_labels = 1 is regression (its two directions are +delta, -delta)."""

    def __init__(self, hidden_size: int, num_labels: int, pair: bool, dropout: float = 0.1,
                 tok=True, rel: Sequence = ("emb", "last"), t: float = 0.05, sharp=1.0, rounds: int = 1,
                 em_tok: bool = True, em_rel: bool = True, cls: bool = True, rand_q: bool = False, cold: bool = False,
                 one_se: bool = False):
        super().__init__()
        H, C = hidden_size, num_labels
        self.C, self.K, self.t, self.sharp, self.rounds, self.info = C, max(C, 2), t, sharp, rounds, {}
        self.pair, self.cls, self.rand_q, self.cold, self.one_se = pair, cls, rand_q, cold, one_se
        self.tok, self.rel = ([LAYERS.get(d, d) for d in x] for x in          # depths of the token and relation streams
                              (("last",) * tok if isinstance(tok, bool) else tok, rel if pair else ()))
        self.needs_layers = any(d != 1.0 for d in self.tok + self.rel)
        S = 2 if pair else 1
        self.dims = [H] * (S * len(self.tok)) + [2 * H] * (S * len(self.rel))   # one entry per (stream, segment)
        on = [em_tok] * (S * len(self.tok)) + [em_rel] * (S * len(self.rel))    # which of them get an attention view
        self.query = nn.ParameterDict({str(j): nn.Parameter(torch.zeros(self.K, d))
                                       for j, (d, o) in enumerate(zip(self.dims, on)) if o})
        self.n_cls = H * cls
        self.n_mean = self.n_cls + sum(self.dims)
        D = self.n_mean + self.K * sum(self.dims[int(j)] for j in self.query)
        self.drop, self.out = nn.Dropout(dropout), nn.Linear(D, C)
        self.register_buffer("mu", torch.zeros(D))
        self.register_buffer("sd", torch.ones(D))

    def streams(self, hidden, ma, mb):
        """c and [(X, mask)] in the order of self.dims, in fp32."""
        h = (hidden[-1] if self.needs_layers else hidden).float()
        at = lambda d: h if d == 1.0 else hidden[round(d * (len(hidden) - 1))].float()             # noqa: E731
        out = [(at(d), m) for d in self.tok for m in ((ma, mb) if self.pair else (ma,))]
        for x in map(at, self.rel):
            for m, o in ((ma, mb), (mb, ma)):
                g, _ = soft_match(x, o, self.t)
                out.append((torch.cat([(x - g).abs(), x * g], -1), m))
        return h[:, 0], out

    def features(self, hidden, ma, mb, attend: bool = True, return_alpha: bool = False):
        """f before standardisation (B, D); with return_alpha also {stream: alpha (B, K, n)}."""
        c, st = self.streams(hidden, ma, mb)
        means, alphas = [mean_pool(X, m) for X, m in st], {}
        f = ([c] if self.cls else []) + means
        for j in self.query if attend else ():
            (X, m), p = st[int(j)], means[int(j)]
            s = ((X - p[:, None]) @ self.query[j].float().T).transpose(1, 2)                       # (B, K, n)
            alphas[j] = torch.softmax(s.masked_fill(~m[:, None], -1e9), -1) * m[:, None]
            f.append((alphas[j] @ X).flatten(1))
        return (torch.cat(f, -1), alphas) if return_alpha else torch.cat(f, -1)

    def forward(self, hidden, ma, mb):
        with torch.autocast("cuda", enabled=False):                         # fp32: a mean can be large next to its sd
            f = (self.features(hidden, ma, mb) - self.mu) / self.sd
        return self.out(self.drop(f))

    @staticmethod
    def unit(q, cov):
        """q scaled so that the token scores q . (X_i - m) have standard deviation 1."""
        return q / torch.einsum("kd,de,ke->k", q, cov[0] / cov[1], q).clamp(min=1e-20).sqrt()[:, None]

    @torch.no_grad()
    def fit_start(self, batches: Callable[[], Iterable], y: torch.Tensor):
        """The closed-form start. batches() goes over the train rows once and yields (hidden, mask_a, mask_b, row
        indices), with the encoder in eval mode; y holds all labels, on the head's device."""
        dev = self.mu.device

        def passes(fn, D):
            X = torch.empty(len(y), D, device=dev)
            for hidden, ma, mb, rows in batches():
                X[rows] = fn(hidden, ma, mb)
            return X
        unit, best = {}, None
        if self.query:
            cov = [[torch.zeros(d, d, device=dev), 0] for d in self.dims]

            def first(hidden, ma, mb):
                c, st = self.streams(hidden, ma, mb)
                means = [mean_pool(X, m) for X, m in st]
                for j in self.query:                                        # tokens around the mean of their own segment
                    (X, m), p = st[int(j)], means[int(j)]
                    v = (X - p[:, None])[m]
                    cov[int(j)][0] += v.T @ v
                    cov[int(j)][1] += len(v)
                return torch.cat(([c] if self.cls else []) + means, -1)
            W, _, info = ridge_loo(passes(first, self.n_mean), y, self.C)
            self.info["loo_mean_view"] = info["loo_loss"]
            W = torch.cat([W, -W]) if self.C == 1 else W - W.mean(0)
            parts = torch.split(W[:, self.n_cls:], self.dims, dim=1)
            for j in self.query:
                q = torch.randn_like(parts[int(j)]) if self.rand_q else parts[int(j)]
                unit[j] = self.unit(q, cov[int(j)])
        for r in range(self.rounds):
            if r:                                                           # E-step from the last fit's attention views
                Wr = best[4] / best[3].float()
                Wr, off, unit = torch.cat([Wr, -Wr]) if self.C == 1 else Wr, self.n_mean, {}
                for j in self.query:
                    d = self.dims[int(j)]
                    B = Wr[:, off:off + self.K * d].reshape(self.K, self.K, d)                     # [class, view a_k, dim]
                    own = B.diagonal(dim1=0, dim2=1).T
                    unit[j] = self.unit(own - (B.sum(0) - own) / (self.K - 1), cov[int(j)])
                    off += self.K * d
            for k in ((1.0, 2.0, 4.0) if self.sharp == "loo" and self.query else (self.sharp,)):
                for j in self.query:
                    self.query[j].copy_(k * unit[j])
                X = passes(self.features, len(self.mu))
                mu, sd = standardise(X.double())
                X.sub_(mu.float()).div_(sd.float())
                W, b, info = ridge_loo(X, y, self.C, one_se=self.one_se)
                self.info[f"loo_round{r + 1}_sharp{k}"] = info["loo_loss"]
                if best is None or info["loo_loss"] < best[0]:
                    best = (info["loo_loss"], k, mu, sd, W, b, dict(info, round=r + 1), unit)
        _, k, mu, sd, W, b, info, unit = best
        self.mu.copy_(mu)
        self.sd.copy_(sd)
        for j in self.query:
            self.query[j].copy_(k * unit[j])
        if not self.cold:                                                   # cold (control): only the queries start fitted
            self.out.weight.copy_(W)
            self.out.bias.copy_(b)
        self.info.update(info, sharp=k)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return self.info


# ---------------------------------------------------------------- encoder + head

class EMDualPoolingClassifier(nn.Module):
    """A Hugging Face encoder plus EMDualPoolingHead. Cross-entropy loss, or MSE when num_labels == 1. Call fit_start()
    with the train rows before fine-tuning. Same interface as DualPoolingClassifier (dual_pooling_head.py).
    depths: a sequence of settings of the head's `tok`/`rel`; fit_start() fits the start with each of them and keeps the
    head whose leave-one-out loss on the train rows is lowest ("loo": DEPTH_SETS). Until then the head has the last one."""

    def __init__(self, encoder: nn.Module, num_labels: int, pair: bool, special_token_ids: Iterable[int],
                 cls_token_id: int, sep_token_id: int, depths=None, **head_kwargs):
        super().__init__()
        self.encoder, self.num_labels, self.pair = encoder, num_labels, bool(pair)
        self.cls_token_id, self.sep_token_id = int(cls_token_id), int(sep_token_id)
        self.register_buffer("special_ids", torch.tensor(sorted({int(i) for i in special_token_ids}), dtype=torch.long),
                             persistent=False)
        head_kwargs.setdefault("dropout", getattr(encoder.config, "hidden_dropout_prob", 0.1))
        self.depths = [dict(d) for d in (DEPTH_SETS if depths == "loo" else depths or ())]
        self._set_head({**head_kwargs, **(self.depths[-1] if self.depths else {})})

    def _set_head(self, kwargs):
        self.head_kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in kwargs.items()}
        self.head = EMDualPoolingHead(self.encoder.config.hidden_size, self.num_labels, self.pair,
                                      **self.head_kwargs).to(self.special_ids.device)

    @classmethod
    def from_pretrained(cls, path: str, num_labels: Optional[int] = None, pair: Optional[bool] = None, tokenizer=None,
                        **head_kwargs):
        """A folder written by save_pretrained gives back the trained classifier. Any other encoder folder gets a new
        head: give num_labels, pair (two texts per row?) and the tokenizer."""
        cfg_path = os.path.join(path, EM_CONFIG)
        if os.path.isfile(cfg_path):
            with open(cfg_path) as f:
                cfg = json.load(f)
            if head_kwargs or num_labels not in (None, cfg["num_labels"]) or pair not in (None, cfg["pair"]):
                raise ValueError(f"{path} holds a trained head; its settings come from {EM_CONFIG}")
            model = cls(_load_encoder(path), cfg["num_labels"], cfg["pair"], cfg["special_token_ids"],
                        cfg["cls_token_id"], cfg["sep_token_id"], **cfg["head_kwargs"])
            model.head.load_state_dict(load_file(os.path.join(path, EM_WEIGHTS)))
            return model
        if num_labels is None or pair is None or tokenizer is None:
            raise ValueError("a new head needs num_labels, pair and the tokenizer")
        return cls(_load_encoder(path), num_labels, pair, _tokenizer_special_ids(tokenizer), tokenizer.cls_token_id,
                   tokenizer.sep_token_id, **head_kwargs)

    def save_pretrained(self, path: str, **kwargs):
        """The encoder (config.json and weights) and the head (its settings as JSON, its weights as safetensors)."""
        os.makedirs(path, exist_ok=True)
        self.encoder.save_pretrained(path, **kwargs)
        cfg = {"num_labels": self.num_labels, "pair": self.pair, "special_token_ids": self.special_ids.tolist(),
               "cls_token_id": self.cls_token_id, "sep_token_id": self.sep_token_id,
               "head_kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in self.head_kwargs.items()}}
        with open(os.path.join(path, EM_CONFIG), "w") as f:
            json.dump(cfg, f, indent=1)
        save_file({k: v.detach().contiguous().cpu() for k, v in self.head.state_dict().items()},
                  os.path.join(path, EM_WEIGHTS))

    def encode(self, input_ids, attention_mask, **extra):
        """(hidden states as the head wants them, mask of segment a, mask of segment b)."""
        if not (input_ids[:, 0] == self.cls_token_id).all():
            raise ValueError(f"position 0 is not the [CLS]/<s> id ({self.cls_token_id}): the tokenizer added no [CLS]/<s>, "
                             "or the batch is padded on the left")
        o = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                         output_hidden_states=self.head.needs_layers, **extra)
        return (o.hidden_states if self.head.needs_layers else o.last_hidden_state,
                *segment_masks(input_ids, attention_mask, self.special_ids, self.sep_token_id))

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        extra = {} if token_type_ids is None else {"token_type_ids": token_type_ids}
        logits = self.head(*self.encode(input_ids, attention_mask, **extra))
        loss = None
        if labels is not None:
            loss = (F.mse_loss(logits.squeeze(-1).float(), labels.float()) if self.num_labels == 1
                    else F.cross_entropy(logits.float(), labels))
        return DualPoolingOutput(loss=loss, logits=logits, pool_weights=None)

    @torch.no_grad()
    def fit_start(self, input_ids: Sequence[Sequence[int]], labels, pad_id: int, budget: int = 16384, fp16: bool = True):
        """Closed-form start of the head from the train rows: token id lists (framed and truncated as in training) and
        their labels. budget: padded tokens per batch."""
        dev, was_training = self.special_ids.device, self.training
        self.eval()
        order = sorted(range(len(input_ids)), key=lambda i: len(input_ids[i]))
        groups, cur = [], []
        for i in order:
            if cur and len(input_ids[i]) * (len(cur) + 1) > budget:
                groups.append(cur)
                cur = []
            cur.append(i)
        groups.append(cur)

        def batches():
            for g in groups:
                n = max(len(input_ids[i]) for i in g)
                x = torch.full((len(g), n), pad_id, dtype=torch.long)
                for r, i in enumerate(g):
                    x[r, :len(input_ids[i])] = torch.as_tensor(input_ids[i])
                mask = (torch.arange(n)[None] < torch.tensor([len(input_ids[i]) for i in g])[:, None]).long()
                with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and dev.type == "cuda"):
                    enc = self.encode(x.to(dev), mask.to(dev))
                yield (*enc, torch.tensor(g, device=dev))
        y = torch.as_tensor(labels, device=dev, dtype=torch.float if self.num_labels == 1 else torch.long)
        if self.depths:
            base, fits = self.head_kwargs, []
            for d in self.depths:
                self._set_head({**base, **d})
                fits.append((self.head.eval().fit_start(batches, y)["loo_loss"], self.head_kwargs, self.head))
            _, self.head_kwargs, self.head = min(fits, key=lambda x: x[0])
            info = self.head.info
            info["depths"] = {"kept": str(self.depths[[f[2] for f in fits].index(self.head)]),
                              "loo_loss": {str(d): f[0] for d, f in zip(self.depths, fits)}}
        else:
            info = self.head.fit_start(batches, y)
        self.train(was_training)
        return info
