"""Dual pooling v3: segment-aware dual pooling of tokens and token relations, with a head that is solved, not trained.

Why v1 / v2.1 did not beat the standard head, and what changes here (measurements and proofs: dual_pooling_v3.md):
  1. At the usual learning rate of 2e-5 a classification head hardly learns. Adam moves an entry by at most about the
     learning rate per step, and after a whole run every trained head still has cosine 0.998 or more with its random start
     (0.9998 for the standard head). So it is the encoder that adapts its states to a random readout, and to queries that
     first look in random places. With enough data it gets there, and then all heads tie; with little data it does not.
     Here the attention queries and the classifier are SOLVED in closed form on the pretrained features (train rows only)
     and stay fixed: the steps that leave a small random head where it is would overwrite a solution that is spread over
     many pooled features. Fine-tuning changes the encoder only, which has to add what the features lack.
  2. For a pair of texts, one pooling over both dilutes the short text by its share of the tokens, and no function that
     adds up what each text says alone can tell whether two texts match. Here every segment is pooled separately, and each
     token is compared with its best match in the other segment BEFORE pooling.

Streams X of token vectors, for each segment s (a single text has one segment and only the first kind of stream):
    h_i                                the encoder's last hidden states (`tok` can add other depths; no gain on average)
    r_i = [|x_i - g_i| ; x_i * g_i]    x_i compared with its soft match g_i = sum_j softmax_j(cos(x_i, x_j) / t) x_j in the
                                       other segment; x are the token embeddings ("emb") and the last states ("last")
Two views of every stream, the two limiting cases of where the evidence for a label can sit:
    mean        m = mean_i X_i                                                    spread over many tokens
    attention   a_k = sum_i alpha_ik X_i,  alpha_.k = softmax_i(q_k . (X_i - m))   in one token at an unknown place
f = [c ; every m ; every a], standardised with one mean and scale per feature;  logits = W f + b.

fit_start(): M-step: ridge classifier on [c ; every m]; its class directions delta_k are the first queries.
    E-step: q_k = sharp * delta_k / sd(delta_k . (X_i - m)), so alpha_ik is the posterior that token i carries the evidence.
    M-step: ridge classifier on all of f gives W, b. `rounds` repeats E and M. The exact leave-one-out loss on the train
    rows chooses the ridge penalty and the round, so nothing is tuned by hand and no dev or test row is used.
    `honest`: train row i is read with the queries fitted without row i (exact, no refit). Otherwise its own label would steer
    its attention, its features would look better than those of new texts, and the leave-one-out loss would be too low.
    `freeze`: the head's parameters stop requiring gradients; only the encoder is trained from here on ("query": the queries only).
    `cold`: the classifier is not solved but trained: from its random start (True), from zero ("zero"), or from the best constant
    prediction, weights at zero and the intercept at the mean target or the log class shares ("const").

    tok = AutoTokenizer.from_pretrained(path)
    model = EMDualPoolingClassifier.from_pretrained(path, num_labels=3, pair=True, tokenizer=tok, **EM_VARIANTS["V3"]).cuda()
    model.fit_start(train_token_ids, train_labels, tok.pad_token_id)        # lists of token ids, as the tokenizer returns them
    loss = model(input_ids, attention_mask, labels=labels).loss             # then fine-tune as usual
    model.save_pretrained(folder)                                           # from_pretrained(folder) gives the classifier back
"""
import json
import os
from typing import Callable, Iterable, Optional, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from dual_pooling_head import DualPoolingOutput, _load_encoder, _tokenizer_special_ids, content_mask, marks_second_text
from dual_pooling_head import token_types as types_of

EM_CONFIG, EM_WEIGHTS = "dual_pooling_em.json", "dual_pooling_em.safetensors"
LAYERS = {"emb": 0.0, "last": 1.0}                                          # depth in the encoder; 0.5 is its middle layer
# heads of the evaluation (--head of eval/run_sinhala_glue.py). V3 is frozen since 2026-12-23: ablation_plan.md, 8.11.
V3 = dict(rounds=2, one_se=True, honest=True, freeze=True)
EM_VARIANTS = {
    "V3": V3,                                                               # the full head
    "V3mean": dict(V3, em_tok=False, em_rel=False),                         # mean views only: what the attention adds
    "V3att": dict(V3, means=False),                                         # attention views only: the means just give the first queries
    "V3rand": dict(V3, rand_q=True, rounds=1),                              # attention in random directions
    "V3norel": dict(V3, rel=()),                                            # no token relations
    "V3deep": dict(V3, tok=("emb", 0.5, "last")),                           # token states of embeddings, middle and last layer
    "V3cls": dict(V3, tok=(), rel=()),                                      # the standard head with the closed-form start, frozen
    "V3seen": dict(V3, honest=False),                                       # queries that have seen the row's own label
    "V3train": dict(V3, freeze=False),                                      # the fitted head is trained like any other
    "V3cold": dict(V3, rand_q=True, cold=True, rounds=1, freeze=False),     # the architecture alone: random start, trained
    "V3zero": dict(V3, rand_q=True, cold="zero", rounds=1, freeze=False),   # the same with the classifier starting at zero
    "V3zerob": dict(V3, rand_q=True, cold="const", rounds=1, freeze=False),  # weights at zero, intercept at the best constant prediction
    "V3clsz": dict(V3, tok=(), rel=(), cold="const", rounds=1, freeze=False),  # the standard head started in this way
}


def choose_start(labels, num_labels: int, hidden: int, pair: bool, lr: float, epochs: float, batch_size: int, limit: float = 40.0):
    """Solve the head ("V3") or train it from the best constant prediction ("V3zerob")? Returns the name of the variant and rho, the ridge penalty that a fine-tuning
    recipe implies for a head trained from zero, in units of the mean eigenvalue of its features (dual_pooling_v3.md, Proposition 10). A large rho: training is too
    short to move the head where it has to go, so solve it. lr is the peak rate of a schedule with linear warm-up and decay, hidden the width of the encoder. The limit
    was fixed before the runs that test it; between 5 and 40 the two starts differ by little. Tested on HelaBERT (24 comparisons). It does not see the encoder: with
    XLM-R-base it says "V3zerob" for STS, where "V3" is 8.8 points better. With another encoder than HelaBERT take "V3"."""
    y = torch.as_tensor(labels)
    if num_labels > 1:
        p = torch.bincount(y.long(), minlength=num_labels).double() / len(y)
        sigma = (p * (1 - p)).mean().sqrt().item()
    else:
        sigma = y.double().std(unbiased=False).item()
    D = hidden * (1 + (10 if pair else 1) * (1 + max(num_labels, 2)))        # [CLS] and, per stream, the mean and one view per class
    rho = 2 * num_labels * batch_size ** 0.5 * sigma / (lr * epochs * max(len(y), D))
    return ("V3zerob" if rho < limit else "V3"), rho


# ---------------------------------------------------------------- closed-form classifier

def standardise(X: torch.Tensor, block: int = 4096):
    """Mean and standard deviation of every column, in double precision, block by block."""
    mu, sd = (torch.cat(v) for v in zip(*((x.double().mean(0), x.double().std(0)) for x in X.split(block, 1))))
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
              one_se: bool = False, downdate: bool = False, device=None):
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
    of the lowest (the usual one-standard-error rule): as good as can be told, and with a lower leverage.

    downdate: also return E (n, C) and G (n, D): the weights fitted without row i are exactly W - E_i G_i' (same penalty and
    slope), from (A - z z')^-1 = A^-1 + A^-1 z z' A^-1 / (1 - z' A^-1 z).

    device: solve there and return the results to where X is. If D > n, the features are held there in double precision only
    until their n x n products are known; later they come from X again, 4,096 at a time (6,300 rows of 32,000: 2 GB, not 5)."""
    (n, D), home, away = X.shape, X.device, device is not None
    blocks = [slice(i, min(i + 4096, D)) for i in range(0, D, 4096)]
    if away:
        y, Z = y.to(device), torch.empty(n, D, dtype=torch.double, device=device)
        for c in blocks:
            Z[:, c] = X[:, c].to(device)
    else:
        Z = X.double()                                                      # one copy, standardised in place: D can be 40,000
    T = (F.one_hot(y, C) if C > 1 else y[:, None]).double()
    mu, sd = standardise(Z)
    Z, t0 = Z.sub_(mu).div_(sd) if Z is not X else (Z - mu) / sd, T.mean(0)
    if D <= n:
        e, V = torch.linalg.eigh(Z.T @ Z)
        U = Z @ V / e.clamp(min=1e-9).sqrt()
    else:
        gram, Z = Z @ Z.T, None if away else Z
        e, U = torch.linalg.eigh(gram)
        del gram
    part = lambda c: X[:, c].to(device, torch.double, copy=True).sub_(mu[c]).div_(sd[c]) if Z is None else Z[:, c].contiguous()     # noqa: E731
    keep = e > e.max() * 1e-10
    e, U = e[keep], U[:, keep]
    UT, U2, fits = U.T @ (T - t0), U ** 2, []
    for lam in grid:
        lam = lam * D                                                       # per feature, so the grid is width-free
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
    dual = U @ (UT / (e + lam)[:, None])
    W = (torch.cat([part(c).T @ dual for c in blocks]) if Z is None else Z.T @ dual).T                              # (C, D) on standardised features
    W_raw = a * W / sd
    out = (W_raw.float().to(home), (a * t0 + b - W_raw @ mu).float().to(home),
           {"loo_loss": loss, "lam": lam, "slope": float(a), "leverage": lev})
    if not downdate:
        return out
    f = e / (e + lam)
    E = (T - U @ (f[:, None] * UT) - t0) / (1 - (U2 @ f + 1 / n).clamp(max=1 - 1e-6)[:, None])
    G, Ue = torch.empty(n, D, device=home), U / (e + lam)
    for c in blocks:                                                        # block by block: a double copy of Z can be gigabytes
        G[:, c] = (Ue @ (U.T @ part(c)) * (a / sd[c])).float().to(home)
    return *out, (E.float().to(home), G)


# ---------------------------------------------------------------- pooling

def mean_pool(h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    w = m.unsqueeze(-1).float()
    return (h.float() * w).sum(1) / w.sum(1).clamp(min=1)


def match_both(x: torch.Tensor, y: torch.Tensor, mx: torch.Tensor, my: torch.Tensor, t: float):
    """The soft match of every token in the other segment, for the tokens x (B, n, H) of one segment and y (B, m, H) of the other:
    g_i = sum_j softmax_j(cos(x_i, y_j) / t) y_j (B, n, H), and the same for y (B, m, H)."""
    s = F.normalize(x, dim=-1) @ F.normalize(y, dim=-1).transpose(1, 2)
    to = lambda s, m: torch.softmax(s.masked_fill(~m[:, None], -1e4) / t, -1) * m[:, None]                 # noqa: E731
    return to(s, my) @ y, to(s.transpose(1, 2), mx) @ x


def take(m: torch.Tensor):
    """The positions of the tokens in mask m (B, n), moved to the left: indices (B, k) and their mask, k the longest segment of the batch."""
    k = max(int(m.sum(1).max()), 1)
    idx = m.int().argsort(dim=1, descending=True, stable=True)[:, :k]
    return idx, m.gather(1, idx)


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
                 em_tok: bool = True, em_rel: bool = True, cls: bool = True, rand_q: bool = False, cold=False,
                 one_se: bool = False, honest: bool = False, freeze: bool = False, means: bool = True):
        super().__init__()
        H, C = hidden_size, num_labels
        self.C, self.K, self.t, self.sharp, self.rounds, self.info = C, max(C, 2), t, sharp, rounds, {}
        self.pair, self.cls, self.rand_q, self.cold, self.one_se = pair, cls, rand_q, cold, one_se
        self.honest, self.freeze, self.means = honest and not rand_q, freeze, means
        self.tok, self.rel = ([LAYERS.get(d, d) for d in x] for x in          # depths of the token and relation streams
                              (("last",) * tok if isinstance(tok, bool) else tok, rel if pair else ()))
        self.needs_layers = any(d != 1.0 for d in self.tok + self.rel)
        S = 2 if pair else 1
        self.dims = [H] * (S * len(self.tok)) + [2 * H] * (S * len(self.rel))   # one entry per (stream, segment)
        on = [em_tok] * (S * len(self.tok)) + [em_rel] * (S * len(self.rel))    # which of them get an attention view
        self.query = nn.ParameterDict({str(j): nn.Parameter(torch.zeros(self.K, d))
                                       for j, (d, o) in enumerate(zip(self.dims, on)) if o})
        self.n_cls = H * cls
        self.n_mean = self.n_cls + sum(self.dims)                           # inputs of the first M-step: [c ; every m]
        self.n_plain = self.n_mean if means else self.n_cls                 # inputs of the classifier before the attention views
        D = self.n_plain + self.K * sum(self.dims[int(j)] for j in self.query)
        self.drop, self.out = nn.Dropout(dropout), nn.Linear(D, C)
        self.register_buffer("mu", torch.zeros(D))
        self.register_buffer("sd", torch.ones(D))

    def streams(self, hidden, ma, mb):
        """c and [(X, mask)] in the order of self.dims, in fp32. For a pair, X holds the tokens of its segment only."""
        h = (hidden[-1] if self.needs_layers else hidden).float()
        at = lambda d: h if d == 1.0 else hidden[round(d * (len(hidden) - 1))].float()             # noqa: E731
        if not self.pair:
            return h[:, 0], [(at(d), ma) for d in self.tok]
        (ia, ma), (ib, mb) = take(ma), take(mb)
        cut = lambda x: [x.gather(1, i[..., None].expand(-1, -1, x.shape[-1])) for i in (ia, ib)]            # noqa: E731
        out = [s for d in self.tok for s in zip(cut(at(d)), (ma, mb))]
        for a, b in map(cut, map(at, self.rel)):
            for x, g, m in zip((a, b), match_both(a, b, ma, mb, self.t), (ma, mb)):
                out.append((torch.cat([(x - g).abs(), x * g], -1), m))
        return h[:, 0], out

    def features(self, hidden, ma, mb, attend: bool = True, return_alpha: bool = False, own=None):
        """f before standardisation (B, D); with return_alpha also {stream: alpha (B, K, n)}, for a pair over the tokens of its segment.
        own: {stream: (e, ratio, g)} of the batch's rows, to score the tokens of row i with the query fitted without row i, ratio_i q - e_i g_i."""
        c, st = self.streams(hidden, ma, mb)
        means, alphas = [mean_pool(X, m) for X, m in st], {}
        f = ([c] if self.cls else []) + (means if self.means else [])
        for j in self.query if attend else ():
            (X, m), p = st[int(j)], means[int(j)]
            s = ((X - p[:, None]) @ self.query[j].float().T).transpose(1, 2)                       # (B, K, n)
            if own is not None:
                e, ratio, g = own[j]
                s = ratio[:, :, None] * s - e[:, :, None] * (g @ (X - p[:, None]).transpose(1, 2))
            alphas[j] = torch.softmax(s.masked_fill(~m[:, None], -1e9), -1) * m[:, None]
            f.append((alphas[j] @ X).flatten(1))
        return (torch.cat(f, -1), alphas) if return_alpha else torch.cat(f, -1)

    def forward(self, hidden, ma, mb):
        with torch.autocast("cuda", enabled=False):                         # fp32: a mean can be large next to its sd
            f = (self.features(hidden, ma, mb) - self.mu) / self.sd
        return self.out(self.drop(f))

    @staticmethod
    def unit(q, cov, E=None, G=None):
        """q scaled so that the token scores q . (X_i - m) have standard deviation 1. With the downdate E (n, K), G (n, K or 1, d)
        also what features() needs to use, for row i, the query q_k - E_ik G_ik scaled in the same way: (e, ratio, g)."""
        S = cov[0] / cov[1]
        Sq = q @ S
        var = (Sq * q).sum(-1).clamp(min=1e-20)
        if E is None:
            return q / var.sqrt()[:, None], None
        sd = (var - 2 * E * (G * Sq).sum(-1) + E ** 2 * ((G @ S) * G).sum(-1)).clamp(min=1e-20).sqrt()
        return q / var.sqrt()[:, None], (E / sd, var.sqrt() / sd, G)

    @torch.no_grad()
    def fit_start(self, batches: Callable[[], Iterable], y: torch.Tensor):
        """The closed-form start. batches() goes over the train rows once and yields (hidden, mask_a, mask_b, row
        indices), with the encoder in eval mode; y holds all labels, on the head's device."""
        dev, honest = self.mu.device, self.honest

        def passes(fn, D):
            X = torch.empty(len(y), D, device=dev)
            for hidden, ma, mb, rows in batches():
                X[rows] = fn(hidden, ma, mb, rows)
            return X
        unit, own, best = {}, None, None
        both = lambda M, dim: torch.cat([M, -M], dim) if self.C == 1 else M                             # noqa: E731
        rounds = self.rounds if self.query else 1                           # without attention views there is no E-step
        if self.query:
            cov = [[torch.zeros(d, d, device=dev), 0] for d in self.dims]

            def first(hidden, ma, mb, rows):
                c, st = self.streams(hidden, ma, mb)
                means = [mean_pool(X, m) for X, m in st]
                for j in self.query:                                        # tokens around the mean of their own segment
                    (X, m), p = st[int(j)], means[int(j)]
                    v = (X - p[:, None])[m]
                    cov[int(j)][0] += v.T @ v
                    cov[int(j)][1] += len(v)
                return torch.cat(([c] if self.cls else []) + means, -1)
            W, _, info, *down = ridge_loo(passes(first, self.n_mean), y, self.C, downdate=honest)
            self.info["loo_mean_view"] = info["loo_loss"]
            W = both(W, 0) if self.C == 1 else W - W.mean(0)
            parts = torch.split(W[:, self.n_cls:], self.dims, dim=1)
            if honest:
                E, G = down[0]
                E, G = both(E, 1) if self.C == 1 else E - E.mean(1, keepdim=True), torch.split(G[:, self.n_cls:], self.dims, dim=1)
                own = {}
            for j in self.query:
                q = torch.randn_like(parts[int(j)]) if self.rand_q else parts[int(j)]
                unit[j], o = self.unit(q, cov[int(j)], *((E, G[int(j)][:, None]) if honest else ()))
                if honest:
                    own[j] = o
        for r in range(rounds):
            if r:                                                           # E-step from the last fit's attention views
                Wr, off, unit = both(best[4] / best[3].float(), 0), self.n_plain, {}
                if honest:
                    E, G = best[8]
                    E, G, own = both(E, 1), G.div_(best[3].float()), {}
                    E = E - (E.sum(1, keepdim=True) - E) / (self.K - 1)
                for j in self.query:
                    d = self.dims[int(j)]
                    B = Wr[:, off:off + self.K * d].reshape(self.K, self.K, d)                     # [class, view a_k, dim]
                    mine = B.diagonal(dim1=0, dim2=1).T
                    unit[j], o = self.unit(mine - (B.sum(0) - mine) / (self.K - 1), cov[int(j)],
                                           *((E, G[:, off:off + self.K * d].reshape(-1, self.K, d)) if honest else ()))
                    if honest:
                        own[j] = o
                    off += self.K * d
            for k in ((1.0, 2.0, 4.0) if self.sharp == "loo" and self.query else (self.sharp,)):
                for j in self.query:
                    self.query[j].copy_(k * unit[j])
                X = passes(lambda h, ma, mb, rows: self.features(h, ma, mb, own=None if own is None else {
                    j: (k * e[rows], ratio[rows], g[rows]) for j, (e, ratio, g) in own.items()}), len(self.mu))
                mu, sd = standardise(X)
                X.sub_(mu.float()).div_(sd.float())
                W, b, info, *down = ridge_loo(X, y, self.C, one_se=self.one_se, downdate=honest and r + 1 < rounds)
                self.info[f"loo_round{r + 1}_sharp{k}"] = info["loo_loss"]
                if best is None or info["loo_loss"] < best[0]:
                    best = (info["loo_loss"], k, mu, sd, W, b, dict(info, round=r + 1), unit, *down)
        _, k, mu, sd, W, b, info, unit, *_ = best
        self.mu.copy_(mu)
        self.sd.copy_(sd)
        for j in self.query:
            self.query[j].copy_(k * unit[j])
        if not self.cold:                                                   # cold: the classifier is not solved; it keeps its random start,
            self.out.weight.copy_(W)                                        # or starts at zero, or as the best constant prediction
            self.out.bias.copy_(b)
        elif self.cold in ("zero", "const"):
            self.out.weight.zero_()
            self.out.bias.zero_()
            if self.cold == "const":
                share = y.double().mean() if self.C == 1 else (torch.bincount(y, minlength=self.C) / len(y)).clamp(min=1e-6).log()
                self.out.bias.copy_(share if self.C == 1 else share - share.mean())
        for name, p in self.named_parameters():                             # freeze: from here on only the encoder (and the classifier) is trained
            p.requires_grad_(not (self.freeze is True or self.freeze == "query" and name.startswith("query")))
        self.info.update(info, sharp=k)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return self.info


# ---------------------------------------------------------------- encoder + head

class EMDualPoolingClassifier(nn.Module):
    """A Hugging Face encoder plus EMDualPoolingHead. Cross-entropy loss, or MSE when num_labels == 1. Call fit_start()
    with the train rows before fine-tuning. Same interface as DualPoolingClassifier (dual_pooling_head.py).
    token_types: the encoder expects type 1 for the second text (BERT, ELECTRA). A call without token_type_ids then gets them from the
    ids, so that the head is solved on the same states that it sees in training."""

    def __init__(self, encoder: nn.Module, num_labels: int, pair: bool, special_token_ids: Iterable[int],
                 cls_token_id: int, sep_token_id: int, token_types: bool = False, **head_kwargs):
        super().__init__()
        self.encoder, self.num_labels, self.pair, self.token_types = encoder, num_labels, bool(pair), bool(token_types)
        self.cls_token_id, self.sep_token_id = int(cls_token_id), int(sep_token_id)
        self.register_buffer("special_ids", torch.tensor(sorted({int(i) for i in special_token_ids}), dtype=torch.long),
                             persistent=False)
        head_kwargs.setdefault("dropout", getattr(encoder.config, "hidden_dropout_prob", 0.1))
        self.head_kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in head_kwargs.items()}
        self.head = EMDualPoolingHead(encoder.config.hidden_size, num_labels, self.pair, **self.head_kwargs)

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
                        cfg["cls_token_id"], cfg["sep_token_id"], cfg.get("token_types", False), **cfg["head_kwargs"])
            model.head.load_state_dict(load_file(os.path.join(path, EM_WEIGHTS)))
            return model
        if num_labels is None or pair is None or tokenizer is None:
            raise ValueError("a new head needs num_labels, pair and the tokenizer")
        encoder = _load_encoder(path)
        return cls(encoder, num_labels, pair, _tokenizer_special_ids(tokenizer), tokenizer.cls_token_id,
                   tokenizer.sep_token_id, marks_second_text(encoder, tokenizer), **head_kwargs)

    def save_pretrained(self, path: str, **kwargs):
        """The encoder (config.json and weights) and the head (its settings as JSON, its weights as safetensors)."""
        os.makedirs(path, exist_ok=True)
        self.encoder.save_pretrained(path, **kwargs)
        cfg = {"num_labels": self.num_labels, "pair": self.pair, "special_token_ids": self.special_ids.tolist(),
               "cls_token_id": self.cls_token_id, "sep_token_id": self.sep_token_id, "token_types": self.token_types,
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
        if self.token_types and extra.get("token_type_ids") is None:
            extra["token_type_ids"] = types_of(input_ids, attention_mask, self.sep_token_id)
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
        info = self.head.fit_start(batches, y)
        self.train(was_training)
        return info
