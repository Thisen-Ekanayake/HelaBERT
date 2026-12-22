"""Candidate classification heads for the design lab (lab.py). A head maps the encoder's final states (B, n, H) and the
content masks of segment a and segment b (B, n; b is empty for a single text) to logits (B, C).

Baselines, as in dual_pooling_head.py / the harness:
  A  Linear(Dropout(c))                         the standard head of the paper
  P  Linear(Dropout(tanh(W c + b)))             the Hugging Face default head (new pooler, N(0, 0.02) weights)
  B  [CLS]-MLP with F's parameter count
  F  dual pooling v2.1: [c ; LN(p_att) ; LN(p_avg)], both views pooled over the two segments together
"""
import torch
from torch import nn

from dual_pooling_head import VARIANTS, DualPoolingHead


class Old(nn.Module):
    """A v2.1 variant (A-J) from dual_pooling_head.py."""
    needs_layers = False

    def __init__(self, H, C, pair, cfg, key):
        super().__init__()
        self.head = DualPoolingHead(H, C, dropout=cfg.hidden_dropout_prob, **VARIANTS[key])

    def forward(self, h, ma, mb):
        return self.head(h, ma | mb)[0]


class Pooler(nn.Module):
    """P, the harness's own head: BertForSequenceClassification's pooler (new weights) and classifier."""
    needs_layers = False

    def __init__(self, H, C, pair, cfg):
        super().__init__()
        self.dense, self.out = nn.Linear(H, H), nn.Linear(H, C)
        for m in (self.dense, self.out):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        self.drop = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, h, ma, mb):
        return self.out(self.drop(torch.tanh(self.dense(h[:, 0]))))


def mean_pool(h, m):
    w = m.unsqueeze(-1).float()
    return (h.float() * w).sum(1) / w.sum(1).clamp(min=1)


class Scorer(nn.Module):
    """v2.1's attention score s_i = (w + W_q c)^T tanh(W_k h_i + b), pooled by a softmax inside a given mask."""

    def __init__(self, H, d):
        super().__init__()
        self.key, self.query = nn.Linear(H, d), nn.Linear(H, d, bias=False)
        self.context = nn.Parameter(torch.empty(d).uniform_(-d ** -0.5, d ** -0.5))
        nn.init.zeros_(self.query.weight)

    def forward(self, h, c):
        u = (self.context + self.query(c)).float()
        return (torch.tanh(self.key(h)).float() * u.unsqueeze(1)).sum(-1)

    @staticmethod
    def pool(h, s, m):
        a = torch.softmax(s.masked_fill(~m, torch.finfo(torch.float32).min), -1) * m
        return (a.unsqueeze(-1) * h.float()).sum(1)


class Seg(nn.Module):
    """Segment-aware dual pooling. Each view (attention, mean) pools segment a and segment b separately, under one
    shared LayerNorm per view; relation features compare the two. A single text has one segment and no relation.

    views     which of cls / attn / mean to use
    relation  features per view for a pair: any of a, b, diff (|p_a - p_b|), prod (p_a * p_b)
    fuse      linear, or mlp: Linear -> act -> Dropout -> Linear with `hidden` units
    """
    needs_layers = False

    def __init__(self, H, C, pair, cfg, views=("cls", "attn", "mean"), relation=("a", "b"), fuse="linear",
                 hidden=None, act="tanh", lr_mult=1.0):
        super().__init__()
        self.views, self.pair, self.lr_mult = views, pair, lr_mult
        self.relation = relation if pair else ("a",)
        if "attn" in views:
            self.score = Scorer(H, H // 4)
        self.norm = nn.ModuleDict({v: nn.LayerNorm(H) for v in views if v != "cls"})
        D = H * (("cls" in views) + len(self.relation) * len(self.norm))
        self.drop = nn.Dropout(cfg.hidden_dropout_prob)
        if fuse == "linear":
            self.out = nn.Linear(D, C)
        else:
            k = hidden or H
            self.out = nn.Sequential(nn.Linear(D, k), nn.Tanh() if act == "tanh" else nn.GELU(),
                                     nn.Dropout(cfg.hidden_dropout_prob), nn.Linear(k, C))

    def pooled(self, h, ma, mb):
        """{view: (p_a, p_b or None)}, before the LayerNorms."""
        out = {}
        if "attn" in self.views:
            s = self.score(h, h[:, 0])
            out["attn"] = (Scorer.pool(h, s, ma), Scorer.pool(h, s, mb) if self.pair else None)
        if "mean" in self.views:
            out["mean"] = (mean_pool(h, ma), mean_pool(h, mb) if self.pair else None)
        return out

    def features(self, h, ma, mb):
        blocks = [h[:, 0]] if "cls" in self.views else []
        for v, (pa, pb) in self.pooled(h, ma, mb).items():
            pa = self.norm[v](pa)
            if pb is not None:
                pb = self.norm[v](pb)
            for r in self.relation:
                blocks.append({"a": lambda: pa, "b": lambda: pb, "diff": lambda: (pa - pb).abs(),
                               "prod": lambda: pa * pb}[r]())
        return torch.cat([b.to(h.dtype) for b in blocks], -1)

    def forward(self, h, ma, mb):
        return self.out(self.drop(self.features(h, ma, mb)))


# ---------------------------------------------------------------- closed-form start of a linear classifier

def _standardise(X):
    mu, sd = X.mean(0), X.std(0)
    return mu, torch.where(sd > 1e-6, sd, torch.ones_like(sd))


@torch.no_grad()
def ridge_loo(X, y, C, grid=tuple(10.0 ** (k / 2) for k in range(-4, 11))):
    """Closed-form linear classifier (C >= 2) or regressor (C = 1) on features X (n, D): returns W (C, D), b (C), info.

    Least squares on one-hot targets T (its solution spans the LDA directions) with an L2 penalty lam. The
    leave-one-out scores are exact and need one eigendecomposition: with the hat matrix H(lam), intercept included,
    s_i^loo = (s_i - H_ii t_i) / (1 - H_ii), i.e. the intercept is refitted without row i as well. (With a centring kept
    fixed, the centred rows sum to zero, so for D > n the other rows would give row i's label away.) lam is the one
    with the lowest leave-one-out loss: squared error, or for classes the log loss after a calibration logits =
    a s^loo + b with one slope a > 0 and C biases (a free sign could exploit that a class mean without row i is
    anti-correlated with row i's label). So nothing is tuned by hand, and only the rows given (the train part) are used."""
    X, n = X.double(), len(X)
    T = (torch.nn.functional.one_hot(y, C) if C > 1 else y[:, None]).double()
    mu, sd = _standardise(X)
    Z, t0 = (X - mu) / sd, T.mean(0)
    if Z.shape[1] <= n:
        e, V = torch.linalg.eigh(Z.T @ Z)
        U = Z @ V / e.clamp(min=1e-9).sqrt()
    else:
        e, U = torch.linalg.eigh(Z @ Z.T)
        V = Z.T @ U / e.clamp(min=1e-9).sqrt()
    keep = e > e.max() * 1e-10
    e, U, V = e[keep], U[:, keep], V[:, keep]
    UT, U2, best = U.T @ (T - t0), U ** 2, None
    for lam in grid:
        lam = lam * Z.shape[1]                                              # per feature, so the grid is width-free
        f = e / (e + lam)
        S, h = U @ (f[:, None] * UT) + t0, (U2 @ f + 1 / n).clamp(max=1 - 1e-6)[:, None]
        loo = (S - h * T) / (1 - h)
        if C == 1:
            loss, a, b = ((loo - T) ** 2).mean().item(), 1.0, torch.zeros(1).to(T)
        else:
            loss, a, b = _calibrate(loo, y)
        if best is None or loss < best[0]:
            best = (loss, lam, a, b)
    loss, lam, a, b = best
    W = (V @ ((e.sqrt() / (e + lam))[:, None] * UT)).T                       # (C, D) on standardised features
    W_raw = a * W / sd
    return W_raw.float(), (a * t0 + b - W_raw @ mu).float(), {"loo_loss": loss, "lam": lam, "slope": float(a)}


@torch.enable_grad()
def _calibrate(S, y, steps=100):
    """argmin over (a > 0, b) of the log loss of a S + b, by L-BFGS on (log a, b)."""
    scale = S.std().clamp(min=1e-12)
    S = S / scale
    th = torch.zeros(1 + S.shape[1], dtype=torch.double, device=S.device, requires_grad=True)
    opt = torch.optim.LBFGS([th], max_iter=steps, line_search_fn="strong_wolfe")
    nll = lambda: torch.nn.functional.cross_entropy(th[0].exp() * S + th[1:], y)  # noqa: E731

    def closure():
        opt.zero_grad()
        loss = nll()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return nll().item(), th[0].exp() / scale, th[1:].detach()


class Seg2(Seg):
    """Seg with, on top:
    warm     the linear readout starts at the closed-form ridge solution on the pretrained features (ridge_loo)
    resid    adds V tanh(W f) with V = 0 at the start to the linear readout, so the start is exactly the linear one
    aux      weight of each view's own loss. The logits are then the mean of the views' logits z_v (a product of
             experts), and every view is trained to classify alone as well: loss = L(mean z_v) + aux * mean_v L(z_v)
    """

    def __init__(self, H, C, pair, cfg, warm=False, resid=False, aux=0.0, hidden=None, **kw):
        super().__init__(H, C, pair, cfg, **kw)
        self.C, self.warm, self.aux, self.info = C, warm, aux, {}
        D = self.out.in_features
        self.resid = None
        if resid:
            k = hidden or H
            self.resid = nn.Sequential(nn.Linear(D, k), nn.Tanh(), nn.Dropout(cfg.hidden_dropout_prob), nn.Linear(k, C))
            nn.init.zeros_(self.resid[3].weight)
            nn.init.zeros_(self.resid[3].bias)
        r = len(self.relation)
        self.sizes = ([H] if "cls" in self.views else []) + [r * H] * len(self.norm)

    @torch.no_grad()
    def warm_start(self, net, ids, y, batcher, task, budget):
        from lab import groups
        net.eval()
        X = None
        for g in groups([len(v) for v in ids], budget):
            x, mask, ma, mb = batcher([ids[i] for i in g])
            with torch.autocast("cuda", dtype=torch.float16):
                f = self.features(net.encoder(input_ids=x, attention_mask=mask).last_hidden_state, ma, mb).float()
            if X is None:
                X = torch.empty(len(ids), f.shape[1], device=f.device)
            X[torch.tensor(g, device=f.device)] = f
        yt = torch.tensor(y, device=X.device)
        if self.aux:                                                        # one closed-form expert per view
            Ws, bs, s = [], [], 0
            for d in self.sizes:
                W, b, self.info[f"view{len(Ws)}"] = ridge_loo(X[:, s:s + d], yt, self.C)
                Ws.append(W / len(self.sizes))
                bs.append(b)
                s += d
            W, b = torch.cat(Ws, 1), torch.stack(bs).mean(0)
        else:
            W, b, self.info = ridge_loo(X, yt, self.C)
        self.out.weight.copy_(W)
        self.out.bias.copy_(b)

    def forward(self, h, ma, mb):
        f = self.drop(self.features(h, ma, mb))
        z = self.out(f)
        if self.resid is not None:
            z = z + self.resid(f)
        if not self.aux or not self.training:
            return z
        V, zs, s = len(self.sizes), [], 0
        for d in self.sizes:                                                # expert v: V * its block + shared bias
            zs.append(V * torch.nn.functional.linear(f[:, s:s + d], self.out.weight[:, s:s + d]) + self.out.bias)
            s += d

        def aux(y, task):
            L = 0.0
            for zv in zs:
                L = L + (torch.nn.functional.mse_loss(zv.squeeze(-1).float(), y.float(), reduction="sum") if task.reg
                         else torch.nn.functional.cross_entropy(zv.float(), y, reduction="sum"))
            return self.aux * L / V
        return {"logits": z, "aux": aux}

    def report(self):
        return {k: v for k, v in self.info.items()}


def soft_match(h, m_other, t):
    """g_i = sum_j softmax_j(cos(h_i, h_j) / t) h_j over the other segment (B, n, H), and the best cosine (B, n)."""
    u = nn.functional.normalize(h, dim=-1)
    s = (u @ u.transpose(1, 2)).masked_fill(~m_other[:, None, :], -1e4)
    return torch.softmax(s / t, -1) @ h, s.amax(-1)


class Align(nn.Module):
    """Segment-aware dual pooling that compares tokens before it pools them ("compare, then pool").

    Pair input: every content token i of a segment gets its soft match g_i in the other segment, and the relation
    features r_i = [|h_i - g_i| ; h_i * g_i]. Both poolings then act on tokens AND on their relations, per segment:
        mean:       p_s = mean_i h_i,          q_s = mean_i r_i
        attention:  p_s = sum_i alpha_i h_i,   q_s = sum_i alpha_i r_i
    f = [c ; LN(p) ; LN(q) blocks]. A single text has one segment and no relation: the head is [c ; LN(p_a) per view].

    views   poolings; relpool: which of them also pool the relations; pooled: use the p blocks
    layer   the encoder layer whose states are matched and compared: "last", "emb" (layer 0, lexical), or "both"
    fuse    linear | mlp (tanh, k hidden units) | resid (linear + zero-started tanh layer)
    warm    closed-form start of the linear readout
    """

    def __init__(self, H, C, pair, cfg, views=("attn", "mean"), relpool=("mean",), pooled=True, t=0.05, layer="last",
                 fuse="mlp", hidden=None, warm=False, cls=True):
        super().__init__()
        self.views, self.pair, self.t, self.layer, self.warm, self.C = views, pair, t, layer, warm, C
        self.relpool, self.pooled, self.cls = relpool if pair else (), pooled or not pair, cls
        self.rel_layers = {"last": (-1,), "emb": (0,), "both": (0, -1)}[layer]
        self.needs_layers, self.info = pair and 0 in self.rel_layers, {}
        if "attn" in views:
            self.score = Scorer(H, H // 4)
        n = (2 if pair else 1) * len(views) * self.pooled
        self.norm = nn.ModuleDict({v: nn.LayerNorm(H) for v in views}) if self.pooled else None
        self.norm_r = nn.ModuleDict({f"{v}_{k}_{'emb' if l == 0 else 'last'}": nn.LayerNorm(H) for l in self.rel_layers
                                     for v in self.relpool for k in ("diff", "prod")})
        D = H * (cls + n + 4 * len(self.relpool) * len(self.rel_layers))
        self.drop = nn.Dropout(cfg.hidden_dropout_prob)
        k, self.fuse = hidden or H, fuse
        if fuse in ("linear", "resid"):
            self.out = nn.Linear(D, C)
        if fuse in ("mlp", "resid"):
            self.mlp = nn.Sequential(nn.Linear(D, k), nn.Tanh(), nn.Dropout(cfg.hidden_dropout_prob), nn.Linear(k, C))
            if fuse == "resid":
                nn.init.zeros_(self.mlp[3].weight)
                nn.init.zeros_(self.mlp[3].bias)

    def features(self, hs, ma, mb):
        h = hs[-1] if self.needs_layers else hs
        segs = (ma, mb) if self.pair else (ma,)
        blocks = [h[:, 0]] if self.cls else []
        s = self.score(h, h[:, 0]) if "attn" in self.views else None
        pool = {"attn": lambda x, m: Scorer.pool(x, s, m), "mean": mean_pool}
        with torch.autocast("cuda", enabled=False):
            hf = h.float()
            if self.pooled:
                blocks += [self.norm[v](pool[v](hf, m)) for v in self.views for m in segs]
            for l in self.rel_layers if self.relpool else ():
                x, tag = (hs[0].float(), "emb") if l == 0 else (hf, "last")
                for m, o in ((ma, mb), (mb, ma)):
                    g, _ = soft_match(x, o, self.t)
                    for v in self.relpool:
                        blocks += [self.norm_r[f"{v}_diff_{tag}"](pool[v]((x - g).abs(), m)),
                                   self.norm_r[f"{v}_prod_{tag}"](pool[v](x * g, m))]
        return torch.cat([b.to(h.dtype) for b in blocks], -1)

    def readout(self, f):
        z = self.out(f) if self.fuse != "mlp" else 0
        return z + (self.mlp(f) if self.fuse != "linear" else 0)

    def forward(self, h, ma, mb):
        return self.readout(self.drop(self.features(h, ma, mb)))

    @torch.no_grad()
    def warm_start(self, net, ids, y, batcher, task, budget):
        from lab import groups
        net.eval()
        X = None
        for g in groups([len(v) for v in ids], budget):
            x, mask, ma, mb = batcher([ids[i] for i in g])
            with torch.autocast("cuda", dtype=torch.float16):
                o = net.encoder(input_ids=x, attention_mask=mask, output_hidden_states=self.needs_layers)
                f = self.features(o.hidden_states if self.needs_layers else o.last_hidden_state, ma, mb).float()
            if X is None:
                X = torch.empty(len(ids), f.shape[1], device=f.device)
            X[torch.tensor(g, device=f.device)] = f
        W, b, self.info = ridge_loo(X, torch.tensor(y, device=X.device), self.C)
        self.out.weight.copy_(W)
        self.out.bias.copy_(b)

    def report(self):
        return dict(self.info)


ALL = ("a", "b", "diff", "prod")
HEADS = {
    "A": (Old, dict(key="A")), "B": (Old, dict(key="B")), "F": (Old, dict(key="F")), "D": (Old, dict(key="D")),
    "P": (Pooler, {}),
    # segment-aware, linear classifier
    "S_mean": (Seg, dict(views=("cls", "mean"))),
    "S_dual": (Seg, dict()),
    "S_dual_rel": (Seg, dict(relation=ALL)),
    # the same with a hidden layer (as wide as the encoder, tanh, like P's pooler)
    "S_mean_mlp": (Seg, dict(views=("cls", "mean"), fuse="mlp")),
    "S_dual_mlp": (Seg, dict(fuse="mlp")),
    "S_dual_rel_mlp": (Seg, dict(relation=ALL, fuse="mlp")),
    # closed-form start; residual hidden layer; separately supervised views
    "A_warm": (Seg2, dict(views=("cls",), warm=True)),
    "W": (Seg2, dict(relation=ALL, warm=True)),
    "WR": (Seg2, dict(relation=ALL, warm=True, resid=True)),
    "X": (Seg2, dict(relation=ALL, aux=1.0)),
    "WX": (Seg2, dict(relation=ALL, warm=True, aux=1.0)),
    # compare tokens, then pool: relations pooled by the mean, by both views, on the last layer or on the embeddings
    "T_mlp": (Align, dict()),
    "T2_mlp": (Align, dict(relpool=("attn", "mean"))),
    "T_emb_mlp": (Align, dict(layer="emb")),
    "T_lin": (Align, dict(fuse="linear")),
    "T_warm": (Align, dict(fuse="linear", warm=True)),
    "T_wr": (Align, dict(fuse="resid", warm=True)),
    "TB_warm": (Align, dict(fuse="linear", warm=True, layer="both")),
}


def build_head(name, H, C, pair, cfg):
    cls, kw = HEADS[name]
    return cls(H, C, pair, cfg, **kw)
