"""Candidate classification heads for the design lab (lab.py). A head maps the encoder's final states (B, n, H) and the
content masks of segment a and segment b (B, n; b is empty for a single text) to logits (B, C).

Baselines, as in dual_pooling_head.py / the harness:
  A  Linear(Dropout(c))                         the standard head of the paper
  P  Linear(Dropout(tanh(W c + b)))             the Hugging Face default head (new pooler, N(0, 0.02) weights)
  B  [CLS]-MLP with F's parameter count
  F  dual pooling v2.1: [c ; LN(p_att) ; LN(p_avg)], both views pooled over the two segments together
"""
import re

import torch
from torch import nn

from dual_pooling_em import EM_VARIANTS, EMDualPoolingHead, mean_pool, ridge_loo
from dual_pooling_em import standardise as _standardise
from dual_pooling_head import VARIANTS, DualPoolingHead


def soft_match(h, m_other, t):
    """g_i = sum_j softmax_j(cos(h_i, h_j) / t) h_j over the other segment (B, n, H), and the best cosine (B, n)."""
    u = nn.functional.normalize(h, dim=-1)
    s = (u @ u.transpose(1, 2)).masked_fill(~m_other[:, None, :], -1e4)
    return (torch.softmax(s / t, -1) * m_other[:, None, :]) @ h, s.amax(-1)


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


class Published(nn.Module):
    """The dual pooling head as published (the paper's *_co_attn.py): additive attention of [CLS] over all later tokens, a mean gated
    by the sigmoid of the same scores, a LayerNorm on each, and an MLP; PyTorch's default initialisation, as there."""
    needs_layers = False

    def __init__(self, H, C, pair, cfg):
        super().__init__()
        p = cfg.hidden_dropout_prob
        self.W_cls, self.W_token = nn.Linear(H, H, bias=False), nn.Linear(H, H, bias=False)
        self.v = nn.Linear(H, 1, bias=False)
        self.norm_cls, self.norm_tokens, self.drop = nn.LayerNorm(H), nn.LayerNorm(H), nn.Dropout(p)
        self.classifier = nn.Sequential(nn.Linear(2 * H, H), nn.GELU(), nn.Dropout(p), nn.Linear(H, C))

    def forward(self, h, ma, mb):
        pos = torch.arange(h.shape[1], device=h.device)[None]
        m = (pos >= 1) & (pos <= ((ma | mb) * pos).amax(1, keepdim=True) + 1)          # every real token after [CLS], [SEP] too
        s = self.v(torch.tanh(self.W_cls(h[:, :1]) + self.W_token(h))).squeeze(-1) / h.shape[-1] ** 0.5
        a, b = torch.softmax(s.masked_fill(~m, -1e4), -1), torch.sigmoid(s) * m
        b = b / (b.sum(-1, keepdim=True) + 1e-9)
        views = [self.norm_cls((a[:, None] @ h)[:, 0]), self.norm_tokens((b[:, None] @ h)[:, 0])]
        return self.classifier(self.drop(torch.cat(views, -1)))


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
    norm    "ln": LayerNorm per block, which rescales every example and so hides how LARGE |h - g| is, i.e. how good the
            best match is; "std": (f - mu) / sd with one mu, sd per feature, measured on the train part before training
    """

    def __init__(self, H, C, pair, cfg, views=("attn", "mean"), relpool=("mean",), pooled=True, t=0.05, layer="last",
                 fuse="mlp", hidden=None, warm=False, cls=True, norm="ln"):
        super().__init__()
        self.std = norm == "std"
        self.views, self.pair, self.t, self.layer, self.warm, self.C = views, pair, t, layer, warm or self.std, C
        self.fit = warm
        self.relpool, self.pooled, self.cls = relpool if pair else (), pooled or not pair, cls
        self.rel_layers = {"last": (-1,), "emb": (0,), "both": (0, -1)}[layer]
        self.needs_layers, self.info = pair and 0 in self.rel_layers, {}
        if "attn" in views:
            self.score = Scorer(H, H // 4)
        n = (2 if pair else 1) * len(views) * self.pooled
        layer_norm = (lambda H: nn.Identity()) if self.std else nn.LayerNorm
        self.norm = nn.ModuleDict({v: layer_norm(H) for v in views}) if self.pooled else None
        self.norm_r = nn.ModuleDict({f"{v}_{k}_{'emb' if l == 0 else 'last'}": layer_norm(H) for l in self.rel_layers
                                     for v in self.relpool for k in ("diff", "prod")})
        D = H * (cls + n + 4 * len(self.relpool) * len(self.rel_layers))
        if self.std:
            self.register_buffer("mu", torch.zeros(D))
            self.register_buffer("sd", torch.ones(D))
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
            f = torch.cat([b.float() for b in blocks], -1)
            if self.std:
                f = (f - self.mu) / self.sd                                     # in fp32: mu can be large next to sd
        return f.to(h.dtype)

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
        if self.std:
            mu, sd = _standardise(X.double())
            self.mu.copy_(mu.squeeze())
            self.sd.copy_(sd.squeeze())
            X = (X - self.mu) / self.sd
        if self.fit:
            W, b, self.info = ridge_loo(X, torch.tensor(y, device=X.device), self.C)
            self.out.weight.copy_(W)
            self.out.bias.copy_(b)

    def report(self):
        return dict(self.info)


DEPTH_SETS = ({"tok": ("last",)}, {"tok": ("emb", 0.5, "last")})


class EM(EMDualPoolingHead):
    """dual_pooling_em.py's head, with the lab's interface. depths="loo" (L_auto; tested, not adopted): the start is fitted
    with every set in DEPTH_SETS and the one with the lowest leave-one-out loss on the train rows is kept."""
    warm = True

    def __init__(self, H, C, pair, cfg, depths=None, **kw):
        self.args, self.sets = (H, C, pair, cfg), DEPTH_SETS if depths == "loo" else depths
        super().__init__(H, C, pair, dropout=cfg.hidden_dropout_prob, **{**kw, **(self.sets[-1] if self.sets else {})})
        self.kw = kw

    def warm_start(self, net, ids, y, batcher, task, budget):
        from lab import groups
        if self.sets:
            fits = []
            for d in self.sets:
                net.head = EM(*self.args, **{**self.kw, **d}).to(self.mu.device)
                net.head.warm_start(net, ids, y, batcher, task, budget)
                fits.append(net.head)
            net.head = min(fits, key=lambda h: h.info["loo_loss"])
            net.head.info["depths"] = {"kept": str(self.sets[fits.index(net.head)]),
                                       "loo_loss": {str(d): h.info["loo_loss"] for d, h in zip(self.sets, fits)}}
            return
        net.eval()
        dev, G = self.mu.device, groups([len(v) for v in ids], budget)

        def batches():
            for g in G:
                x, mask, ma, mb = batcher([ids[i] for i in g])
                with torch.autocast("cuda", dtype=torch.float16):
                    o = net.encoder(input_ids=x, attention_mask=mask, output_hidden_states=self.needs_layers)
                yield o.hidden_states if self.needs_layers else o.last_hidden_state, ma, mb, torch.tensor(g, device=dev)
        self.fit_start(batches, torch.tensor(y, device=dev))

    def report(self):
        return dict(self.info)


ALL = ("a", "b", "diff", "prod")
HEADS = {
    "A": (Old, dict(key="A")), "A0": (Old, dict(key="A0")), "B": (Old, dict(key="B")), "F": (Old, dict(key="F")), "D": (Old, dict(key="D")),
    "P": (Pooler, {}),
    "V1": (Published, {}),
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
    # one mean and scale per feature instead of LayerNorm
    "TS": (Align, dict(fuse="linear", warm=True, norm="std")),
    "TBS": (Align, dict(fuse="linear", warm=True, layer="both", norm="std")),
    "TBS2": (Align, dict(fuse="linear", warm=True, layer="both", norm="std", relpool=("attn", "mean"))),
    "TBS_cold": (Align, dict(fuse="linear", layer="both", norm="std")),
    "TBS_wr": (Align, dict(fuse="resid", warm=True, layer="both", norm="std")),
    # one closed-form EM round: the mean view's class directions set the attention, then the readout is refitted
    "EM": (EM, dict()),
    "EM_tok": (EM, dict(em_rel=False)),                 # attention view on the token states only
    "EM_rel": (EM, dict(em_tok=False)),                 # attention view on the token relations only
    "EM_none": (EM, dict(em_tok=False, em_rel=False)),  # mean views only
    "EM_rand": (EM, dict(rand_q=True)),                 # control: attention with random directions
    "EM_norel": (EM, dict(rel=())),                     # no relation streams
    "EM_last": (EM, dict(rel=("last",))),
    "EM_loo": (EM, dict(sharp="loo")),
    "EM2": (EM, dict(rounds=2)),
    "EM2s": (EM, dict(rounds=2, one_se=True)),
    "EM2h": (EM, dict(rounds=2, one_se=True, honest=True)),         # queries without the row's own label
    # the head is solved and not trained; h: honest queries. (ZL, ZmL, every train row against the head fitted without it: 6cdeb41)
    "Z": (EM, dict(rounds=2, one_se=True, freeze=True)),
    "Zh": (EM, dict(rounds=2, one_se=True, freeze=True, honest=True)),
    "Zm": (EM, dict(one_se=True, freeze=True, em_tok=False, em_rel=False)),                         # mean views only
    # EM2s with token streams at more depths (0 = embeddings, 1 = last layer)
    "L_mid": (EM, dict(rounds=2, one_se=True, tok=(0.5, "last"))),
    "L_emb": (EM, dict(rounds=2, one_se=True, tok=("emb", "last"))),
    "L_auto": (EM, dict(rounds=2, one_se=True, depths="loo")),
    "L_last_rel3": (EM, dict(rounds=2, one_se=True, rel=("emb", 0.5, "last"))),
    "L_emb_mid": (EM, dict(rounds=2, one_se=True, tok=("emb", 0.5, "last"))),
    "L_thirds": (EM, dict(rounds=2, one_se=True, tok=(1 / 3, 2 / 3, "last"))),
    "L_midonly": (EM, dict(rounds=2, one_se=True, tok=(0.5,))),
    "L_rel3": (EM, dict(rounds=2, one_se=True, tok=("emb", 0.5, "last"), rel=("emb", 0.5, "last"))),
    "L_all": (EM, dict(rounds=2, one_se=True, tok=tuple(i / 6 for i in range(6)) + ("last",))),
    "EM_none_s": (EM, dict(em_tok=False, em_rel=False, one_se=True)),
    "EM3_loo": (EM, dict(rounds=3, sharp="loo")),
    "EM_cold": (EM, dict(cold=True)),                   # control: closed-form attention, random classifier
    # trained classifiers that start as the best constant prediction (ablation_plan.md 8.21); Zb = V3zerob
    "Qb": (EM, dict(rounds=2, one_se=True, honest=True, cold="const", freeze="query")),              # solved queries, fixed
    "Qbt": (EM, dict(rounds=2, one_se=True, honest=True, cold="const")),                             # solved queries, trained along
    "Mb": (EM, dict(one_se=True, cold="const", em_tok=False, em_rel=False)),                         # mean views only
    **{k: (EM, v) for k, v in EM_VARIANTS.items()},     # V3 (= Zh) and its ablations, as in the final module
}


START_MOD = re.compile(r"\+([bzs])([\d.]*)")                                          # "+b", "+z", "+s0.1" in a head's name: how its last layer starts


def build_head(name, H, C, pair, cfg):
    """"<head>@<m>" is the same head with m times the learning rate for the head's parameters, "<head>+b" the same head with its last bias set to fit the
    mean target (lab.set_intercept; regression, or any head that starts at zero), "<head>+z" with the weights of its last layer at zero as well, "<head>+s0.1"
    with a tenth of their random start (regression)."""
    key, _, mult = START_MOD.sub("", name).partition("@")
    cls, kw = HEADS[key]
    head = cls(H, C, pair, cfg, **kw)
    if mult:
        head.lr_mult = float(mult)
    return head
