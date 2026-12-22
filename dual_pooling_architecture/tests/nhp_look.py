import os
import sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import run_sinhala_glue as R
from sklearn.metrics import f1_score, roc_auc_score
tr, _, _ = R.data_nhp(); y = tr.labels.to_numpy(); print("rows", len(y), "labels", np.bincount(y))
A = [str(a).split() for a in tr.text_a]; B = [str(b).split() for b in tr.text_b]
from collections import Counter
df = Counter(w for b in {" ".join(b) for b in B} for w in set(b.split())); N = len({" ".join(b) for b in B})
idf = lambda w: np.log((N + 1) / (df.get(w, 0) + 1))
def stats(a, b):
    s = set(b); hit = [w in s for w in a]; first = set(b[:40]); w = np.array([idf(x) for x in a])
    pre = [any(x.startswith(w_[:4]) for x in s) for w_ in a]
    return np.mean(hit), np.mean([x in first for x in a]), (w * hit).sum() / max(w.sum(), 1e-9), np.mean(pre), len(a), len(b)
F = np.array([stats(a, b) for a, b in zip(A, B)]); names = ["exact word overlap", "overlap with first 40 words", "idf-weighted overlap", "4-letter prefix overlap", "headline words", "article words"]
for j, n in enumerate(names):
    f = F[:, j]; auc = roc_auc_score(y, f); th = np.quantile(f, np.linspace(.02, .98, 49)); best = max(max(f1_score(y, f > t, average="macro"), f1_score(y, f <= t, average="macro")) for t in th)
    print(f"{n:28s} mean y=1 {f[y==1].mean():7.3f}  y=0 {f[y==0].mean():7.3f}  AUC {auc:.3f}  best single threshold macro F1 {100*best:.1f}")
arts = {}; [arts.setdefault(" ".join(b), []).append(l) for b, l in zip(B, y)]
print("articles", len(arts), "rows per article", Counter(map(len, arts.values())).most_common(5), "label sets", Counter(tuple(sorted(v)) for v in arts.values()).most_common(5))
heads = {}; [heads.setdefault(" ".join(a), []).append(l) for a, l in zip(A, y)]
print("headlines", len(heads), "label sets", Counter(tuple(sorted(v)) for v in heads.values()).most_common(6))
for i in np.where(y == 1)[0][:2].tolist() + np.where(y == 0)[0][:3].tolist(): print(y[i], "|", " ".join(A[i]), "|", " ".join(B[i][:22]))
