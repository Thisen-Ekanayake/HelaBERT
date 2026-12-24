"""choose_start of dual_pooling_em.py against the table of server/implied_penalty.py: the same rho for every task, encoder and recipe (CPU, reads the training labels)."""
import os, sys, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import implied_penalty
from dual_pooling_em import EM_VARIANTS, choose_start
from lab import DATA

y, worst = {}, 0.0
for r in implied_penalty.table():
    t = r["task"]
    if t not in y:
        train = DATA[t]()[0]; s = train["labels"]
        y[t] = "text_a" in train.columns, (s.astype(float).tolist() if r["C"] == 1 else s.astype("category").cat.codes.tolist())
    pair, labels = y[t]
    name, rho = choose_start(labels, r["C"], implied_penalty.H[r["encoder"]], pair, r["eta"], r["epochs"], 16 if r["recipe"].startswith("paper") else 32)
    rho *= max(len(labels), r["D"]) / max(r["n"], r["D"])                                                # the table counts the rows of the recipe
    worst = max(worst, abs(rho / r["rho"] - 1)); assert name in EM_VARIANTS
    print(f"{t:9s} {r['encoder']:5s} {r['recipe']:21s} rho {rho:7.2f} (table {r['rho']:7.2f}) -> {name}")
print(f"largest relative difference {worst:.1e}"); assert worst < .02
