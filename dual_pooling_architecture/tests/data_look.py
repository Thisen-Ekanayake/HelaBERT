import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "eval"))
import importlib.util
spec = importlib.util.spec_from_file_location("r", os.path.join(ROOT, "eval/run_sinhala_glue.py"))
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "eval/models/helabert_small_new"), trust_remote_code=True)
for t, f in (("sa", r.data_sa), ("nhp", r.data_nhp), ("sts", r.data_sts), ("old", r.data_old)):
    tr, te, gold = f()
    print("=====", t, "train", len(tr), "test", len(te), "| labels:", tr["labels"].value_counts().to_dict() if t != "sts" else tr["labels"].describe().round(3).to_dict())
    if t == "old":
        n = np.array([len(x) for x in tok(tr["text"].tolist(), add_special_tokens=False)["input_ids"]])
        print("  tokens: mean %.1f median %d p90 %d p99 %d" % (n.mean(), np.median(n), np.percentile(n, 90), np.percentile(n, 99)))
        print("  ex:", tr["text"].iloc[0][:200], "|", tr["labels"].iloc[0]); continue
    a = np.array([len(x) for x in tok(tr["text_a"].astype(str).tolist(), add_special_tokens=False)["input_ids"]])
    b = np.array([len(x) for x in tok(tr["text_b"].astype(str).tolist(), add_special_tokens=False)["input_ids"]])
    for nme, n in (("a", a), ("b", b), ("a+b", a + b)):
        print("  tokens %-3s: mean %.1f median %d p90 %d p99 %d max %d" % (nme, n.mean(), np.median(n), np.percentile(n, 90), np.percentile(n, 99), n.max()))
    print("  share of a in the joint mean: median %.3f; pairs over 509 tokens: %.3f" % (np.median(a / (a + b)), np.mean(a + b > 509)))
    inb = np.mean([str(x).strip() in str(y) for x, y in zip(tr["text_a"], tr["text_b"])])
    print("  text_a is a substring of text_b: %.3f; duplicate text_b: %.3f; duplicate text_a: %.3f" % (inb, tr["text_b"].duplicated().mean(), tr["text_a"].duplicated().mean()))
    for i in range(2):
        print("  ex a:", str(tr["text_a"].iloc[i])[:160].replace("\n", " "), "\n     b:", str(tr["text_b"].iloc[i])[:200].replace("\n", " "), "\n     y:", tr["labels"].iloc[i])
