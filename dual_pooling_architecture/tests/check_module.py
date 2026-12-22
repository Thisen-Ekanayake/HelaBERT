"""EMDualPoolingClassifier with the real small_new encoder on CPU, V3 on three tasks and its ablations on STS (one text for V3cls):
start, one training step, save/reload, masks, regression."""
import sys, os, time, tempfile, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch; torch.set_num_threads(8)
from transformers import AutoTokenizer, logging; logging.set_verbosity_error()
from dual_pooling_em import EM_VARIANTS, EMDualPoolingClassifier, segment_masks
import run_sinhala_glue as G
P = os.path.join(ROOT, "eval/models/helabert_small_new"); tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
for task, head in [(t, "V3") for t in ("sts", "old", "nhp")] + [("sts", h) for h in EM_VARIANTS if h != "V3"] + [("old", "V3cls")]:
    t0 = time.time(); df = getattr(G, f"data_{task}")()[0].iloc[:160]; pair = "text_a" in df
    lab = G.TASK_CFG[task][1]; C = G.TASK_CFG[task][2]
    texts = (df.text_a.astype(str).tolist(), df.text_b.astype(str).tolist()) if pair else (df.text.astype(str).tolist(),)
    ids = tok(*texts, truncation=True, max_length=96)["input_ids"]; y = [lab.index(v) if lab else v for v in df.labels]
    torch.manual_seed(0); m = EMDualPoolingClassifier.from_pretrained(P, num_labels=C, pair=pair, tokenizer=tok, **EM_VARIANTS[head]); m.train()
    info = m.fit_start(ids[:128], y[:128], tok.pad_token_id, fp16=False); assert m.training
    kept = info.get("depths")
    if kept:                                                                # the choice: lowest loss, same as that head alone
        from dual_pooling_em import DEPTH_SETS
        i = min(range(len(DEPTH_SETS)), key=lambda i: kept["loo_loss"][str(DEPTH_SETS[i])]); assert kept["kept"] == str(DEPTH_SETS[i])
        kw = {**{k: v for k, v in EM_VARIANTS[head].items() if k != "depths"}, **DEPTH_SETS[i]}
        torch.manual_seed(1); one_head = EMDualPoolingClassifier.from_pretrained(P, num_labels=C, pair=pair, tokenizer=tok, **kw).train()
        one_head.fit_start(ids[:128], y[:128], tok.pad_token_id, fp16=False); A, B = m.head.state_dict(), one_head.head.state_dict()
        same_start = A.keys() == B.keys() and all(torch.equal(A[k], B[k]) for k in A)
        assert same_start or head in ("V3cold", "V3rand"), (task, head)
    e = tok.pad({"input_ids": ids[128:144]}, return_tensors="pt"); yb = torch.tensor(y[128:144], dtype=torch.float if C == 1 else torch.long)
    m.eval(); z = m(e["input_ids"], e["attention_mask"]).logits
    one = torch.cat([m(torch.tensor([ids[128 + i]]), torch.ones(1, len(ids[128 + i]), dtype=torch.long)).logits for i in range(16)])
    m.train(); out = m(e["input_ids"], e["attention_mask"], labels=yb); out.loss.backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None]; bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d); r = EMDualPoolingClassifier.from_pretrained(d).eval(); same = (r(e["input_ids"], e["attention_mask"]).logits - z).abs().max().item(); files = sorted(os.listdir(d)); assert r.head_kwargs == m.head_kwargs
    assert not dead and not bad and same == 0 and (one - z).abs().max() < 1e-4 and torch.isfinite(z).all(), (task, head)
    print(f"{task} {head} ({sum(p.numel() for p in m.head.parameters()):,}): start loo {info['loo_loss']:.3f} leverage {info['leverage']:.2f} | padded vs single {(one - z).abs().max():.1e} | no grad {dead}, bad grad {bad} | reload diff {same:.1e} | {len(files)} files | {time.time() - t0:.0f} s" + (f" | kept {kept['kept']}, the same start alone: {same_start}" if kept else ""))
# segment masks for both separator styles
for name, a, b in (("BERT", [2, 11, 12, 3, 13, 14, 15, 3, 0, 0], 3), ("RoBERTa", [2, 11, 12, 3, 3, 13, 14, 15, 3, 0], 3)):
    x = torch.tensor([a]); ma, mb = segment_masks(x, (x != 0).long(), torch.tensor([0, 2, 3]), b); print(name, "a:", x[ma].tolist(), "b:", x[mb].tolist())
