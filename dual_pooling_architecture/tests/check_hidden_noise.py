"""Is it the part of the random start that the training loss cannot see which ruins a wide head? Encoder AND head fine-tuned as usual (lab trainer, dev splits), then the
trained classifier W is split at the span of its own training rows (the features f of the fine-tuned encoder, centred): W f = W P f + W (I - P) f. The training loss does not
depend on the second part, so it is what is left of the random start there. Nothing but training rows is used for P.
    python check_hidden_noise.py [TASK] [HEADS] [RUNS]        e.g. sts V3cold,V3zerob,A 0-2        (GPU, about 1 minute per head and run)
Prints the share of a dev row's squared length outside the span, the spread of both parts on dev rows (classes: of the difference to the mean over the classes) next to that
of the target, and the dev score of the trained head, of W P alone, and of W P_lam with the ridge smoother P_lam = Z'(Z Z' + lam I)^-1 Z: directions in which the training
rows hardly differ are hardly seen by the loss either; lam in units of the mean non-zero eigenvalue."""
import argparse, os, sys, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer, logging; logging.set_verbosity_error()
import lab
task_name, heads, runs = (sys.argv[1:] + ["sts", "V3cold,V3zerob,A", "0-2"][len(sys.argv) - 1:])[:3]
P = os.path.join(ROOT, "eval/models/helabert_small_new"); tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True); encoder0 = AutoModel.from_pretrained(P, add_pooling_layer=False)
a = argparse.Namespace(budget=8192, eval0=False, start_only=False, avg=None, mix=False, test=False, n=0, steps=0, lr=0, refit="", model_name="helabert_small_new", paper=None, epochs=0)
task, batcher, keep, make = lab.Task(task_name, tok, False), lab.Batcher(tok), {}, lab.new_net


def new_net(*x):                                                            # the trainer returns scores only; keep the network it trains
    keep["net"] = make(*x); return keep["net"]


lab.new_net = new_net
centre = lambda z: z if z.shape[1] == 1 else z - z.mean(1, keepdim=True)
spread = lambda z: centre(z).std(0).mean().item()
first, last = (int(x) for x in (runs.split("-") * 2)[:2])
for head in heads.split(","):
    rows = []
    for run in range(first, last + 1):
        rec = lab.train_run(encoder0, encoder0.config.hidden_size, tok, task, head, run, 777, a); net = keep["net"].eval()
        out = [m for m in net.head.modules() if isinstance(m, torch.nn.Linear)][-1]; got = []
        hook = out.register_forward_pre_hook(lambda m, x: got.append(x[0].detach().double()))

        def features(part):
            got.clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for s in range(0, len(part), 32): net(*batcher([task.ids[i] for i in part[s:s + 32]]))
            return torch.cat(got)
        tr, dv = task.split(run); Z, Zd = features(tr), features(dv); hook.remove(); mean = Z.mean(0); Z -= mean; Zd -= mean; W, b = out.weight.detach().double(), out.bias.detach().double(); n, D = Z.shape; y = task.y[dv]
        score = lambda z: 100 * task.score(y, (z + W @ mean + b).float().cpu().numpy())
        w, U = torch.linalg.eigh(Z @ Z.T); ok = w > 1e-9 * w[-1]; w, U = w[ok], U[:, ok]; unit = w.mean().item(); A, B = Zd @ (Z.T @ U), U.T @ (Z @ W.T)
        part = lambda lam: A @ (B / (w + lam * unit)[:, None])
        seen, full = part(0.), Zd @ W.T; hidden = full - seen; share = 1 - (A.square() / w).sum(1).sum().item() / Zd.square().sum().item()
        rows.append([share, spread(hidden), spread(seen), score(full), score(seen)] + [score(part(x)) for x in (.03, .1, .3, 1.)]); torch.cuda.empty_cache()
        print(f"{task_name} {head} run {run}: {n} rows, {D} inputs, outside the span {rows[-1][0]:.3f}; spread of the hidden part {rows[-1][1]:.3f}, of the visible part {rows[-1][2]:.3f}"
              + (f", of the target {np.std(y):.3f}" if task.reg else "") + f"; dev: trained head {rows[-1][3]:.1f} (last step in the trainer {100 * rec['last']:.1f}), visible part alone {rows[-1][4]:.1f}, with the smoother "
              + ", ".join(f"{x:g}: {v:.1f}" for x, v in zip((.03, .1, .3, 1.), rows[-1][5:])), flush=True)
    print(f"{task_name} {head} mean: " + " ".join(f"{x:.3f}" if i < 3 else f"{x:.1f}" for i, x in enumerate(np.mean(rows, 0))), flush=True)
