"""How far does similarity alone get on STS? Spearman x100 on the test pairs for simple similarities of the frozen encoder's states: the cosine of
the two mean-pooled sentences, and the mean over the tokens of their best cosine in the other sentence. No training, nothing chosen.

    python dual_pooling_architecture/server/probe_cosine.py [encoder folders]            (CPU, about a minute)"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "eval"), os.path.join(ROOT, "dual_pooling_architecture")]
import run_sinhala_glue as R                                                        # noqa: E402
from dual_pooling_em import _load_encoder, mean_pool, segment_masks                 # noqa: E402

_, texts, y = R.data_sts()
print("| encoder | layer | cosine of the means | mean best cosine of the tokens |\n|---|---|---|---|")
for path in sys.argv[1:] or [os.path.join(ROOT, "eval/models", m) for m in ("helabert_small_new", "helabert_base")]:
    tok, enc = AutoTokenizer.from_pretrained(path, trust_remote_code=True), _load_encoder(path).eval()
    special, score = torch.tensor(sorted(tok.all_special_ids)), {}
    with torch.no_grad():
        for k in range(0, len(y), 64):
            first, second = ([str(t[i]) for t in texts[k:k + 64]] for i in (0, 1))
            x = tok(first, second, truncation=True, max_length=512, padding=True, return_tensors="pt")
            states = enc(input_ids=x["input_ids"], attention_mask=x["attention_mask"], output_hidden_states=True).hidden_states
            ma, mb = segment_masks(x["input_ids"], x["attention_mask"], special, tok.sep_token_id)
            for layer, h in (("embeddings", states[0]), ("last", states[-1])):
                u = F.normalize(h, dim=-1)
                s = (u @ u.transpose(1, 2)).masked_fill(~(ma[:, :, None] & mb[:, None, :]), -1)
                best = ((s.amax(2) * ma).sum(1) / ma.sum(1) + (s.amax(1) * mb).sum(1) / mb.sum(1)) / 2
                score.setdefault(layer, []).append(torch.stack([F.cosine_similarity(mean_pool(h, ma), mean_pool(h, mb)), best]))
    for layer, v in score.items():
        r = [100 * spearmanr(row.numpy(), np.asarray(y, float))[0] for row in torch.cat(v, 1)]
        print(f"| {os.path.basename(path)} | {layer} | {r[0]:.2f} | {r[1]:.2f} |", flush=True)
