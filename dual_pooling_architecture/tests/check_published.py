"""server/lab_heads.py's V1 against the paper's own class: same weights, same logits. Usage: check_published.py <a *_co_attn.py of the paper>"""
import ast, os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("dual_pooling_architecture/server", "dual_pooling_architecture", "eval")]
import torch, torch.nn as nn, torch.nn.functional as F
from transformers.modeling_outputs import SequenceClassifierOutput
from lab_heads import build_head
tree = ast.parse(open(sys.argv[1]).read())                                  # only its two classes: the script trains when run
tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and any("Attention" in x for x in (n.name,))]
ns = dict(torch=torch, nn=nn, F=F, SequenceClassifierOutput=SequenceClassifierOutput); exec(compile(tree, sys.argv[1], "exec"), ns)
Model = [v for k, v in ns.items() if isinstance(v, type) and k.endswith("ModelCoAttention") or k.endswith("CoAttentionModel")][0]
torch.manual_seed(0); B, n, H, C = 6, 20, 384, 5; h = torch.randn(B, n, H); lens = torch.tensor([20, 13, 7, 3, 2, 18])
mask = (torch.arange(n)[None] < lens[:, None]).long(); pos = torch.arange(n)[None]
content = (pos >= 1) & (pos < lens[:, None] - 1)                            # [CLS] content [SEP] padding
enc = lambda input_ids, attention_mask: types.SimpleNamespace(last_hidden_state=h)
class E(nn.Module):
    def forward(self, input_ids, attention_mask): return enc(input_ids, attention_mask)
old = Model(E(), H, C, 0.1).eval(); new = build_head("V1", H, C, False, types.SimpleNamespace(hidden_dropout_prob=0.1)).eval()
sd = {k.replace("co_attn.", ""): v for k, v in old.state_dict().items()}; print(new.load_state_dict(sd, strict=True), f"{sum(p.numel() for p in new.parameters()):,} parameters")
d = (old(None, mask).logits - new(h, content, torch.zeros_like(content))).abs().max().item(); print(f"largest difference of the logits: {d:.1e}"); assert d < 1e-5
