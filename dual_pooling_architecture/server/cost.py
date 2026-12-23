"""What a head costs at inference: parameters, floating point operations and time per batch, next to the encoder alone.

    python dual_pooling_architecture/server/cost.py [--models ...] [--repeat 30]        (random token ids; from the repo's root)

Operations are counted by torch.utils.flop_counter on one batch. Times are medians over repeats in which the heads take turns, so a
machine that gets slower during the measurement slows all of them alike. Lengths are typical of the tasks: OLD about 32 tokens (one text),
STS 2 x 16, NHP 7 + 187, SA 20 + 180."""
import argparse
import os
import statistics
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from dual_pooling_em import EM_VARIANTS, EMDualPoolingHead, segment_masks           # noqa: E402
from dual_pooling_head import _load_encoder                                         # noqa: E402

SHAPES = {"OLD": (32, 0, 2), "STS": (16, 16, 1), "NHP": (7, 187, 2), "SA": (20, 180, 3)}      # tokens of a, tokens of b, outputs
CLS, SEP, PAD = 2, 3, 0


def batch(size, na, nb, vocab, dev):
    x = torch.randint(100, vocab, (size, 1 + na + 1 + (nb + 1 if nb else 0)), device=dev)
    x[:, 0], x[:, 1 + na], x[:, -1] = CLS, SEP, SEP
    return x, torch.ones_like(x)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["eval/models/helabert_small_new", "eval/models/helabert_base"])
    ap.add_argument("--repeat", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    special = torch.tensor([PAD, CLS, SEP], device=dev)
    print(f"batch of {args.batch}, {dev}, 16-bit encoder as in the harness\n")
    print("| encoder | task (tokens) | head | head parameters | GFLOP, encoder | GFLOP, head | ms, encoder | ms, encoder + head | extra |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in args.models:
        enc = _load_encoder(path).to(dev).eval()
        H = enc.config.hidden_size
        for task, (na, nb, C) in SHAPES.items():
            ids, att = batch(args.batch, na, nb, enc.config.vocab_size, dev)
            v3 = EMDualPoolingHead(H, C, pair=nb > 0, **EM_VARIANTS["V3"]).to(dev).eval()
            std = torch.nn.Linear(H, C).to(dev)

            def encoder():
                with torch.autocast(dev, dtype=torch.float16 if dev == "cuda" else torch.bfloat16):
                    return enc(input_ids=ids, attention_mask=att, output_hidden_states=v3.needs_layers)

            def states(o):
                return o.hidden_states if v3.needs_layers else o.last_hidden_state
            heads = {"none": lambda o: None, "standard": lambda o: std(o.last_hidden_state[:, 0].float()),
                     "v3": lambda o: v3(states(o), *segment_masks(ids, att, special, SEP))}
            flops = {}
            for name, head in heads.items():
                with FlopCounterMode(display=False) as fc:
                    head(encoder())
                flops[name] = fc.get_total_flops() / 1e9
            ms = {name: [] for name in heads}
            for r in range(args.repeat + 3):
                for name, head in heads.items():
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    t = time.perf_counter()
                    head(encoder())
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    if r >= 3:                                                      # the first rounds only warm up
                        ms[name].append(1000 * (time.perf_counter() - t))
            med = {k: statistics.median(v) for k, v in ms.items()}
            for name, mod in (("standard", std), ("v3", v3)):
                n = sum(p.numel() for p in mod.parameters())
                print(f"| {os.path.basename(path)} | {task} ({na + nb}) | {name} | {n:,} | {flops['none']:.2f} | {flops[name] - flops['none']:.4f} | "
                      f"{med['none']:.2f} | {med[name]:.2f} | {100 * (med[name] / med['none'] - 1):+.0f}% |", flush=True)
        del enc


if __name__ == "__main__":
    main()
