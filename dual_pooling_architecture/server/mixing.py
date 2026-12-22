"""The closed-form start and the fine-tuned model mixed into one, for lab.py --mix. Tested on dev and not adopted (dual_pooling_v3.md,
section 5), so neither the module nor the evaluation harness has it. The harness option that existed for a while: 50a1277."""
import torch
import torch.nn.functional as F

from dual_pooling_em import _calibrate

MIX_WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0)                                   # of the fine-tuned model


def calibrated_loss(y, z) -> float:
    """The lowest log loss of a z + b over a >= 0 and one bias per class (for one output: the lowest squared error over a >= 0
    and b, relative to the variance of y). It ranks score matrices by what they know, not by how confident they are."""
    z = torch.as_tensor(z).double().reshape(len(y), -1)
    if z.shape[1] == 1:
        y, z = torch.as_tensor(y).double(), z[:, 0]
        c = ((y - y.mean()) * (z - z.mean())).mean() / (y.std(correction=0) * z.std(correction=0)).clamp(min=1e-12)
        return float(1 - c.clamp(min=0) ** 2)
    y = torch.as_tensor(y).long()
    z = z - z.mean(1, keepdim=True)
    if z.abs().max() > 1e-12:
        loss, _, _ = _calibrate(z / z.std(), y)
    else:                                                                   # constant scores: the class shares
        loss = F.cross_entropy(torch.bincount(y, minlength=z.shape[1]).double().clamp(min=1e-9).log().expand(len(y), -1), y)
    return float(loss)


def interpolate(start, end, a: float):
    """(1 - a) start + a end of two state dicts of the same model; what is not a float comes from end."""
    return {k: torch.lerp(start[k].to(v), v, a) if v.is_floating_point() else v for k, v in end.items()}
