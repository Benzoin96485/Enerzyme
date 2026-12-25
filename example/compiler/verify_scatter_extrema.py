"""Probe pytorch/pytorch#209400 with PyTorch alone. Run with --device cuda for a GPU."""

import argparse
import json

import torch


def probe(device, reduce, fill, winners):
    sign = 1 if reduce == "amax" else -1
    x = torch.tensor([fill] * winners + [fill - sign], dtype=torch.double, device=device, requires_grad=True)
    index = torch.zeros_like(x, dtype=torch.long)

    def value(src, initial):
        return src.new_full((1,), initial).scatter_reduce(0, index, src, reduce=reduce, include_self=False).sum()

    def grad(initial):
        return torch.autograd.grad(value(x, initial), x)[0].tolist()

    step = 2. ** -20
    # Shift every source together. The slope is one even for a tie.
    finite_difference = ((value(x.detach() + step, fill) - value(x.detach() - step, fill)) / (2 * step)).item()
    return dict(reduce=reduce, fill=fill, src=x.tolist(), raw=grad(fill), control=grad(-sign * torch.inf),
                expected=[1. / winners] * winners + [0.], translation_slope=finite_difference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    device = torch.device(parser.parse_args().device)
    rows = [probe(device, reduce, fill, winners)
            for reduce in ("amax", "amin") for fill in (0., 2.) for winners in (1, 2)]
    print(json.dumps(dict(torch=torch.__version__, git=torch.version.git_version, device=str(device),
                          mismatches=sum(r["raw"] != r["expected"] for r in rows), rows=rows), indent=2))
