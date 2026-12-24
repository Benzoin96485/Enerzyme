"""Test both conditional mask contracts through complete recipe energy and force paths."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from enerzyme.diagnostics.harness import build, recipe_pipeline
from .ethanol import CONFIG, TRAIN, batch, digest, forward


def check(name, inputs):
    config = {"windowed": "recipes/windowed_attention.yaml", "alphanet": "recipe_alphanet.yaml"}[name]
    layers, params = recipe_pipeline(CONFIG.parent / config)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        model = build("recipe", layers, params).double()
    n, = inputs["N"]
    nodes = torch.randperm(n, generator=torch.Generator().manual_seed(109))
    i, j = inputs["idx_i"], inputs["idx_j"]
    if i.numel() != n*(n-1) or len(torch.unique(i*n+j)) != i.numel() or (i == j).any():
        raise ValueError("Mask probe requires one complete simple directed graph.")
    table = torch.full((n, n), -1, dtype=torch.long)
    table[i, j] = torch.arange(len(i))
    edges = table[nodes[i], nodes[j]]
    rows = nodes if name == "windowed" else edges
    permuted = dict(inputs, Ra=inputs["Ra"][nodes], Za=inputs["Za"][nodes], offsets=inputs["offsets"][edges])
    layers = [layer for layer in model.modules() if isinstance(layer, nn.Dropout) and layer.p]
    masks = []

    def run(data, seed, *, capture=False, replay=False):
        calls = []

        def before(layer, args):
            if capture:
                with torch.random.fork_rng(devices=[]):
                    masks.append(nn.functional.dropout(torch.ones_like(args[0]), p=layer.p))

        def after(layer, args, result):
            index = len(calls)
            calls.append(layer.p)
            if args[0].shape[0] != len(rows):
                raise ValueError("Dropout axis does not match its source domain.")
            if capture and not torch.equal(result, args[0] * masks[index]):
                raise ValueError("Dropout replay did not reproduce the original sample.")
            if replay:
                return args[0] * masks[index][rows]

        handles = []
        if capture or replay:
            for layer in layers:
                handles.extend((layer.register_forward_pre_hook(before), layer.register_forward_hook(after)))
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                out = forward(model, data)
        finally:
            for handle in handles:
                handle.remove()
        if (capture or replay) and (len(calls) != len(masks) or len(masks) != (2 if name == "windowed" else 6)):
            raise ValueError("Unexpected mask count.")
        return out["E"].detach(), out["Fa"].detach()

    def differences(ref, other):
        return dict(E=float((ref[0]-other[0]).abs().max()), Fa=float((ref[1][nodes]-other[1]).norm()))

    model.train()
    ref = run(inputs, 8, capture=True)
    control = run(inputs, 8)
    for a, b in zip(ref, control, strict=True):
        torch.testing.assert_close(a, b, atol=1.e-12, rtol=1.e-12)
    result = dict(recipe=name, masks=len(masks), domain="node" if name == "windowed" else "edge",
                  coupled=differences(ref, run(permuted, 9, replay=True)),
                  same_seed=differences(ref, run(permuted, 8)),
                  different_seed=differences(ref, run(permuted, 9)))
    model.eval()
    result["eval"] = differences(run(inputs, 8), run(permuted, 9))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = torch.load(args.data, weights_only=True, map_location="cpu")
    inputs, _ = batch(data, [TRAIN])
    for name in ("windowed", "alphanet"):
        print(json.dumps(dict(data=digest(args.data), index=int(data["ids"][TRAIN]), **check(name, inputs)),
                         allow_nan=False), flush=True)
