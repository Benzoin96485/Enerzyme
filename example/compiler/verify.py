"""Compare two implementations of one energy recipe on a small CPU batch."""

import argparse

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import load_recipe


def build(spec, optimize):
    settings = dict(
        dim_embedding=spec["channels"],
        num_rbf=spec["num_rbf"],
        cutoff_sr=spec["cutoff"],
        max_Za=94,
        recipe=spec,
        optimize=optimize,
    )
    return build_model("recipe", build_params=settings, verbose=0).double().train()


def evaluate(model):
    # Include both directions, exclude self pairs and use a fresh coordinate leaf.
    i, j = torch.where(~torch.eye(3, dtype=torch.bool))
    batch = dict(
        Ra=torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
                        dtype=torch.float64, requires_grad=True),
        Za=torch.tensor([8, 1, 1]),
        idx_i=i,
        idx_j=j,
        batch_seg=torch.zeros(3, dtype=torch.long),
        N=[3],
    )
    torch.random.default_generator.manual_seed(17)  # Same dropout mask for both passes.
    out = model(batch)
    loss = out["E"].square().mean() + out["Fa"].square().mean()
    loss.backward()
    gradients = {key: p.grad for key, p in model.named_parameters() if p.grad is not None}
    return out["E"].detach(), out["Fa"].detach(), gradients


def verify(path):
    spec = load_recipe(path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        reference = build(spec, False)
        optimized = build(spec, True)
        optimized.load_state_dict(reference.state_dict(), strict=True)
        expected = evaluate(reference)
        actual = evaluate(optimized)
    assert expected[2] and expected[2].keys() == actual[2].keys()
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-8)
    print(f"{path} passed for E, Fa and {len(actual[2])} parameter gradients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="standalone recipes with a default energy stack")
    for path in parser.parse_args().paths:
        verify(path)
