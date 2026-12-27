"""Compare two implementations of one energy recipe on a small CPU batch."""

import argparse

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import load_recipe
from enerzyme.models.presets.recipe import _standalone_params


def build(spec, optimize, dtype=torch.float64):
    settings = _standalone_params(spec, optimize=optimize)
    return build_model("recipe", build_params=settings, verbose=0).to(dtype).train()


def evaluate(model):
    # Include both directions, exclude self pairs and use a fresh coordinate leaf.
    i, j = torch.where(~torch.eye(3, dtype=torch.bool))
    batch = dict(
        Ra=torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
                        dtype=next(model.parameters()).dtype, requires_grad=True),
        Za=torch.tensor([8, 1, 1]),
        idx_i=i,
        idx_j=j,
        batch_seg=torch.zeros(3, dtype=torch.long),
        N=[3],
    )
    torch.random.default_generator.manual_seed(17)  # Same dropout mask for both passes.
    out = model(batch)

    def gradients(loss, *, retain_graph=False):
        model.zero_grad(set_to_none=True)
        if loss.requires_grad:
            loss.backward(retain_graph=retain_graph)
        grads = {key: p.grad for key, p in model.named_parameters() if p.grad is not None}
        if not torch.isfinite(loss) or not all(torch.isfinite(g).all() for g in grads.values()):
            raise ValueError("Non-finite loss or parameter gradient.")
        return grads

    # An energy bias alone can make the joint loss look differentiable.
    force_loss = out["Fa"].square().mean()
    force_grads = gradients(force_loss, retain_graph=True)
    if not any(g.any() for g in force_grads.values()):
        raise ValueError("No force-loss gradient. Check the force path and use a geometry with active neighbors.")
    joint_grads = gradients(out["E"].square().mean() + force_loss)
    return out["E"].detach(), out["Fa"].detach(), joint_grads, force_grads


def verify(path):
    spec = load_recipe(path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        reference = build(spec, False)
        optimized = build(spec, True)
        optimized.load_state_dict(reference.state_dict(), strict=True)
        expected = evaluate(reference)
        actual = evaluate(optimized)
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-8)
    print(f"{path} passed for E, Fa and parameter gradients "
          f"({len(actual[2])} joint, {len(actual[3])} force only)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="standalone recipes with a default energy stack")
    for path in parser.parse_args().paths:
        verify(path)
