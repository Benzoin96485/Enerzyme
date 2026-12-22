"""Separate weight rounding from feature rounding on an affine energy head."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import torch

from enerzyme.models.mp.nn.mlp import DenseLayer
from .backend import environment
from .compare import metrics, ordered_parameters, run_step
from .ethanol import TRAIN, VALIDATION, batch, digest, load
from .validation import predictions, rotations


@contextmanager
def intervention(head, mode):
    """Replace only the terminal affine map. Keep the parameter leaves."""
    if (type(head) is not DenseLayer or head.activation_fn is not None or head._wide_bias
            or head.weight.shape[0] != 1 or head.weight.dtype != torch.float32
            or mode not in ("fp32", "weight", "feature", "values", "amp")):
        raise ValueError("Expected a plain FP32 scalar head and a known intervention.")
    original = head.forward

    def apply(x):
        if mode == "amp":
            with torch.autocast(x.device.type, dtype=torch.float16):
                return original(x)
        if mode == "weight":
            return torch.nn.functional.linear(x, head.weight.half().float(), head.bias)
        if mode == "values":
            # Exactly the same rounded feature values as in "feature",
            # but remove the backward cast from this diagnostic arm.
            return original(x.detach().half().float() + (x-x.detach()))
        return original(x.half().float() if mode == "feature" else x)

    with patch.object(head, "forward", apply):
        yield


def measure(data, model, device, size, count):
    if not 0 < size <= VALIDATION or count < 1:
        raise ValueError("Expected positive sample sizes within the validation split.")
    ids = list(range(TRAIN, TRAIN+size))
    inputs, labels = batch(data, ids, device, torch.float32)
    original, _ = batch(data, ids)
    model.to(device, torch.float32)
    params = ordered_parameters(model, "optimized")
    head = model.post_sequence[0].head
    mask = torch.cat([torch.full((p.numel(),), p is head.weight, device=device) for p in params.values()])
    scale = data["scale"]
    results = {}
    for mode in ("fp32", "values", "feature", "weight", "amp"):
        with intervention(head, mode):
            values = run_step(model.train(), params, inputs, labels, True)
            results[mode] = values
            e, f = predictions(model.eval(), original, scale)
            samples = [predictions(model, original, scale, q) for q in rotations(count)]
            row = dict(mode=mode, training_vs_fp32=metrics(results["fp32"], values, scale),
                       E_max=max(float((a-e).abs().max()) for a, _ in samples),
                       Fa_max=max(float((b-f).flatten(1).norm(dim=1).max()) for _, b in samples))
            if mode == "amp":
                other = results["weight"]
                diff = (values["grad_force_loss"]-other["grad_force_loss"]).double()
                row.update(training_vs_weight=metrics(other, values, scale),
                           training_vs_feature=metrics(results["feature"], values, scale),
                           weight_gradient_gap=float(diff[mask].norm()), other_gradient_gap=float(diff[~mask].norm()))
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, default=VALIDATION)
    parser.add_argument("--rotations", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    data, model = load(args.data, args.checkpoint)
    device = torch.device(args.device)
    for row in measure(data, model, device, args.size, args.rotations):
        row.update(environment=environment(device), rotations=args.rotations, checkpoint=digest(args.checkpoint),
                   indices=data["ids"][TRAIN:TRAIN+args.size].tolist())
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
