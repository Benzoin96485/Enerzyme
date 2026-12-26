"""EquFlashV2 two-copy test for Enerzyme or an independent SamsungDS/GGNN checkout.

Run with --ggnn /path/to/GGNN for the upstream gate alone. Install its
e3nn and cuequivariance dependencies in that environment. The CPU reference
contraction suffices. No trained checkpoint or GPU extension is needed.
"""

import argparse
import json
from pathlib import Path
import runpy

import torch


def _transform(x, irreps, rotation, *, ir_mul):
    """Use the caller's storage order for each direct sum block."""
    blocks = []
    for sl, (mul, ir) in zip(irreps.slices(), irreps, strict=True):
        d = ir.D_from_matrix(rotation)
        if ir_mul:
            block = d @ x[:, sl].reshape(len(x), ir.dim, mul)
        else:
            block = x[:, sl].reshape(len(x), mul, ir.dim) @ d.T
        blocks.append(block.flatten(1))
    return torch.cat(blocks, dim=1)


@torch.no_grad()
def probe(gate, implementation, target):
    upstream = implementation == "ggnn"
    # Give the two copies identical physical data across packing conventions.
    rng = torch.Generator().manual_seed(73)
    copies = [torch.randn(4, 2, ir.dim, generator=rng, dtype=torch.float64) for _, ir in target[1:]]
    second = [
        torch.randn(x.shape, generator=rng, dtype=x.dtype) for x in copies
    ]
    if upstream:
        packed = [torch.cat((a, b), 1).transpose(1, 2) for a, b in zip(copies, second, strict=True)]
    else:
        packed = copies + second
    width = gate.irreps_in.dim - 2 * target[1:].dim
    prefix = torch.randn(4, width, generator=rng, dtype=torch.float64)
    x = torch.cat([prefix, *(a.flatten(1) for a in packed)], dim=1)
    assert x.shape[1] == gate.irreps_in.dim
    identity = torch.eye(3, dtype=x.dtype)
    axis = x.new_tensor([.29, -.69, .17])
    rotation = torch.linalg.matrix_exp(torch.linalg.cross(axis.expand(3, -1), identity))
    # Read the actual two inputs of the tensor product. The upstream
    # product also emits scalar paths, so whole outputs can differ in size.
    observed = []

    def capture(_, args):
        observed.extend(args[0][1:] if upstream else args[:2])

    handle = gate.tp.register_forward_pre_hook(capture)
    try:
        y = gate(x)
    finally:
        handle.remove()
    left, right = observed

    def flatten(parts):
        return torch.cat([(p.transpose(1, 2) if upstream else p).flatten(1) for p in parts], 1)

    reference = torch.cat((flatten(copies), x.new_ones(len(x), target[0].mul), flatten(second)), 1)
    split_error = (torch.cat((left, right), 1) - reference).abs().max().item()
    angular = y[:, sum(mul for mul, ir in gate.irreps_out if ir.l == 0):]
    if not angular.norm() > 1.e-12:
        raise ValueError("No non-scalar output.")
    for name, q in (("rotation", rotation), ("inversion", -identity)):
        moved = gate(_transform(x, gate.irreps_in, q, ir_mul=upstream))
        expected = _transform(y, gate.irreps_out, q, ir_mul=upstream)
        if not torch.isfinite(moved).all():
            raise ValueError("Nonfinite transformed output.")
        yield dict(implementation=implementation, target=str(target), action=name,
                   input_layout=str(gate.irreps_in), output_layout=str(gate.irreps_out),
                   norm=y.norm().item(), angular_norm=angular.norm().item(), split_max_error=split_error,
                   relative_error=((moved - expected).norm() / y.norm()).item())


def run(ggnn=None):
    from e3nn import o3

    if ggnn is None:
        from enerzyme.models.equflash.interaction_v2 import BiLinearGate

        cases = {"mispacked": {}, "copy_major": {}}
    else:
        source = Path(ggnn) / "GGNN/model/EquFlashV2/nn/nonlinears.py"
        BiLinearGate = runpy.run_path(str(source))["BiLinearGate"]
        cases = {"ggnn": {}}
    for spec in ("2x0e+2x1o", "2x0e+2x1o+2x2e"):
        target = o3.Irreps(spec)
        for key, kwargs in cases.items():
            gate = BiLinearGate(target, **kwargs).double().eval()
            if key == "mispacked":
                # Only the negative control misinterprets a copy-major input.
                gate.copy_major = False
            yield from probe(gate, key, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggnn", type=Path, help="Root of a trusted SamsungDS/GGNN checkout.")
    torch.set_default_dtype(torch.float64)
    for result in run(parser.parse_args().ggnn):
        print(json.dumps(result, allow_nan=False))
