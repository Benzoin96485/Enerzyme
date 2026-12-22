"""Reproduce the eSCN scalar head on one l=1 input.

Use --upstream in the fairchem ocp2.0 environment. The derivative here is
with respect to three input coefficients. It is independent of any specific
map from atomic positions to the input coefficients.
"""

import argparse
import json

import torch
from torch import nn


def probe(evaluate, count=32):
    generator = torch.Generator().manual_seed(419)
    x = torch.tensor([[.3, -.2, .92]], dtype=torch.double)
    result = {}
    for i in range(count + 2):
        q = torch.eye(3, dtype=x.dtype)
        if 0 < i <= count:
            q, r = torch.linalg.qr(torch.randn(3, 3, dtype=x.dtype, generator=generator))
            q *= r.diagonal().sign()
            q[:, -1] *= q.det().sign()
        elif i > count:
            q = -q
        v = (x @ q).requires_grad_()
        coefficients = torch.cat((v.new_zeros(1, 1), v), dim=1).unsqueeze(-1)
        energy = evaluate(coefficients).sum()
        gradient, = torch.autograd.grad(energy, v)
        if not i:
            energy0, gradient0 = energy.detach(), gradient
            result.update(energy=float(energy0), gradient_norm=float(gradient0.norm()))
            continue
        action = "inversion" if i > count else "rotation"
        errors = dict(energy=abs(float(energy.detach()-energy0)), gradient=float((gradient @ q.T-gradient0).norm()))
        for field, error in errors.items():
            key = f"{action}_{field}"
            result[key] = max(result.get(key, 0), error)
    return result


def fixed_head(head):
    with torch.no_grad():
        for name, param in head.named_parameters():
            param.fill_(0. if "bias" in name else 1.)
    return head


def reference(head_cls, sample, n):
    from e3nn import o3

    y = o3.spherical_harmonics([0, 1], sample(n), False).double()
    head = fixed_head(head_cls(1, n, nn.SiLU()).double())
    return probe(lambda z: head(torch.einsum("abc,pb->apc", z, y).reshape(-1, 1)))


def native(rule, n):
    from enerzyme.models.mp.equivariant.s2.sample_readout import SphereSampleReadout

    head = fixed_head(SphereSampleReadout(
        {"Ea"}, [], lmax=1, sphere_channels=1, quadrature=rule, num_sphere_samples=n,
    ).double())
    return probe(lambda z: head.get_output(z)["Ea"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    if args.upstream:
        from ocpmodels.models.escn.escn import EnergyBlock
        from ocpmodels.models.scn.sampling import CalcSpherePoints

    torch.set_num_threads(1)
    for n in (12, 50, 110, 128, 146, 256, 512):
        result = reference(EnergyBlock, CalcSpherePoints, n) if args.upstream else native("fibonacci", n)
        print(json.dumps(dict(upstream=args.upstream, rule="fibonacci", count=n, **result), allow_nan=False))
    if not args.upstream:
        for n in (14, 26, 38, 74, 110, 146, 194):
            print(json.dumps(dict(upstream=False, rule="lebedev", count=n, **native("lebedev", n)), allow_nan=False))


if __name__ == "__main__":
    main()
