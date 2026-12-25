"""Check the angular response of one regular, nonpolar projection.

Use --upstream in the fairchem ocp2.0 environment. This isolates a
projection, not an assertion about a trained model or the force head.
"""

import argparse
import json
from types import SimpleNamespace

import torch


def probe(project):
    """Compare the executed slope with the same stencil at nearby points."""
    x = torch.tensor([[.23, -.41, .81]], dtype=torch.double, requires_grad=True)
    d = x.new_tensor([[.42, .3, -.07]])
    scale = x.new_tensor([[1.], [-2.], [.5], [1.25]])

    def evaluate(v):
        index, weight = project(v)
        # Add an explicit zero path so a disconnected view has slope zero.
        return index, weight, (weight*scale).sum() + 0*v.sum()

    index, weight, value = evaluate(x)
    gradient, = torch.autograd.grad(value, x)
    result = dict(index=index.flatten().tolist(), weights=weight.flatten().tolist(),
                  executed=float((d*gradient).sum()), differences=[])
    with torch.no_grad():
        for h in (1.e-3, 1.e-4, 1.e-5, 1.e-6):
            i, _, plus = evaluate(x+h*d)
            j, _, minus = evaluate(x-h*d)
            if not (torch.equal(index, i) and torch.equal(index, j)):
                raise ValueError("Control moved outside the reference stencil.")
            result["differences"].append(dict(step=h, slope=float((plus-minus)/(2*h))))
    return result


def reference(method, detached):
    owner = SimpleNamespace(grad_forces=detached, sphere_size_lat=16, sphere_size_long=12)
    edge = torch.zeros(1, dtype=torch.long)
    return probe(lambda v: method(owner, edge, edge, torch.eye(3, dtype=v.dtype)[None], v)[:2])


def native(detached):
    from enerzyme.models.spinconv.geometry import _bilinear, bilinear_sphere_index

    edge = torch.zeros(1, dtype=torch.long)
    op = bilinear_sphere_index if detached else _bilinear
    return probe(lambda v: op(torch.nn.functional.normalize(v), edge, 16, 12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    if args.upstream:
        from ocpmodels.models.spinconv import spinconv

    for detached in (True, False):
        row = reference(spinconv._project2D_init, detached) if args.upstream else native(detached)
        print(json.dumps(dict(upstream=args.upstream, detached=detached, **row), allow_nan=False))


if __name__ == "__main__":
    main()
