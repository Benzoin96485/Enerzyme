"""Check the first CPU pullback of e3nn spherical harmonics in a fresh process.

Use a separate invocation for each control. A cached execution plan can
survive a later change of the JIT optimization flag. No model is required.
"""
import argparse
import json

import e3nn
from e3nn import o3
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--disable-jit-optimizations", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dtype = getattr(torch, args.dtype)
    generator = torch.Generator().manual_seed(args.seed)
    irreps = o3.Irreps.spherical_harmonics(3)
    layer = o3.SphericalHarmonics(irreps, normalize=True, normalization="component").to(dtype)
    x = torch.randn((6, 3), generator=generator, dtype=dtype)
    v = torch.randn((6, irreps.dim), generator=generator, dtype=dtype)

    def evaluate():
        u = x.clone().requires_grad_()
        y = layer(u)
        gradient, = torch.autograd.grad(y, u, v)
        return y.detach(), gradient

    def compare(a, b):
        return {key: float((p - q).abs().max())
                for key, p, q in zip(("value", "vjp"), a, b, strict=True)}

    with torch.jit.optimized_execution(not args.disable_jit_optimizations):
        outputs = [evaluate() for _ in range(4)]
    print(json.dumps(dict(
        torch=torch.__version__, e3nn=e3nn.__version__, **vars(args),
        first_vs_second=compare(outputs[0], outputs[1]),
        second_vs_fourth=compare(outputs[1], outputs[3]),
    ), allow_nan=False))


if __name__ == "__main__":
    main()
