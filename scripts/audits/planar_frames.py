"""Check axial absolute values on planar molecules with nonzero pair normals.

Run from Enerzyme or pass a trusted upstream checkout with --upstream.
The pinned historical sources use PyTorch Geometric and torch-scatter.
LEFTNet also needs torch-cluster. Width zero runs the original model.
For the upstream controls only, positive widths transform the middle
projection at the input of the axis MLP without changing the source.
No downloaded code or published weights are required for local runs.
"""

import argparse
from hashlib import sha256
from importlib import util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


LEFTNET = "504bf78899c21e05c772b1acaa9316c377282731"
ALPHANET = "621bc5f38e92e73f3c018f428841af43b778e3c8"


def _load(path, name, digest):
    source = path.read_bytes().replace(b"\r\n", b"\n").strip() + b"\n"
    if sha256(source).hexdigest() != digest:
        raise ValueError(f"Unexpected source at {path}. Use LEFTNet {LEFTNET} or AlphaNet {ALPHANET}.")
    spec = util.spec_from_file_location(name, path)
    module = util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _reference(root, name):
    if name == "leftnet":
        return _load(root / "model.py", "_leftnet_reference",
                     "a4c33d332f42f0a248e133654bd7e7ce2fb9cb9a1ff5ae6724023b6ff4a8baa6")
    package = root / "alphanet" / "models"
    _load(package / "graph.py", "alphanet.models.graph",
          "c107d365b215994de766af2f7cc7fcc9d5fe58701422bb4252b11dc9537c5c55")
    return _load(package / "alphanet.py", "_alphanet_reference",
                 "c876803d2805a0bf38c9ca661e6f49ded623b476931ba7ec09533009388fa39f")


def _model(name, dtype, backend, width, reference):
    if reference is None:
        from enerzyme.diagnostics.harness import with_core_params
        from enerzyme.models.ff import build_model
        from enerzyme.models.presets import default_params

        params, layers = default_params(name)
        params["block_backend"] = backend
        layers = with_core_params(name, layers, dict(projection_smoothing=width))
        return build_model(name, layers, params, verbose=0).to(dtype).eval()
    if name == "leftnet":
        model = reference.LEFTNet(pos_require_grad=True)
    else:
        config = SimpleNamespace(
            dtype="64" if dtype == torch.float64 else "32", eps=1.e-8, num_layers=3, hidden_channels=128,
            a=1., b=0., cutoff=5., readout="sum", main_chi1=24, use_sigmoid=False, output_dim=1,
            compute_forces=True, compute_stress=False, num_radial=96, zbl=False, head=16, chi2=6,
            mp_chi1=24, has_dropout_flag=True, has_norm_before_flag=True, has_norm_after_flag=False,
            hidden_channels_chi=96, reduce_mode="sum")
        model = reference.AlphaNet(config, device=torch.device("cpu"))
    if width:
        def change_projection(_, inputs):
            # Both implementations take abs before calling lin.
            a, b, c = inputs[0].unbind(-1)
            z = (b.clamp_max(width) / width).square()
            patch = width*z*(15.-10.*z+3.*z.square())/8.
            return (torch.stack((a, torch.where(b < width, patch, b), c), dim=-1),)

        model.lin.register_forward_pre_hook(change_projection)
    return model.to(dtype).eval()


def geometry(n, dtype):
    p = torch.tensor([[.02, .03, 0.], [1.25, .17, 0.], [.17, 1.48, 0.],
                      [1.65, 1.26, 0.], [1.89, 2.45, 0.], [-.36, 2.64, 0.]], dtype=dtype)[:n]
    return p, torch.tensor([6, 8, 7, 1, 6, 1])[:n]


def rotations(count, dtype):
    rng = torch.Generator().manual_seed(730)
    for _ in range(count):
        q, r = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double, generator=rng))
        q *= torch.diag(r).sign()
        q[:, 0] *= torch.linalg.det(q).sign()
        yield q.to(dtype)


def evaluator(name, network, reference, p, z):
    batch = torch.zeros_like(z)
    if reference is None:
        from enerzyme.certification import molecular_graph
        graph = molecular_graph(dict(Ra=p, Za=z))
    else:
        j, i = torch.where(~torch.eye(len(p), dtype=torch.bool))
        edges = torch.stack((j, i))

    def evaluate(pos):
        x = pos.detach().clone().requires_grad_()
        if reference is None:
            output = network(dict(graph, Ra=x))
            energy, forces = output["E"], dict(gradient=output["Fa"])
        elif name == "leftnet":
            # The MD17 trainer differentiates w.r.t. the already centered
            # variable and adds the direct head divided by 1000. Report in
            # model units before the common dataset scale.
            centered = x-x.mean(0)
            energy, direct = network(SimpleNamespace(z=z, posc=centered, batch=batch))
            raw, = torch.autograd.grad(energy.sum(), centered)
            forces = dict(gradient=-raw+raw.mean(0), centered=-raw, direct=direct, md17=-raw+direct/1000.)
        else:
            vec = x[j]-x[i]
            data = reference.GraphData(x, batch, z, torch.tensor([len(z)]), edges, vec.norm(dim=1), vec)
            energy, force, _ = network(data, "infer")
            forces = dict(gradient=force)
        return {"E": energy.detach().reshape(()), **{k: f.detach() for k, f in forces.items()}}

    return evaluate


def differences(base, current, rotation=None):
    out = {}
    for key, value in base.items():
        target = value if key == "E" or rotation is None else value @ rotation
        out[key] = float((current[key]-target).norm())
    return out


def probe(args, reference):
    dtype = getattr(torch, args.dtype)
    for seed in args.seeds:
        for n in args.atoms:
            p, z = geometry(n, dtype)
            normal = torch.zeros_like(p)
            normal[0, 2] = 1.
            if args.tilt:
                tilt = next(rotations(1, dtype))
                p, normal = p @ tilt, normal @ tilt
            for width in args.widths:
                torch.manual_seed(seed)
                torch.set_default_dtype(torch.float32)
                model = _model(args.model, dtype, args.backend, width, reference)
                torch.set_default_dtype(dtype)
                run = evaluator(args.model, model, reference, p, z)
                base = run(p)
                away = run(p+.125*normal)
                if width == 0.:
                    initial, outside = base, away
                peaks = dict.fromkeys(base, 0.)
                for q in rotations(args.rotations, dtype):
                    for k, v in differences(base, run(p @ q), q).items():
                        peaks[k] = max(peaks[k], v)
                steps = []
                for h in ((1.e-3, 1.e-5, 1.e-7, 1.e-9) if dtype == torch.float64 else (1.e-3, 1.e-5)):
                    plus, minus = run(p+h*normal), run(p-h*normal)
                    steps.append(dict(h=h, right=float((plus["E"]-base["E"])/h),
                                      left=float((base["E"]-minus["E"])/h),
                                      jump=differences(plus, minus)))
                yield dict(model=args.model, backend="upstream" if reference else args.backend,
                           revision=(LEFTNET if args.model == "leftnet" else ALPHANET) if reference else None,
                           torch=str(torch.__version__), dtype=args.dtype, atoms=n, seed=seed, width=width,
                           tilted=args.tilt, rotations=args.rotations, rotation_seed=730,
                           reference_norms={k: float(v.norm()) for k, v in base.items()},
                           peak=peaks, steps=steps, plane_drift=differences(initial, base),
                           displaced_drift=differences(outside, away))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("leftnet", "alphanet"))
    parser.add_argument("--backend", choices=("native", "recipe"), default="native")
    parser.add_argument("--upstream", type=Path, help="Path to a trusted, pinned source checkout")
    parser.add_argument("--seeds", nargs="+", type=int, default=[105])
    parser.add_argument("--atoms", nargs="+", type=int, choices=(3, 4, 6), default=[4])
    parser.add_argument("--widths", nargs="+", type=float, default=[0., 1.e-4])
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--tilt", action="store_true", help="Use a plane oblique to all Cartesian axes")
    parser.add_argument("--rotations", type=int, default=12)
    args = parser.parse_args()
    if args.rotations < 1 or args.widths[0] != 0. or not all(0 <= w < float("inf") for w in args.widths):
        parser.error("Use positive rotations and nonnegative widths starting with zero.")
    if args.upstream and args.backend != "native":
        parser.error("Use --backend recipe only for Enerzyme.")
    torch.set_num_threads(1)
    reference = _reference(args.upstream, args.model) if args.upstream else None
    for row in probe(args, reference):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
