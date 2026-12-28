"""Compare eSCN and Equiformer blocks with the pinned offline parity fixtures.

The common inputs include fixed frames, directed edges, node features and
radial features. A VJP differentiates a projection of the output with
respect to the latter two features. The mixed step differentiates their
squared gradients and the squared output with respect to every parameter.
Use frame zero by default. Times include input copies and collection of
mixed gradients. They do not estimate force-field accuracy or whole-model times.
"""

import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from enerzyme.certification.inputs import tensor_digest
from enerzyme.models.mp import equivariant as angular
from enerzyme.models.mp.precision_identity import numerical_target
from .bench_references import _deltas
from .references import graph, read_frames


NAMES = ("escn", "equiformer_v2", "equiformer_v3")
MODES = ("forward", "vjp", "mixed")


def _pair(name, rot, z, edges, radii, c, ell, m):
    dev = z.device
    common = dict(
        lmax=ell, mmax=m, sphere_channels=c, edge_channels=c, max_Za=94, num_rbf=16, hidden_channels=2 * c
    )
    config = dict(
        attn_hidden_channels=c,
        num_heads=4,
        attn_alpha_channels=8,
        attn_value_channels=c // 4,
        ffn_hidden_channels=c * 2,
        edge_channels_list=[16, c, c],
        use_atom_edge_embedding=True,
        alpha_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
    )
    batch = torch.zeros_like(z)
    if name == "escn":
        from test.helpers.escn_parity_utils import build_layer_pair
        from so3 import SO3_Embedding, SO3_Rotation, CoefficientMapping

        port, ref, _, pg, rg = build_layer_pair(common)
        pg.to(dev, torch.float32)
        rg.to(dev, torch.float32)
        rotations = [[angular.SO3_Rotation(rot, ell)], [SO3_Rotation(rot.clone(), ell)]]
        maps = [k([ell], [m], dev) for k in (angular.CoefficientMapping, CoefficientMapping)]

        def invoke(net, a, d):
            i = int(net is ref)
            v = (SO3_Embedding if i else angular.SO3_Embedding)(0, [ell], c, dev, torch.float32)
            v.set_embedding(a)
            return net(v, z, d, edges, rotations[i], maps[i]).embedding
    elif name == "equiformer_v2":
        from test.helpers.equiformer_v2_parity_utils import build_so3_grids_v2, copy_state_dict
        from enerzyme.models.equiformer_v2.interaction import TransBlockV2
        from eqv2_so3 import SO3_Embedding, SO3_Rotation, CoefficientMappingModule
        from transformer_block import TransBlockV2 as Off

        config.update(
            sphere_channels=c,
            output_channels=c,
            lmax_list=[ell],
            mmax_list=[m],
            max_num_elements=95,
            use_m_share_rad=False,
            attn_activation="scaled_silu",
            use_s2_act_attn=False,
            use_attn_renorm=True,
            ffn_activation="scaled_silu",
            use_gate_act=False,
            use_grid_mlp=False,
            use_sep_s2_act=True,
            norm_type="rms_norm_sh",
        )
        rot_ref = SO3_Rotation(ell).to(dev)
        rot_ref.set_wigner(rot.clone())
        rot_port = angular.SO3_Rotation(rot, ell, apply_rotate_inv_rescale=True)
        pg, rg = build_so3_grids_v2(ell)
        port = TransBlockV2(
            SO3_rotation=[rot_port],
            mappingReduced=angular.CoefficientMapping([ell], [m], dev),
            SO3_grid=pg.to(dev),
            **config,
        )
        ref = Off(
            SO3_rotation=[rot_ref],
            mappingReduced=CoefficientMappingModule([ell], [m]).to(dev),
            SO3_grid=rg.to(dev),
            **config,
        )
        copy_state_dict(port, ref)

        def invoke(net, a, d):
            v = (SO3_Embedding if net is ref else angular.SO3_Embedding)(0, [ell], c, dev, torch.float32)
            v.set_embedding(a)
            v.set_lmax_mmax([ell], [ell])
            return net(v, z, d, edges, batch).embedding
    elif name == "equiformer_v3":
        from enerzyme.models.equiformer_v3.interaction import TransBlockV3
        from eqv3_so3 import SO3Rotation
        from transformer_block import TransBlockV3 as Off

        config.update(
            num_in_channels=c,
            num_out_channels=c,
            lmax=ell,
            mmax=m,
            attn_grid_resolution_list=[2 * ell + 4] * 2,
            ffn_grid_resolution_list=[2 * ell + 4] * 2,
            max_num_elements=95,
            attn_activation="sep-merge_gates2_swiglu",
            ffn_activation="sep-merge_gates2_swiglu",
            use_grid_mlp=True,
            norm_type="merge_layer_norm",
            attn_mask_rate=0.0,
            attn_weights_drop=0.0,
            value_drop=0.0,
            ffn_drop=0.0,
        )
        rot_port = angular.SO3RotationFused(ell, m).to(dev)
        rot_ref = SO3Rotation(ell, m).to(dev)
        rot_port.set_wigner(rot)
        rot_ref.set_wigner(rot.clone())
        port = TransBlockV3(so3_rotation=rot_port, **config)
        ref = Off(so3_rotation=rot_ref, **config)
        with torch.no_grad():
            for k, p in port.named_parameters():
                p.copy_(ref.get_parameter(k))
        src, tgt = z[edges[0]], z[edges[1]]
        envelope = (1 + torch.cos(torch.pi * radii / 5)) * 0.5

        def invoke(net, a, d):
            return net(a, src, tgt, d, edges, envelope, batch)
    else:
        raise ValueError(name)
    pair = {"fixture": ref.float().to(dev).eval(), "port": port.float().to(dev).eval()}
    return pair, invoke


def _inputs(path, frame, device, c, ell):
    with np.load(path, allow_pickle=False) as data:
        z, r, cell = read_frames(data)
    if not 0 <= frame < len(r):
        raise ValueError(f"Frame {frame} is outside {path} with {len(r)} frames.")
    if (z > 94).any():
        raise ValueError("Use atomic numbers from 1 to 94 for these fixtures.")
    g = graph(z, r[frame], cell=cell, cutoff=5.0)
    i, j, a = g["idx_i"], g["idx_j"], g["Ra"].detach()
    dv = a[j] - a[i] + g.get("offsets", 0)
    rho = dv.norm(dim=1, keepdim=True)
    if not len(rho) or rho.min() <= 1.0e-5 or rho.max() > 5.00001:
        raise ValueError("Use a nonempty graph without coincident atoms.")
    frames = angular.init_edge_rot_mat(dv)
    rbf = torch.exp(-2 * (rho - torch.linspace(0.0, 5.0, 16)) ** 2)
    x = torch.randn(len(z), (ell + 1) ** 2, c)
    probe = torch.randn_like(x) / c**0.5
    return tuple(q.to(device) for q in (frames, g["Za"], torch.stack([j, i]), rho, x, rbf, probe))


def _step(net, invoke, x, d, probe, mode):
    with torch.set_grad_enabled(mode != "forward"):
        h = x.detach().clone().requires_grad_(mode != "forward")
        w = d.detach().clone().requires_grad_(mode != "forward")
        y = invoke(net, h, w)
        out = dict(output=y)
        layout = None
        if mode != "forward":
            a, b = torch.autograd.grad(y, (h, w), probe, create_graph=mode == "mixed")
            out.update(nodes=a, radial=b)
            if mode == "mixed":
                params = sorted((k, p) for k, p in net.named_parameters() if p.requires_grad)
                objective = (y.square().sum() + a.square().sum() + b.square().sum()) / len(x)
                grads = torch.autograd.grad(objective, [p for k, p in params], allow_unused=True)
                layout = [(k, None if g is None else g.shape) for (k, _), g in zip(params, grads, strict=True)]
                out["mixed"] = torch.cat([g.detach().flatten() for g in grads if g is not None])
        return {k: v.detach() for k, v in out.items()}, layout


def measure(path, frame, args, name, mode, root):
    """Time both blocks in alternating order. Audit initial, final and repeated results."""
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    c, ell, m = args.channels, args.lmax, args.mmax
    fs = _inputs(path, frame, device, c, ell)
    rot, z, edges, radii, x, rbf, probe = fs
    # Sampling node features and probes consumes a size-dependent number
    # of draws. Keep the learned tensors fixed when scaling the graph.
    torch.manual_seed(args.seed)
    nets, invoke = _pair(name, rot, z, edges, radii, c, ell, m)
    param_ids = {k: tensor_digest(net.named_parameters()) for k, net in nets.items()}
    if len(set(param_ids.values())) != 1:
        ref, port = [dict(net.named_parameters()) for net in nets.values()]
        raise ValueError(
            "parameters differ",
            set(ref) ^ set(port),
            [k for k in ref if k in port and not torch.equal(ref[k], port[k])][:5],
        )
    cuda = device.type == "cuda"
    cfg = dict(
        model=name,
        fixture=(root / "COMMIT_SHA").read_text().strip().splitlines()[-1],
        target=numerical_target(device),
        mode=mode,
        params=param_ids["port"],
        seed=args.seed,
        system=path.stem,
        frame=frame,
        atoms=len(z),
        edges=len(rbf),
        channels=c,
        lmax=ell,
        mmax=m,
        dtype="float32",
        tolerance=args.tolerance,
        repeats=args.repeats,
        warmup=args.warmup,
        inputs=tensor_digest([(str(j), v) for j, v in enumerate(fs)]),
    )
    keys = list(nets)
    times = {k: [] for k in keys}
    peak = {k: [] for k in keys}
    control = {}
    checks = {}
    for j in range(-args.warmup, args.repeats):
        current = {}
        for k in keys if j < 0 or j % 2 == 0 else keys[::-1]:
            if cuda:
                torch.cuda.synchronize()
                start_alloc = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            y, layout = _step(nets[k], invoke, x, rbf, probe, mode)
            if cuda:
                torch.cuda.synchronize()
            ms = (perf_counter() - start) * 1000
            if j >= 0:
                times[k].append(ms)
                if cuda:
                    peak[k].append((torch.cuda.max_memory_allocated() - start_alloc) / 2**20)
            if j in (0, args.repeats - 1):
                current[k] = ({n: v.double().cpu().clone() for n, v in y.items()}, layout)
                if not all(torch.isfinite(t).all() for t in current[k][0].values()):
                    raise ValueError("Nonfinite results")
            del y, layout
        if current:
            checks["initial" if j == 0 else "final"] = _deltas(current["port"], current["fixture"], args.tolerance)
            if j == 0:
                control = current
            else:
                for k in keys:
                    checks["repeat_" + k] = _deltas(current[k], control[k], args.tolerance)
    if any(param_ids[k] != tensor_digest(net.named_parameters()) for k, net in nets.items()):
        raise ValueError("parameter mutation")
    return dict(**cfg, ms=times, peak=peak, checks=checks, speed=median(times["fixture"]) / median(times["port"]))


def main(argv=None):
    from test.helpers.equiformer_fixture import upstream_modules

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, nargs="+")
    p.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--seed", type=int, default=419)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--lmax", type=int, default=2)
    p.add_argument("--mmax", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--tolerance", type=float, default=1e-4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if torch.get_default_dtype() != torch.float32:
        p.error("Run the FP32 fixture comparison with the default dtype torch.float32.")
    if args.frame < 0:
        p.error("Use a nonnegative frame index.")
    if args.channels <= 0 or args.channels % 4 or not 0 <= args.mmax <= args.lmax or args.lmax < 1:
        p.error("Use a positive multiple of four channels and 0 <= mmax <= lmax with lmax >= 1.")
    if args.threads < 1 or args.warmup < 1 or args.repeats < 2 or not 0 < args.tolerance < float("inf"):
        p.error("Use positive threads, warmup and finite tolerance and at least two repeats.")
    torch.set_num_threads(args.threads)
    with args.output.open("x") as fp:
        for name in args.models:
            root = Path(__file__).resolve().parents[3] / "test/fixtures" / (name + "_upstream")
            with upstream_modules(root):
                for path in args.data:
                    for mode in args.modes:
                        r = measure(path, args.frame, args, name, mode, root)
                        print(
                            name,
                            mode,
                            path.stem,
                            round(r["speed"], 3),
                            {k: x["outside"] for k, x in r["checks"]["initial"].items()},
                            flush=True,
                        )
                        print(json.dumps(r, allow_nan=False), file=fp, flush=True)
                        gc.collect()
                        if args.device == "cuda":
                            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
