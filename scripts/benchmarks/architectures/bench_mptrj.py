"""Alternate a pinned EquiformerV3 fixture and the port on identical MPTrj graphs."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from enerzyme.certification.inputs import tensor_digest
from enerzyme.models.mp.precision_identity import numerical_target
from enerzyme.models.mp.recipe.contacts import Pairs
from scripts.audits.contacts import check_crystal_models
from scripts.audits.contacts.check_crystal_releases import _frames
from scripts.audits.contacts.uno_crystal_models import MPTrj, RELEASES, release
from .bench_periodic import _difference


def _graph(atoms, pose, device, dtype):
    x = atoms.positions
    pairs = Pairs(atoms, 6.)
    edge, offsets = pairs.directed(pairs.active(x))
    i, j = edge
    if not len(i) or np.bincount(j).max() > 300:
        raise ValueError("Choose a nonempty graph within the released neighbor cap.")
    # Rotate the entire periodic system. The polar probe also translates the
    # origin to one endpoint so the transverse coordinates can be exactly zero.
    if pose == "rotated":
        q = np.array([[-288, 48, 556], [524, -192, 288], [192, 596, 48]]) / 628
    elif pose == "polar":
        local = (i != j) & (offsets == 0).all(1)
        if not local.any():
            raise ValueError("Polar probe requires a within-cell bond.")
        k = np.where(local, np.linalg.norm(x[i] - x[j], axis=1), np.inf).argmin()
        x = x - x[j[k]]
        y = x[i[k]] / np.linalg.norm(x[i[k]])
        a = np.cross(np.eye(3)[abs(y).argmin()], y)
        a /= np.linalg.norm(a)
        q = np.stack((a, y, np.cross(a, y)), axis=1)
    else:
        q = np.eye(3)
    x = x @ q
    if pose == "polar":
        x[i[k], [0, 2]] = 0.

    def tensor(v, dt=dtype):
        return torch.as_tensor(v, dtype=dt, device=device)

    fields = dict(Ra=tensor(x), Za=tensor(atoms.numbers, torch.long), edge=tensor(edge, torch.long),
                  offsets=tensor(offsets @ q), cell=tensor(atoms.cell.array @ q))
    xyz, (src, dst) = fields["Ra"], fields["edge"]
    v = xyz[src] - xyz[dst] + fields["offsets"]
    d = v.norm(dim=1)
    if not ((d > 0) & (d < 6)).all():
        raise ValueError("A distance is invalid or crossed the cutoff after casting.")
    mask = v[:, 1].abs() / d >= .999999
    poles = (v[:, [0, 2]] == 0).all(1)
    if pose == "rotated" and mask.any():
        raise ValueError("A rotated edge reached the upstream pole mask.")
    info = dict(atoms=len(x), pairs=len(i), masked=int(mask.sum()), self_poles=int((poles & (src == dst)).sum()),
                other_poles=int((poles & (src != dst)).sum()), inputs=tensor_digest(fields.items()))
    return fields, info


def _step(graph, stress):
    x = graph["Ra"].requires_grad_()
    src, dst = graph["edge"]
    self_image = (src == dst)[:, None]
    if stress:
        strain = x.new_zeros(3, 3, requires_grad=True)
        volume = torch.linalg.det(graph["cell"].double()).abs().item()

    def predict(model):
        v = x[src] - x[dst] + graph["offsets"]
        # Fixed-cell self-image coordinate derivatives cancel, but their
        # strain derivatives must survive even on the original crystal axes.
        v = torch.where(self_image, v.detach(), v)
        if stress:
            v = v + v @ ((strain + strain.T) * .5)
        e = model(graph["Za"], graph["edge"], v)
        grads = torch.autograd.grad(e, (x, strain) if stress else (x,))
        output = dict(E=e.detach(), Fa=-grads[0])
        if stress:
            output["stress"] = grads[1] / volume
        return output

    return predict


def _named_step(graph, stress):
    """Keep upstream row order, shifting the target instead of the source."""
    from enerzyme.models.layers.gradient import single_force_output
    from enerzyme.models.mp.stress import energy_forces_stress

    x, z = graph["Ra"], graph["Za"]
    src, dst = graph["edge"]
    batch = dict(Ra=x.detach().requires_grad_(), Za=z, idx_i=src, idx_j=dst, offsets=-graph["offsets"],
                 cell=graph["cell"], pbc=True, batch_seg=torch.zeros_like(z), N=[len(z)])

    def predict(model):
        # Both implementations consume one frozen derivative for each request.
        out = energy_forces_stress(model, batch) if stress else single_force_output(model, dict(batch))
        values = dict(E=out["E"].detach().reshape(()), Fa=out["Fa"].detach())
        if stress:
            # The fixture differentiates the symmetric part of its deformation.
            s = out["stress"].detach()
            values["stress"] = (s + s.T) * .5
        return values

    return predict


def _pair(nets, graph, stress, warmup, repeats, reverse, *, named=False):
    run = _step(graph, stress)
    predict = dict(upstream=run, uno=_named_step(graph, stress) if named else run)
    device = graph["Ra"].device
    times = {k: [] for k in nets}
    peak, examples, checks = {}, {}, []
    for turn in range(-warmup, repeats):
        order = list(nets)
        if (turn % 2) != reverse:
            order.reverse()
        row = {}
        for name in order:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                base = torch.cuda.memory_allocated(device)
            start = perf_counter()
            out = predict[name](nets[name])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = (perf_counter() - start) * 1.e3
            if turn >= 0:
                times[name].append(elapsed)
                if device.type == "cuda":
                    used = (torch.cuda.max_memory_allocated(device) - base) / 2**20
                    peak[name] = max(peak.get(name, 0.), used)
            row[name] = {k: v.cpu() for k, v in out.items()}
            del out
        bad = {f"{name}.{k}": (~torch.isfinite(v)).flatten().nonzero().flatten().tolist()
               for name, values in row.items() for k, v in values.items() if not torch.isfinite(v).all()}
        if bad:
            # Keep the paired failure, suppress timings of both implementations.
            return dict(nonfinite=bad, turn=turn)
        if turn >= 0:
            checks.append(dict(direct=_difference(row["upstream"], row["uno"]),
                               **{k: _difference(examples.setdefault(k, v), v) for k, v in row.items()}))
    # The fixture retains this pose's rotation and inverse until its next
    # set_wigner. The port keeps them local. Account for those live bytes
    # separately, without changing the measured steady-state schedule.
    retained = {}
    if device.type == "cuda":
        rotation = nets["upstream"].so3_rotation
        live = torch.cuda.memory_allocated(device)
        rotation.wigner = rotation.wigner_inv = None
        retained = dict(upstream=(live - torch.cuda.memory_allocated(device)) / 2**20, uno=0.)
    return dict(times_ms=times, incremental_peak_mib=peak, retained_pose_mib=retained, checks=checks,
                first={k: {key: x.tolist() for key, x in v.items()} for k, v in examples.items()},
                ratio=median(times["upstream"]) / median(times["uno"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("trajectory", type=Path, nargs="+")
    parser.add_argument("--frames", type=int, nargs="+", default=[19, 81])
    parser.add_argument("--cells", type=int, nargs="+", default=[1])
    parser.add_argument("--pose", choices=("rotated", "original", "polar"), default="rotated")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--route", choices=("adapter", "native", "recipe"), default="adapter",
                        help="run the audit adapter or a full named model with compile_layers")
    parser.add_argument("--dtype", type=int, choices=(32, 64), default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--reverse", action="store_true", help="time the port first in even sweeps")
    args = parser.parse_args()
    if min(args.cells) <= 0 or args.repeats < 2 or args.repeats % 2 or args.warmup < 1:
        parser.error("Use positive cell counts, a warmup and an even number of timed repeats.")
    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == 32 else torch.float64
    torch.manual_seed(1931)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    ck = release(args.release, "mptrj")
    nets = dict(upstream=check_crystal_models.transformer_reference(ck), uno=MPTrj(ck))
    for net in nets.values():
        net.to(device=device, dtype=dtype).eval().requires_grad_(False)
    weights = {tensor_digest(net.named_parameters()) for net in nets.values()}
    if len(weights) != 1:
        raise ValueError("Learned parameters differ after loading.")
    # The upstream readout adds double-precision species references in either mode.
    refs = ck["elementrefs"]["energy"]
    nets["uno"].references = refs["element_references"] = refs["element_references"].to(device, torch.double)
    del net
    activation = nets["uno"].core_params["attn_activation"]
    if args.route != "adapter":
        nets["uno"] = nets["uno"].named(block_backend=args.route)
    fixture = Path(__file__).resolve().parents[3] / "test/fixtures/equiformer_v3_upstream/COMMIT_SHA"
    meta = dict(checkpoint=RELEASES["mptrj"][1], fixture=fixture.read_text().strip(), parameters=weights.pop(),
                target=numerical_target(device), route=args.route, pose=args.pose, dtype=args.dtype,
                attention_activation=activation, warmup=args.warmup,
                repeats=args.repeats, reverse=args.reverse, threads=torch.get_num_threads())
    if args.route != "adapter":
        meta["named_tensors"] = nets["uno"]._certification_tensors_sha256
    torch.set_default_dtype(dtype)  # The fixture allocates its Wigner tables in the default dtype.
    for source, atoms in _frames(args.trajectory, args.frames):
        for n in args.cells:
            graph, details = _graph(atoms.repeat(n), args.pose, device, dtype)
            for stress in (False, True):
                result = _pair(nets, graph, stress, args.warmup, args.repeats, args.reverse, named=args.route != "adapter")
                print(json.dumps(dict(**meta, **source, **details, cells=n, stress=stress, **result),
                                 allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
