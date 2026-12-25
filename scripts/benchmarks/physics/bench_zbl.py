"""Compare the three short-range repulsion formulas to their pre-fusion paths.

python -m scripts.benchmarks.physics.bench_zbl --device cpu --dtype float64 --output test/fixtures/validation/zbl_cpu.json
python -m scripts.benchmarks.physics.bench_zbl --device cuda --dtype float32 --output test/fixtures/validation/zbl_cuda.json
"""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from ase.units import Bohr, Hartree

from enerzyme.models.layers._zbl import MIN_COMPACT_EDGES, MIN_FUSED_EDGES
from enerzyme.models.layers.covalent import pair_covalent_radius
from enerzyme.models.layers.screened_zbl import ScreenedZBLRepulsionEnergyLayer, StandardZBLRepulsionEnergyLayer
from enerzyme.models.layers.zbl import ZBLRepulsionEnergyLayer
from enerzyme.models.mp.basis.envelope import polynomial_envelope
from enerzyme.models.mp.ops import scatter_sum


def reference(layer, numbers, d, i, j, cutoff=None):
    """Pre-refactor formulas, including edge-wise power and [E,4] screening."""
    if isinstance(layer, ZBLRepulsionEnergyLayer):
        z = numbers.type_as(layer._a1)
        zp = z ** F.softplus(layer._apow)
        a = (zp[i] + zp[j]) * F.softplus(layer._adiv)
        exps = [F.softplus(v) * a for v in (layer._a1, layer._a2, layer._a3, layer._a4)]
        c = [F.softplus(v) for v in (layer._c1, layer._c2, layer._c3, layer._c4)]
        norm = c[0] + c[1] + c[2] + c[3]
        t = [(ci / norm) * torch.exp(-ai * d) for ci, ai in zip(c, exps)]
        f = (t[0] + t[1] + t[2] + t[3]) * cutoff
        if layer.switch_off is not None:
            f = f * layer._switch(d, layer.switch_off, 0.0)
        pair = layer.kehalf * f * (z[i] * z[j]) / d.clamp_min(1e-6)
    else:
        fixed = isinstance(layer, StandardZBLRepulsionEnergyLayer)
        if fixed and (int(numbers.max()) > layer.max_Za or int(numbers.min()) < 1):
            raise ValueError("Invalid species")
        a = layer.a_prefactor if fixed else layer.a_factor
        p = layer.z_exponent if fixed else layer.z_power
        z = numbers.to(dtype=layer.screen_coefs.dtype)
        left, right = z[i], z[j]
        length = a * layer.bohr / (left.pow(p) + right.pow(p))
        reduced = (d / length.clamp_min(1e-8)).unsqueeze(-1)
        phi = (layer.screen_coefs.view(1, -1) * torch.exp(-layer.screen_exponents.view(1, -1) * reduced)).sum(-1)
        radius_sum = pair_covalent_radius(layer.covalent_radii, numbers, i, j, layer.bohr)
        env = polynomial_envelope(d, radius_sum.clamp_min(1e-6), layer.envelope_p)
        pair = 0.5 * layer.bohr * layer.hartree * left * right / d.clamp_min(1e-8) * phi * env
    return scatter_sum(pair, i, numbers.shape[0])


def _case(kind, nodes, device, dtype, repeats, steps):
    torch.manual_seed(245)
    opts = dict(Bohr_in_R=Bohr, Hartree_in_E=Hartree)
    if kind in ("spooky", "so3lr"):
        layer = ZBLRepulsionEnergyLayer(switch_off=1.5 if kind == "so3lr" else None, **opts)
    elif kind == "geodite":
        layer = ScreenedZBLRepulsionEnergyLayer(**opts)
    else:
        layer = StandardZBLRepulsionEnergyLayer(**opts)
    layer.to(device=device, dtype=dtype)
    # Two directions, including duplicate pairs to model periodic images.
    z = torch.tensor([1, 6, 7, 8, 16])[torch.randint(5, (nodes,))].to(device)
    src = torch.arange(nodes).repeat_interleave(24)
    dst = (src + torch.randint(1, nodes, src.shape)) % nodes
    i, j = torch.cat([src, dst]).to(device), torch.cat([dst, src]).to(device)
    d = (torch.rand(src.shape, dtype=dtype) * 4.4 + 0.6).repeat(2).to(device).requires_grad_()
    probe = torch.randn_like(d)
    leaves = (d, *layer.parameters())

    def run(old, order):
        extra = ()
        if isinstance(layer, ZBLRepulsionEnergyLayer):
            extra = (polynomial_envelope(d, 5.0, 5),)
        energy = reference(layer, z, d, i, j, *extra) if old else layer.get_E_zbl_a(z, d, i, j, *extra)
        if order == 0:
            return (energy,)
        force = torch.autograd.grad(energy.sum(), d, create_graph=order == 2)[0]
        if order == 1:
            return (force,)
        return torch.autograd.grad(force, leaves, probe)

    def elapsed(previous, order):
        if device == "cuda":
            start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
        else:
            start = time.perf_counter()
        for _ in range(steps):
            run(previous, order)
        if device == "cuda":
            stop.record()
            stop.synchronize()
            return start.elapsed_time(stop) / steps
        return (time.perf_counter() - start) * 1e3 / steps

    result = dict(layer=kind, nodes=nodes, edges=d.numel())
    result["fused"] = type(run(False, 0)[0].grad_fn).__name__ == "_ZBLBackward"
    for order, name in enumerate(("forward", "forces", "mixed")):
        ref, actual = run(True, order), run(False, order)
        errors = [(float((x - y).detach().abs().max()), float(x.detach().abs().max())) for x, y in zip(ref, actual)]
        scaled_error = max(err / max(1., norm) for err, norm in errors)
        assert scaled_error < (5e-4 if dtype == torch.float32 else 1e-9), (kind, name, errors)
        del ref, actual
        peak = []
        for old in (True, False):
            for _ in range(3):
                run(old, order)
            if device == "cuda":
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                run(old, order)
                peak.append(round((torch.cuda.max_memory_allocated() - base) / 2**20, 3))
        times = ([], [])
        for _ in range(repeats):
            for idx in (0, 1, 1, 0):
                times[idx].append(elapsed(idx == 0, order))
        before, after = map(median, times)
        result[name] = dict(previous_ms=round(before, 5), current_ms=round(after, 5),
                            speedup=round(before / after, 3), max_scaled_error=scaled_error)
        if peak:
            result[name].update(previous_MiB=peak[0], current_MiB=peak[1])
    print(kind, nodes, result["fused"], *[result[m]["speedup"] for m in ("forward", "forces", "mixed")], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, nargs="+", default=[16, 32, 512, 2048])
    parser.add_argument("--layers", nargs="+", choices=("spooky", "so3lr", "geodite", "standard"),
                        default=["spooky", "so3lr", "geodite", "standard"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = "CPU"
    cpu_info = Path("/proc/cpuinfo")
    if args.device == "cuda":
        device = torch.cuda.get_device_name()
    elif cpu_info.is_file():
        for line in cpu_info.read_text().splitlines():
            if line.startswith("model name"):
                device = line.split(":", 1)[1].strip()
                break
    data = dict(device=device, cpu_threads=1, min_compact_edges=MIN_COMPACT_EDGES, min_fused_edges=MIN_FUSED_EDGES,
                pytorch=str(torch.__version__), dtype=args.dtype, seed=245,
                inputs="Paired directed COO, mean degree 48, Z in {1,6,7,8,16}, uniform distances 0.6 to 5 Angstrom",
                models="Default parameters, eV, Angstrom. SpookyNet and SO3LR include an external p=5 envelope.",
                method="Median of ABBA groups after 3 warmups, CUDA events or perf_counter, extra peak allocation MiB",
                derivatives="Cumulative radial gradient then random force VJP into distances and all learnable parameters",
                error="Maximum over outputs of max(abs(new-old))/max(1,max(abs(old)))",
                repeats=args.repeats, steps=args.steps)
    if args.device == "cuda":
        import triton
        data.update(cuda=torch.version.cuda, triton=triton.__version__)
    data["measurements"] = [
        _case(k, n, args.device, getattr(torch, args.dtype), args.repeats, args.steps)
        for n in args.nodes for k in args.layers
    ]
    if args.output:
        args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
