"""Time full ASE calculator calls on an in-memory sequence of geometries."""

from contextlib import redirect_stdout
import json
from os import PathLike
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from .._execution import deterministic_argument


def benchmark_ase(calculator, trajectory, *, rounds=5, replay_edges=None, active_capacity=None):
    """Measure energy and forces from a loaded calculator on consecutive ASE frames.

    Pass an ASE calculator exposing a PyTorch device, and an ASE-readable
    path, Atoms instance or iterable of Atoms. Unreported execution settings
    remain None. Read all frames before timing. Call calculate
    directly on each frame, retaining normal neighbor and model caches
    across calls. The first pass checks the results outside the timed
    rounds. Only its first calculation is timed separately.

    The input calculator will hold the last results. CUDA timing synchronizes
    at round boundaries and resets peak memory statistics for its device.
    The peak includes other allocations in the same process. With replay_edges,
    time capture separately, compare every warmup frame to the original
    calculator and count replay hits and misses only during timed rounds.
    A calculator returned by with_stress() also measures the six ASE
    stress components, including image changes and conversion to eV/Å³.
    """
    import numpy as np
    import torch
    from ase import Atoms
    from ase.io import read
    from ase.io.formats import UnknownFileTypeError

    if active_capacity is not None and replay_edges is None:
        raise ValueError("An active capacity requires replay_edges.")
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Use a positive integer for rounds.")
    if isinstance(trajectory, (str, PathLike)):
        try:
            frames = read(trajectory, index=":")
        except UnknownFileTypeError as exc:
            raise ValueError(f"Cannot recognize the trajectory format for {trajectory}.") from exc
    elif isinstance(trajectory, Atoms):
        frames = [trajectory]
    else:
        frames = list(trajectory)
    if not frames or any(not isinstance(atoms, Atoms) or not len(atoms) for atoms in frames):
        raise ValueError("Provide at least one nonempty ASE structure.")
    if getattr(calculator, "device", None) is None:
        raise ValueError("The calculator must expose its device for synchronized timing.")
    if replay_edges is not None and not callable(getattr(calculator, "with_force_replay", None)):
        raise ValueError("This calculator does not support replay_edges.")
    device = torch.device(calculator.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA calculator.")
    cuda = device.type == "cuda"
    stress = getattr(calculator, "_joint_stress", False)
    properties = ["energy", "forces", "stress"] if stress else ["energy", "forces"]

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    def step(atoms):
        # The ASE property cache could otherwise skip identical geometries.
        calculator.calculate(atoms, properties=properties)

    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    reference = None
    if replay_edges is not None:
        reference = calculator
        start = perf_counter()
        calculator = calculator.with_force_replay(frames[0], edge_capacity=replay_edges, active_capacity=active_capacity)
        sync()
        capture_ms = 1000 * (perf_counter() - start)
        max_dE = max_dF = max_dS = 0.
    start = perf_counter()
    step(frames[0])
    sync()
    first_ms = 1000 * (perf_counter() - start)
    for i, atoms in enumerate(frames):
        if i:
            step(atoms)
        result = calculator.results
        if ("energy" not in result or "forces" not in result or np.size(result["energy"]) != 1
                or np.shape(result["forces"]) != (len(atoms), 3)
                or not np.isfinite(result["energy"]).all() or not np.isfinite(result["forces"]).all()):
            raise ValueError(f"Expected finite energy and one force vector per atom on frame {i}.")
        if stress and (np.shape(result.get("stress")) != (6,) or not np.isfinite(result["stress"]).all()):
            raise ValueError(f"Expected six finite ASE stress components on frame {i}.")
        if reference is not None:
            reference.calculate(atoms, properties=properties)
            de = np.max(np.abs(result["energy"] - reference.results["energy"]))
            df = np.max(np.abs(result["forces"] - reference.results["forces"]))
            if not np.isfinite(de) or not np.isfinite(df):
                raise ValueError(f"Nonfinite comparison on frame {i}.")
            max_dE, max_dF = max(max_dE, float(de)), max(max_dF, float(df))
            if stress:
                ds = np.max(np.abs(result["stress"] - reference.results["stress"]))
                if not np.isfinite(ds):
                    raise ValueError(f"Nonfinite stress comparison on frame {i}.")
                max_dS = max(max_dS, float(ds))
    if reference is not None:
        hits, misses = calculator.force_replay_counts
    times = []
    for _ in range(rounds):
        sync()
        start = perf_counter()
        for atoms in frames:
            step(atoms)
        sync()
        times.append(1000 * (perf_counter() - start) / len(frames))
    dtype = getattr(calculator, "dtype", None)
    if dtype is None:
        dtype = getattr(calculator, "default_dtype", None)
    report = dict(frames=len(frames), dtype=None if dtype is None else str(dtype).removeprefix("torch."),
                  device=str(device), first_frame_ms=first_ms, mean_ms_per_frame_by_round=times,
                  median_ms_per_frame=median(times), warmup_frames=len(frames),
                  neighbor_list=getattr(calculator, "neighbor_list_type", None),
                  cutoff=getattr(calculator, "neighbor_list_cutoff", None),
                  skin=getattr(calculator, "neighbor_list_skin", None),
                  md_edge_limit=getattr(calculator, "md_edge_limit", None),
                  fused_kernels=getattr(calculator, "use_fused_kernels", None))
    if reference is not None:
        end_hits, end_misses = calculator.force_replay_counts
        report.update(replay=dict(edge_capacity=replay_edges, capture_ms=capture_ms,
                                  hits=end_hits - hits, misses=end_misses - misses,
                                  max_abs_energy_eV=max_dE, max_abs_force_eV_per_angstrom=max_dF))
        if stress:
            report["replay"]["max_abs_stress_eV_per_angstrom3"] = max_dS
        if active_capacity is not None:
            report["replay"]["active_capacity"] = active_capacity
    if stress:
        report["properties"] = properties
    if cuda:
        report.update(gpu=torch.cuda.get_device_name(device),
                      peak_allocated_GiB=torch.cuda.max_memory_allocated(device) / 2**30)
    return report


def add_arguments(subparsers):
    parser = subparsers.add_parser("benchmark-ase", help="time a trained ASE calculator on saved geometries",
                                   description=__doc__)
    parser.set_defaults(ase_parser=parser)
    deterministic_argument(parser)
    parser.add_argument("model_dir", help="training output with config.yaml and weights")
    parser.add_argument("trajectory", type=Path, help="ASE-readable file, loaded into memory")
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA device")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--neighbor-list", choices=("full", "full_pairs", "cutoff"), default="full")
    parser.add_argument("--cutoff", type=float, help="positive radius in model units for --neighbor-list cutoff")
    parser.add_argument("--skin", type=float, default=0., help="neighbor list skin in model length units")
    parser.add_argument("--md-edge-limit", type=int, default=0)
    parser.add_argument("--replay-edges", type=int, help="capture a CUDA force step with this candidate capacity")
    parser.add_argument("--active-capacity", type=int, help="pack up to this many short-range edges during replay")
    parser.add_argument("--stress", action="store_true", help="also compute periodic stress with a cutoff neighbor list")
    parser.add_argument("--no-fused-kernels", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    parser.add_argument("--output", type=Path, help="write a new JSON report")


def run(args):
    import yaml

    parser = args.ase_parser
    if args.rounds < 1:
        parser.error("--rounds must be positive.")
    if (args.neighbor_list == "cutoff") != (args.cutoff is not None):
        parser.error("Use --neighbor-list cutoff and --cutoff together.")
    if args.output and args.output.exists():
        parser.error(f"Output already exists at {args.output}")
    try:
        from ..tasks.calculator import get_calculator

        with redirect_stdout(sys.stderr):
            calc = get_calculator(args.model_dir, device=args.device, dtype=args.dtype,
                                  neighbor_list_type=args.neighbor_list, neighbor_list_cutoff=args.cutoff,
                                  neighbor_list_skin=args.skin, use_fused_kernels=not args.no_fused_kernels,
                                  md_edge_limit=args.md_edge_limit)
            if args.stress:
                calc = calc.with_stress()
            result = benchmark_ase(calc, args.trajectory, rounds=args.rounds, replay_edges=args.replay_edges,
                                   active_capacity=args.active_capacity)
        if args.output or args.json:
            text = json.dumps(result, allow_nan=False, indent=2)
            if args.output:
                with args.output.open("x", encoding="utf8") as file:
                    print(text, file=file)
            else:
                print(text)
        else:
            print(f"{result['frames']} frames  {result['device']} {result['dtype']}  "
                  f"first call {result['first_frame_ms']:.4g} ms  "
                  f"median {result['median_ms_per_frame']:.4g} ms/frame over {args.rounds} rounds")
            if "replay" in result:
                r = result["replay"]
                print(f"Capture {r['capture_ms']:.4g} ms  {r['hits']} hits  {r['misses']} misses  "
                      f"max differences {r['max_abs_energy_eV']:.4g} eV  {r['max_abs_force_eV_per_angstrom']:.4g} eV/Å")
            if "peak_allocated_GiB" in result:
                print(f"Process peak  {result['peak_allocated_GiB']:.4g} GiB allocated")
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError, KeyError, ImportError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    return 0
