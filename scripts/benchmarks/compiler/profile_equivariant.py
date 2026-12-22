"""Measure native equivariant stacks on a fixed molecular graph.

    CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 python -m scripts.benchmarks.compiler.profile_equivariant --out profile.json
    python -m scripts.benchmarks.compiler.profile_equivariant --only e2former_v3 dpa4 --device cpu

CUDA stage percentages describe active device work. A separate warmed run
measures synchronized latency and peak live tensor memory without profiling.
The CPU option only measures latency. Use PyTorch with Kineto activity types
and linked correlation IDs to collect the CUDA breakdown.

The stage names describe measured scopes. SO(2) includes order-wise
convolution blocks, activation_grid includes grid projections and gates,
and aggregation includes scatter outside attention. attention_score includes
explicit query/key stages. Shared projections embedded in another operation
stay with that operation. attention_weights includes softmax reductions
and the Flash softplus gate. Other linear and indexing kernels have their
own groups. Unlinked launches stay in the unassigned remainder.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from enerzyme.diagnostics.harness import build, force_step, make_batch, measure_energy_forces
from enerzyme.diagnostics.profiling import cuda_breakdown, _finite


ROOT = Path(__file__).resolve().parents[3]
MODELS = (
    "escn", "esen", "equiformer_v2", "equiformer_v3", "e2former", "e2former_v2",
    "e2former_v3", "e2former_v3_flash", "e2former_lsr", "dpa4", "tece",
)
CUTOFF = 5.0
SEED = 41
ROTATION = [0.411, -0.237, 0.163]


def molecular_batch(device):
    source = json.loads((ROOT / "test/fixtures/pretrained_doublet.json").read_text())
    # Keep the geometry and avoid exact polar-axis bonds in Euler rotations.
    positions = Rotation.from_rotvec(ROTATION).apply(source["positions"])
    numbers = np.array(source["numbers"])
    batch = make_batch([dict(Ra=positions, Za=numbers, N=len(numbers), Q=-1., S=1.)], torch.float32)
    batch["hoh_o_mask"] = batch["Za"] == 8  # Only oxygen in this fixture belongs to water.
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def measure(arch, batch, repeats):
    from enerzyme.models.presets import default_params

    params, layers = default_params(arch)
    params["cutoff_sr"] = CUTOFF
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = build(arch, layers, params).float()
    digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(value.detach().numpy().tobytes())
    result = {"parameters": sum(p.numel() for p in model.parameters()), "parameter_sha256": digest.hexdigest()}
    device = batch["Ra"].device
    model.to(device)
    for mode, training in (("energy_forces", False), ("force_training", True)):
        ms, peak, outputs = measure_energy_forces(model, batch, training, repeats)
        _finite(model, outputs)
        row = {"median_ms": round(ms, 3), "peak_allocated_mib": round(peak, 2) if peak is not None else None}
        result[mode] = row
        if device.type == "cuda":
            row["cuda"] = cuda_breakdown(model, lambda: force_step(model, batch), device, "stages")
            gc.collect()
        print(arch, mode, row["median_ms"], row["peak_allocated_mib"], file=sys.stderr, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--only", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    batch = molecular_batch(args.device)
    i, j = batch["idx_i"], batch["idx_j"]
    dist = (batch["Ra"][j] - batch["Ra"][i]).norm(dim=-1)
    report = {
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "local_model_changes": bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", "enerzyme/models"], cwd=ROOT
        )),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "cuda": torch.version.cuda if args.device == "cuda" else None,
        "precision": "FP32, highest matmul precision, eager",
        "source": "test/fixtures/pretrained_doublet.json",
        "rotation_vector_rad": ROTATION,
        "charge": -1,
        "spin": 1,
        "atoms": len(batch["Ra"]),
        "candidate_edges": i.numel(),
        "cutoff_angstrom": CUTOFF,
        "inside_cutoff": int((dist < CUTOFF).sum()),
        "seed": SEED,
        "warmup": 3,
        "timing_repeats": args.repeats,
        "timing": "Synchronized median without profiler. Peak allocated tensor memory includes model and batch.",
        "force_training": "zero_grad(set_to_none=True), E and F, backward(mean(E²) + mean(F²)), no optimizer",
        "profile": ("Separate single step. Percent of summed CUDA kernels, copies and memsets by launch scope."
                    if args.device == "cuda" else None),
        "models": {},
    }
    for arch in args.only:
        report["models"][arch] = measure(arch, batch, args.repeats)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        gc.collect()


if __name__ == "__main__":
    main()
