"""Shared molecular inputs and timing helpers for Enerzyme diagnostics."""

import copy
from inspect import signature
import math
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch


# Historical benchmark suite. Use native_presets() for current coverage.
ARCHITECTURES = [
    "schnet", "physnet", "spookynet", "mace",
    "painn", "penne", "newtonnet", "et", "visnet", "freecg", "quinnet", "visnet_lsrm", "visnet_pima", "geodite",
    "leftnet", "alphanet",
    "reann", "equireann", "dpa3", "allscaip", "so3krates", "so3lr", "efa", "so3lr_efa",
    "botnet", "mace_polar", "nequip", "allegro", "equflash", "equflashv2", "nequix", "eqnorm",
    "equiformer",
    "escn", "esen", "equiformer_v2", "equiformer_v3", "dpa4", "tece", "e2former", "e2former_v2",
    "e2former_v3", "e2former_v3_flash", "e2former_lsr",
    "dimenet", "dimenet++", "gemnet", "gemnet-q", "gemnet-oc", "m3gnet", "mattersim", "chgnet",
    "alignn", "spinconv",
    "tensornet", "tensornet2", "cace", "camp", "grace", "facto", "dpa4c", "tace",
]

TARGETS = ("E", "Fa", "Qa", "Ea", "M2", "E_ele_a", "E_disp_a", "nh_loss")


def native_presets():
    """List native presets independent of external backbones and the optional XPaiNN setup."""
    from enerzyme.models.presets import available_architectures, get_architecture

    return [name for name in available_architectures()
            if name != "xpainn" and get_architecture(name).family not in {"recipe", "wrapper"}]


def random_molecules(seed: int, sizes: Iterable[int], elements=(1, 6, 7, 8), min_dist=0.95, density=0.08):
    if not math.isfinite(density) or density <= 0 or not math.isfinite(min_dist) or min_dist < 0:
        raise ValueError("Use a positive density and a finite nonnegative minimum distance.")
    rng = np.random.default_rng(seed)
    mols = []
    for n in sizes:
        if not isinstance(n, (int, np.integer)) or n <= 0:
            raise ValueError("Use positive integer molecule sizes.")
        box = (n / density) ** (1.0 / 3.0)
        pos: List[np.ndarray] = []
        attempts = 0
        while len(pos) < n:
            attempts += 1
            if attempts > 1000 * n:
                raise ValueError("Could not place the atoms. Reduce density or minimum distance.")
            p = rng.random(3) * box
            if all(np.linalg.norm(p - q) >= min_dist for q in pos):
                pos.append(p)
        mols.append(dict(Ra=np.asarray(pos), Za=rng.choice(elements, size=n), N=n, Q=0.0, S=0.0))
    return mols


def make_batch(mols, dtype=torch.float64) -> Dict:
    from enerzyme.tasks.batch import _decorate_batch_input

    batch = [(dict(m), None) for m in mols]
    features, _ = _decorate_batch_input(batch, dtype=dtype, device=torch.device("cpu"))
    return features


def pack_graphs(graphs, *, scalars=None):
    """Collate normalized single-molecule CPU graphs with local indices."""
    if any(graph.keys() != graphs[0].keys() for graph in graphs):
        raise ValueError("Provide the same optional inputs for each molecule in a batch.")

    extra = scalars or {}

    def sample(graph):
        # The collator expects scalar molecule metadata and local edge
        # indices. It owns the atom offsets and batch_seg construction.
        data = {k: v.numpy() for k, v in graph.items() if k not in ("N", "batch_seg") and k not in extra}
        for key in ("Q", "S"):
            if key in data:
                data[key] = data[key].item()
        return dict(data, N=len(graph["Za"]))

    batch = make_batch([sample(g) for g in graphs])
    # Each additional scalar column has shape [atoms] or [1]. Avoid
    # changing the process-wide Datahub field registry for a single model.
    for key in extra:
        batch[key] = torch.cat([g[key] for g in graphs])
    return batch


def role_probe_inputs(model, batch):
    """Give each preset a private mapping for its optional probe fields."""
    if "hoh_o_mask" not in model._input_fields or "hoh_o_mask" in batch:
        return dict(batch)
    oxygen = batch["Za"] == 8
    return dict(batch, hoh_o_mask=oxygen & (oxygen.long().cumsum(dim=0) == 1))


def clone_batch(batch: Dict, dtype: torch.dtype) -> Dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            v = v.detach().clone()
            if v.is_floating_point():
                v = v.to(dtype)
        else:
            v = copy.deepcopy(v)
        out[k] = v
    return out


def recipe_pipeline(path):
    """Resolve the layer list and build parameters for either recipe file format."""
    from enerzyme.models.presets.recipe import resolve_pipeline

    name, layers, params = resolve_pipeline(path)
    if name != "recipe" or params is None:
        raise ValueError("Expected a standalone recipe or a Modelhub recipe at FF01.")
    return layers, params


def with_core_params(architecture, layers, overrides):
    """Override only the selected Core's arguments for a paired preset comparison."""
    if overrides is None:
        return layers
    if not isinstance(overrides, dict) or {"block_backend", "cuda_force_inference"} & overrides.keys():
        raise ValueError("core_params must be a mapping of architecture options, excluding execution settings")
    # The general layer builder ignores unrelated keywords in a shared
    # build configuration. A misspelled probe option must not test defaults.
    from enerzyme.models.ff import get_ff_core

    factory, _, _ = get_ff_core(architecture)
    try:
        # The pipeline validates precision spans after constructing the schedule.
        signature(factory).bind_partial(**{k: v for k, v in overrides.items() if k != "precision_spans"})
    except TypeError as exc:
        raise ValueError(f"invalid core_params for {architecture}: {exc}") from exc
    result = copy.deepcopy(layers)
    cores = [layer for layer in result if layer["name"] == "Core"]
    if len(cores) != 1:
        raise ValueError("core_params requires one Core in a preset stack")
    cores[0].setdefault("params", {}).update(overrides)
    return result


def build(arch: str, layer_params: Optional[List] = None, build_params: Optional[Dict] = None):
    from enerzyme.models.ff import build_model, get_ff_core

    _, default_build, default_layers = get_ff_core(arch)
    # An implicit recipe stack depends on the chosen inputs and readout.
    layers = copy.deepcopy(layer_params if layer_params is not None or arch == "recipe" else default_layers)
    params = copy.deepcopy(default_build if build_params is None else build_params)
    return build_model(arch, layers, params, verbose=0)


def forward(model, batch: Dict, dtype: torch.dtype, train: bool = False) -> Dict:
    model.train(train)
    inp = clone_batch(batch, dtype)
    inp["Ra"].requires_grad_(True)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        return model(inp)
    finally:
        torch.set_default_dtype(previous)


def targets(out: Dict) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in out.items() if k in TARGETS and torch.is_tensor(v)}


def measure_energy_forces(model, batch, training, repeats):
    """Median latency, optional CUDA peak MiB and final detached E/F predictions."""
    model.train(training)

    return measure_steps(lambda: force_step(model, batch), batch["Ra"].device, repeats)


def force_step(model, batch, *, consume=None):
    from ..models.layers.gradient import observed_force_output

    model.zero_grad(set_to_none=True)
    fields = {**batch, "Ra": batch["Ra"].detach().requires_grad_()}
    out = observed_force_output(model, fields, consume=consume)
    if model.training:
        (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return out["E"].detach(), out["Fa"].detach()


def measure_steps(run, device, repeats, *, warmup=3, samples=None, memory_stats=None, after_step=None,
                  last_warmup=None):
    """Check warmup and timed outputs outside the timer, synchronizing every GPU sample."""
    import statistics
    import time

    if type(repeats) is not int or repeats < 1 or type(warmup) is not int or warmup < 1:
        raise ValueError("Use at least one warmup and one timed repetition.")
    cuda = device.type == "cuda"
    for index in range(warmup):
        outputs = last_warmup() if last_warmup is not None and index == warmup - 1 else run()
        if after_step is not None:
            after_step(outputs, index)
        del outputs
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device) / 2**20
    times = []
    for index in range(repeats):
        # A retained output can otherwise dominate the next step's measured peak.
        outputs = None
        start = time.perf_counter()
        outputs = run()
        if cuda:
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
        if after_step is not None:
            after_step(outputs, warmup + index)
    memory = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
    if memory_stats is not None:
        memory_stats["incremental_peak_mib"] = memory - baseline if cuda else None
    if samples is not None:
        samples.extend(times)
    return statistics.median(times), memory, outputs


def hcg_batch(frame, device, path=None):
    """Read the historical HcgC benchmark input when its fixture is available."""
    from pathlib import Path

    path = Path(path or "test/fixtures/validation/hcg_md_frames.npz")
    if not path.is_file():
        raise ValueError("Supply the HcgC fixture with --hcg-data or choose --dataset for your own frames.")
    with np.load(path, allow_pickle=False) as data:
        z, frames = data["Z_545"], data["R_545"]
    if not 0 <= frame < len(frames):
        raise ValueError("HcgC frame index out of range.")
    n = len(z)
    positions = torch.tensor(frames[frame], device=device)
    numbers = torch.tensor(z, dtype=torch.long, device=device)
    i, j = torch.where(~torch.eye(n, device=device, dtype=torch.bool))
    return dict(
        Ra=positions,
        Za=numbers,
        idx_i=i,
        idx_j=j,
        batch_seg=torch.zeros_like(numbers),
        N=[n],
        Q=positions.new_zeros(1),
        S=positions.new_ones(1),
    )
