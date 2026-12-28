"""Load the released GGNN energy, force and virial modules on a supplied graph.

Only used in the publisher process. No Enerzyme models or interaction
implementations are imported here.
"""

from copy import copy
from contextlib import redirect_stdout
from functools import lru_cache
import importlib
from importlib.metadata import version
import re
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch


def _implementation(root, compiled, stage_species=False):
    """Load the actual GGNN model independently of FairChem trainer registration."""
    path = root / "GGNN/model/EquFlashV2"
    if not (path / "equflash_v2.py").is_file():
        raise ValueError("Supply the root of the GGNN source checkout.")
    package = ModuleType("_ggnn_v2")
    package.__path__ = [str(path)]
    # The model file imports two decorators. Enable coordinate gradients
    # unconditionally for this inference comparison.
    imports = {
        package.__name__: package,
        "fairchem.core.common.registry": SimpleNamespace(
            registry=SimpleNamespace(register_model=lambda name: lambda cls: cls)),
        "fairchem.core.common.utils": SimpleNamespace(conditional_grad=lambda grad: grad),
    }
    if compiled:
        # The wrapper imports unused trainer helpers. A prebuilt graph enters
        # its original symbolic trace and torch.compile implementation.
        import torch_geometric.data  # noqa: F401

        imports["fairchem.core.common.utils"].get_pbc_distances = None
        imports["fairchem.core.common"] = SimpleNamespace(distutils=None)
        imports["GGNN.common.utils"] = SimpleNamespace(generate_graph=None)
    with patch.dict(sys.modules, imports):
        if compiled:
            module = importlib.import_module("_ggnn_v2.equflash_v2_comp")
            if stage_species:
                # make_fx lifts twenty scalar fills into CPU constants.
                # Inductor otherwise emits a synchronous host copy during
                # capture. Move only these constants in the private module.
                trace = module._nequip_make_fx

                def stage_constants(*args, **kwargs):
                    program = trace(*args, **kwargs)
                    for name, value in program.named_buffers():
                        if value.is_cuda:
                            continue
                        if not (name.startswith("_tensor_constant") and value.ndim == 0
                                and value.dtype == torch.float32 and value.item() == 1.):
                            raise ValueError(f"Unexpected GGNN trace constant {name}")
                        setattr(program, name, value.cuda())
                    return program

                module._nequip_make_fx = stage_constants
            return module.CompiledEquFlashV2
        return importlib.import_module("_ggnn_v2.equflash_v2").EquFlashV2


def _cpu_factory(implementation):
    # GGNN explicitly requests uniform_1d. Evaluate the identical polynomial
    # with cuEquivariance's reference backend on CPU. The GGNN wrapper also
    # reads two CUDA-specific shape attributes when computing weight_numel.
    @lru_cache(maxsize=None)
    def build(poly, *args, **kwargs):
        kwargs["method"] = "naive"
        module = implementation(poly, *args, **kwargs)
        module.m.buffer_num_segments = [op.num_segments for op in poly.operands]
        module.m.operand_extent = poly.operands[0].size // poly.operands[0].num_segments
        return module

    # Identical descriptors contain only constant coefficient tables.
    # The wrapper rebinds forward on each instance, so give it a private copy.
    return lambda *args, **kwargs: copy(build(*args, **kwargs))


def publisher(root, checkpoint, device, *, compiled=False, stage_species=False):
    import cuequivariance_torch as cuet
    import e3nn
    from cuequivariance_torch.primitives.segmented_polynomial import HAS_CUE_OPS

    if device == "cuda" and not HAS_CUE_OPS:
        raise RuntimeError("GGNN uniform_1d requires the cuEquivariance CUDA operators.")
    if compiled and device != "cuda":
        raise ValueError("The compiled GGNN reference needs CUDA.")
    cls = _implementation(root, compiled, stage_species)
    op = cuet.SegmentedPolynomial
    defaults = e3nn.get_optimization_defaults().copy()
    try:
        with patch.object(cuet, "SegmentedPolynomial", _cpu_factory(op) if device == "cpu" else op):
            model = cls(checkpoint["config"]["model"], device=device)
    finally:
        e3nn.set_optimization_defaults(**defaults)
    state = {k.removeprefix("module.model."): t for k, t in checkpoint["state_dict"].items()
             if k.startswith("module.model.")}
    if device == "cpu":
        # The generated naive graphs register their own polynomial constants.
        # Require a strict match for every learned or publisher-saved tensor.
        for name, value in model.named_buffers(remove_duplicate=False):
            if re.fullmatch(r".+\.(m|fallback)\.graphs\.\d+\.graph\.c\d+", name):
                state.setdefault(name, value)
    (model.model if compiled else model).load_state_dict(state, strict=True)
    model.to(device).requires_grad_(False).eval()
    if stage_species:
        # GGNN stores this immutable integer lookup as a CPU attribute,
        # then copies it on every invocation. CUDA Graph capture cannot
        # record that host transfer. Stage it before tracing either route.
        embedding = (model.model if compiled else model).node_embedding
        embedding.type_map = embedding.type_map.to(device)
    modules = {type(m.m).__name__ for m in model.modules() if isinstance(m, op)}
    expected = "SegmentedPolynomialNaive" if device == "cpu" else "SegmentedPolynomialFromUniform1dJit"
    if modules != {expected}:
        raise ValueError(f"Unexpected GGNN polynomial backend(s) {modules}.")

    def step(graph):
        i, j = graph["idx_i"], graph["idx_j"]
        r, z = graph["Ra"], graph["Za"]
        inputs = dict(atomic_numbers=z, batch=graph["batch_seg"], natoms=graph["natoms"],
                      edge_vec=r[j] - r[i] + graph["offsets"], edge_index=torch.stack((i, j)),
                      cell=graph["cell"][None])
        if compiled:
            inputs.update(ptr=graph["ptr"], cell_offsets=graph["cell_offsets"])
            with redirect_stdout(sys.stderr):
                out = model(inputs)
        else:
            out = model(inputs)
        return dict(E=out["energy"].reshape(1), Fa=out["forces"], stress=out["stress"].view(3, 3))

    return step, dict(polynomial=expected, compiled=compiled, staged_species=stage_species,
                      cuequivariance=version("cuequivariance"),
                      cuet=version("cuequivariance-torch"), e3nn=version("e3nn"))
