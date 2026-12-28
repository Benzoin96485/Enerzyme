"""Bind precomputed edge inputs for native presets and older direct callers."""

import torch
from torch import nn


def producer(layers, field):
    """Find the layer that writes a named input before the Core."""
    for layer in reversed(layers or ()):
        if any(layer._name_mapping[key] == field for key in getattr(layer, "_output_fields", ())):
            return layer
    return None


def guard_shared_radial_views(core, providers):
    """Preserve force derivatives when several graphs select the same Gaussian rows."""
    from collections import Counter
    from ..layers.compiled_grad import cpu_force_options
    from ..layers.rbf import GaussianRBFLayer

    # CPU Inductor can drop radial contributions to the coordinate VJP
    # when fusing the gradient reductions. Both the native stack and a
    # narrower recipe reproduce it, at different basis widths.
    for layer, uses in Counter(providers).items():
        if uses > 1 and isinstance(layer, GaussianRBFLayer) and layer.flavor == "gemnet-oc":
            options = cpu_force_options(getattr(core, "_cpu_force_training_option", None))
            core._cpu_force_training_option = {**options, "max_fusion_size": 1}
            break


def register_radial_inputs(core, radial, legacy, window=None, **extra):
    """Give standalone presets the same providers as a configured layer stack."""
    # Some Cores already accept the primary basis positionally and only
    # need providers for the additional, cutoff-specific radial inputs.
    providers = {"rbf": radial} if radial is not None else {}
    if window is not None:
        providers["edge_envelope_weight"] = window
    providers.update(extra)
    core._direct_inputs = {}
    for field, layer in providers.items():
        if layer not in core.pre_sequence:
            core.pre_sequence.append(layer)
        core._direct_inputs[field] = list(core.pre_sequence).index(layer)
    if radial is not None:
        core._direct_rbf_index = core._direct_inputs["rbf"]
    core._legacy_radial_keys = legacy
    core.register_load_state_dict_pre_hook(_load_radial_inputs)
    return core


def path_force_options(*, bilinear):
    """Preserve the mixed derivatives of deep spherical Bessel paths."""
    # Both convolutions amplify FP32 rounding. The bilinear path also needs
    # native backward scheduling for FP32 CUDA and ATen kernels for FP64.
    backends = {("cpu", torch.float32): "aot_eager", ("cuda", torch.float32): "aot_eager"}
    if bilinear:
        # On PyTorch 2.5, AOTAutograd changes CPU FP32 SiLU adjoints.
        # Bilinear paths amplify the rounding in force-loss gradients.
        if torch.__version__ < (2, 6):
            backends[("cpu", torch.float32)] = "eager"
        backends[("cuda", torch.float32)] = "eager"
        backends.update({("cpu", torch.float64): "aot_eager", ("cuda", torch.float64): "aot_eager"})
    return dict(_force_training_backends=backends, _calibrate_fp32_projections=True,
                _native_empty_short_range_forces=True,
                _joint_cpu_force_inference=True, _joint_cuda_force_inference=True)


def register_path_radial(core, basis, old_path):
    """Share one set of tables between the edge expansion and the angular gather."""
    from ..layers.rbf import PathRadialLayer

    legacy = {f"{old_path}.{key}": ("triplet_rbf", f"basis.{key}") for key in basis.state_dict()}
    return register_radial_inputs(core, None, legacy, triplet_rbf=PathRadialLayer(basis))


def radial_key_map(core, state, prefix=""):
    """Use the same names for module loading and trainer EMA/optimizer conversion."""
    mapping = {}
    for key, suffix in core._legacy_radial_keys.items():
        old = prefix + key
        if old not in state:
            continue
        field, path = suffix if isinstance(suffix, tuple) else ("rbf", suffix)
        new = f"{prefix}pre_sequence.{core._direct_inputs[field]}.{path}"
        if new in state:
            raise RuntimeError(f"duplicate radial weights {old!r} and {new!r}")
        mapping[old] = new
    return mapping


def _load_radial_inputs(core, state, prefix, *args):
    """Plain load_state_dict also accepts weights from before the layer move."""
    for old, new in radial_key_map(core, state, prefix).items():
        state[new] = state.pop(old)


def build_radial_stack(core, built_layers, *, allow_larger_cutoff=False):
    """Insert omitted providers in legacy configurations, retaining explicit ones."""
    from ..layers.geometry import RangeSeparationLayer

    layers = list(built_layers)
    providers = {field: core.pre_sequence[i] for field, i in core._direct_inputs.items()}
    for layer in layers:
        if isinstance(layer, RangeSeparationLayer) and core.requires.edge_set == "sr":
            delta = float(layer.cutoff_sr) - core.cutoff_sr
            if delta < -1e-4 or (not allow_larger_cutoff and delta > 1e-4):
                required = "be at least" if allow_larger_cutoff else "equal"
                raise ValueError(
                    f"RangeSeparation cutoff_sr ({layer.cutoff_sr}) must {required} Core cutoff_sr ({core.cutoff_sr})"
                )
    for field, layer in providers.items():
        if layer not in layers:
            layers.insert(layers.index(core), layer)
        if layers.index(layer) > layers.index(core) or producer(layers, field) is not layer:
            raise ValueError(f"{field} must be provided before Core")
    core.pre_sequence = nn.Sequential()
    core.adopt_radius_stack(layers)
    core._direct_inputs = {field: list(core.pre_sequence).index(layer) for field, layer in providers.items()}
    if "rbf" in providers:
        core._direct_rbf_index = core._direct_inputs["rbf"]
