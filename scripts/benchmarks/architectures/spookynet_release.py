"""OUnke/SpookyNet d57b1fc, public CH2 checkpoint. No publisher imports for conversion."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from enerzyme.data.neighbor_list import full_neighbor_list
from enerzyme.models.pipeline import build_model
from enerzyme.models.presets import default_params


SHA256 = "604026ed148310d09cd6ae6c0e67e3c8905b5fc35ef3bd30714fd8776985e5cc"
_PREFIXES = {
    "pre_sequence.2": "radial_basis_functions",
    "pre_sequence.3": "nuclear_embedding",
    "pre_sequence.4": "charge_embedding",
    "pre_sequence.5": "magmom_embedding",
    "blocks": "module",
    "head.readout": "output",
    "post_sequence.3": "zbl_repulsion_energy",
    "post_sequence.5": "d4_dispersion_energy",
}


def _key(name):
    if name == "pre_sequence.2.alpha":
        return "radial_basis_functions._alpha"
    for prefix, source in _PREFIXES.items():
        if name.startswith(prefix + "."):
            # The same activation occurs twice in the target state dict.
            return ((source + name[len(prefix):]).replace(".stack.stack.", ".residual.stack.")
                    .replace(".residual.2.activation_fn.", ".activation2.")
                    .replace(".residual.0.", ".activation1.").replace(".0.activation_fn.", ".0.activation1.")
                    .replace(".residual.2.", ".linear1.").replace(".residual.3.", ".linear2.")
                    .replace(".output.", ".linear.").replace(".activation_fn.", ".activation."))
    raise ValueError(f"Unknown SpookyNet parameter {name}")


def _pullback(gradients):
    """Return one entry per trainable publisher leaf, keeping unused gradients absent."""
    values = gradients.copy()
    biases = [values.pop("post_sequence.0.shifts." + field) for field in ("Ea", "Qa")]
    result = {_key(k): g for k, g in values.items()}
    if len(result) != len(values):
        raise ValueError("Aliased SpookyNet gradient.")
    if (biases[0] is None) != (biases[1] is None):
        raise ValueError("Only one element bias received a gradient.")
    result["element_bias"] = torch.stack(biases, dim=1) if biases[0] is not None else None
    return result


def _convert(state, backend, dtype):
    params, layers = deepcopy(default_params("spookynet"))
    params.update(block_backend=backend, Bohr_in_R=0.5291772105638411, Hartree_in_E=27.211386024367243)
    layers[1]["params"]["exp_weighting"] = True
    # The publisher has an additive element bias only. Keep unit scales fixed.
    for scale in layers[6]["params"]["scales"].values():
        scale["learnable"] = False
    model = build_model("spookynet", layers, params, verbose=0)
    # An FP64 electron configuration must never round through the default
    # float32 buffer during loading. Its linear map uses the same dtype.
    model.pre_sequence[3].to(dtype=dtype)
    consumed = {"keep_prob"}
    mapped = {}
    for name, value in model.state_dict().items():
        if name.startswith("post_sequence.0.scales."):
            mapped[name] = torch.ones_like(value)
        elif name.startswith("post_sequence.0.shifts."):
            mapped[name] = state["element_bias"][:, int(name.endswith("Qa"))]
            consumed.add("element_bias")
        else:
            source = _key(name)
            mapped[name] = state[source]
            consumed.add(source)
    if consumed != set(state):
        raise ValueError(f"Unexpected publisher tensors: {consumed ^ set(state)}")
    model.load_state_dict(mapped, strict=True)
    return model


class SpookyNetRelease:
    def __init__(self, path):
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != SHA256:
            raise ValueError("Expected OUnke/SpookyNet parameters.pth at d57b1fc.")
        self.config = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
        self.state = self.config.pop("state_dict")

    def model(self, backend="recipe", *, dtype=torch.float32):
        """Convert the checkpoint on CPU, retaining the requested table precision."""
        return _convert(self.state, backend, dtype).to(dtype=dtype)

    def comparison(self, routes, device, dtype):
        from spookynet import SpookyNet
        from enerzyme.models.mp.fusion import compile_layers

        # Same conversion as the publisher's load_from. Disable stochastic
        # module dropping in force-loss comparisons on both sides.
        ref = SpookyNet(**dict(self.config, module_keep_prob=1.0))
        ref.load_state_dict(self.state, strict=True)
        ref.d4_dispersion_energy._compute_refc6()
        models = {}
        for route in routes:
            if route != "upstream":
                model = self.model(route, dtype=dtype).to(device=device)
                compile_layers(model, enabled=route != "native")
                models[route] = model, _pullback
        return ref.to(device=device, dtype=dtype), models


def electronic_inputs(data, frames):
    def field(name):
        x = data.get(name)
        if x is None or x.dtype.kind not in "ifu" or x.shape not in ((), (1,), (frames,)):
            raise ValueError(f"Supply SpookyNet {name} as a scalar or vector of length {frames}.")
        return np.broadcast_to(x, (frames,))

    return field("Q"), field("S")


def molecular_graph(z, x, charge, spin, *, device, dtype):
    """One isolated structure, complete ordered pairs including long-range terms."""
    z = np.asarray(z)
    if z.ndim != 1 or len(z) < 2 or z.dtype.kind not in "iu" or z.min() < 1 or z.max() > 86:
        raise ValueError("Use two or more atoms with atomic numbers in [1, 86].")
    if not np.isfinite([charge, spin]).all() or spin < 0:
        raise ValueError("Use finite charge Q and nonnegative spin S (number of unpaired electrons).")
    i, j = full_neighbor_list(len(z))
    positions = torch.as_tensor(x, device=device, dtype=dtype)
    if positions.shape != (len(z), 3) or not torch.isfinite(positions).all():
        raise ValueError("Use one finite Cartesian position per atom.")
    return dict(Ra=positions, Za=torch.as_tensor(z, device=device, dtype=torch.long),
                Q=positions.new_tensor([charge]), S=positions.new_tensor([spin]),
                idx_i=torch.as_tensor(i, device=device), idx_j=torch.as_tensor(j, device=device))


def short_pairs(batch, cutoff, train):
    """Compare both short-range masks outside the timed region."""
    from enerzyme.models.layers.geometry import radial_distance

    x = batch["Ra"]
    d = x[batch["idx_j"]] - x[batch["idx_i"]]
    short = torch.linalg.norm(d, dim=-1) < cutoff
    if not torch.equal(short, radial_distance(d) < cutoff):
        raise ValueError("Distance rounding changed the SpookyNet short-range graph.")
    n = int(short.sum())
    if train and not n:
        raise ValueError("SpookyNet has different unused-gradient conventions without short-range edges. "
                         "Compare E/F without --train.")
    return n


def prepare(model, batch, training):
    def run(positions):
        return model(batch["Za"], batch["Q"], batch["S"], positions, batch["idx_i"], batch["idx_j"],
                     create_graph=training)[:2]

    return run
