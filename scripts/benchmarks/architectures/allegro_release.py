"""Pinned MIR Group Allegro-OAM storage and release controls.

The ZIP identity fixes the architecture and the storage index. Read only
numeric payloads. No class, code, config or pickle from a package is loaded.
"""

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import torch
import yaml

from enerzyme.models.ff import build_model
from enerzyme.models.mp.precision_core import CoreRegion
from . import nequip_reference as adapter


# The first "L 0.1" and the later package with the same filename differ.
_RELEASES = {
    "3f0d3ca7bb136d4c2ee76278170fcbe756436f037e16c673a86e2c57d271c64e": ("L", "16980200"),
    "765b89044c0d1512cef140a581900580d3a68f635e93433345ebaa9dc1e2aaa8": ("S", "23472045"),
}
# A second, independent pin covers constants absent from state_dict
# (e.g. neighbor normalization). Both implementations use these settings.
_CONFIG_SHA256 = {
    "L": "f403c0d27f0d4dace7ff8c4327bd913c87ac7c3d8e057f86f1e10091dfb21dca",
    "S": "ba6ca1b910b2f1994a74764c97e45780db660e772e18af4621e589175ce6e9e0",
}
SPECIES = (*range(1, 84), *range(89, 95))
_CONFIG = Path(__file__).resolve().parents[3] / "enerzyme" / "config"


def _storage(file):
    path = Path(file)
    if sys.byteorder != "little" or path.stat().st_size not in (80738705, 11969874):
        raise ValueError("Unsupported Allegro archive size or host byte order.")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest not in _RELEASES:
        raise ValueError("Unsupported Allegro archive SHA-256.")
    size, record = _RELEASES[digest]
    index = json.loads(Path(__file__).with_name("allegro_storage.json").read_text())[size]
    state = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        root = archive.namelist()[0].split("/", 1)[0]
        for name, number, kind, shape in index:
            raw = archive.read(f"{root}/.data/{number}.storage")
            dtype = {"f": torch.float32, "d": torch.float64}[kind]
            state[name] = torch.frombuffer(bytearray(raw), dtype=dtype).view(shape)
    return size, record, digest, state


class AllegroRelease:
    """Only the published, parity-restricted OAM-S 0.2 and original OAM-L 0.1."""

    def __init__(self, path, *, fp32_geometry=False):
        self.geometry = torch.float32 if fp32_geometry else torch.float64
        self.size, self.record, self.sha256, self.state = _storage(path)
        config = _CONFIG / f"allegro_oam_{self.size.lower()}_layers_example.yaml"
        ff = yaml.safe_load(config.read_text())["Modelhub"]["internal_FFs"]["FF01"]
        if hashlib.sha256(json.dumps(ff, sort_keys=True).encode()).hexdigest() != _CONFIG_SHA256[self.size]:
            raise ValueError("The published Allegro configuration has changed.")
        self.params, self.layers = ff["build_params"], ff["layers"]
        self.options = {item["name"]: item.get("params", {}) for item in self.layers}
        self.lmax = self.options["Core"]["l_max"]
        self.cutoff = self.params["cutoff_sr"]
        if float(self.state["model.edge_norm._rmax_recip"]) != 1 / self.cutoff:
            raise ValueError("Release cutoff and configuration disagree.")

    def validate(self, atomic_numbers):
        if torch.is_tensor(atomic_numbers):
            atomic_numbers = atomic_numbers.tolist()
        from numbers import Integral

        if not hasattr(atomic_numbers, "__len__") or any(
            not isinstance(z, Integral) or isinstance(z, bool) for z in atomic_numbers
        ):
            raise ValueError("Expected a vector of integer atomic numbers.")
        missing = set(atomic_numbers) - set(SPECIES)
        if missing or not len(atomic_numbers):
            raise ValueError(f"Expected atoms with Z in 1..83 or 89..94, unknown Z {sorted(missing)}.")

    def affine(self, key):
        return self.state[f"model.per_type_energy_scale_shift.{key}"].flatten()

    def _port(self, dtype, backend):
        original = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            layers = deepcopy(self.layers)
            pair = next(layer for layer in layers if layer["name"] == "PairChemicalRadial")
            pair.setdefault("params", {})["allowed_Za"] = SPECIES
            model = build_model("allegro", layers,
                                dict(self.params, block_backend=backend), verbose=0)
        finally:
            torch.set_default_dtype(original)
        # NequIP's data loader uses FP64 geometry even with FP32 weights.
        # The two embedding stages cast at their own learned projections.
        if dtype == torch.float32:
            model.pre_sequence[2].double()
            if self.geometry == torch.float64:
                model.precision_input_dtype = torch.float64
            else:
                CoreRegion(("radial",), radial=True).install(model)
        affine = model.post_sequence[2].double()
        for key in ("scales", "shifts"):
            table = getattr(affine, key)["Ea"]
            if table.requires_grad:
                raise ValueError("The published affine tables are frozen.")
            table.index_copy_(0, torch.tensor(SPECIES), self.affine(key))
        return model

    def _reference(self, dtype):
        from ase.data import chemical_symbols
        from allegro.model import AllegroEnergyModel

        names = [chemical_symbols[z] for z in SPECIES]
        options = self.options
        core, radial = options["Core"], options["BesselRBF"]
        kwargs = dict(
            seed=123, type_names=names, model_dtype=str(dtype).split(".")[-1],
            r_max=self.cutoff, avg_num_neighbors=self.params["avg_num_neighbors"],
            radial_chemical_embed_dim=self.params["dim_edge"],
            radial_chemical_embed=dict(
                _target_="allegro.nn.TwoBodyBesselScalarEmbed", num_bessels=self.params["num_rbf"],
                bessel_trainable=radial["trainable"], polynomial_cutoff_p=radial["polynomial_p"],
            ),
            **{key: core[key] for key in ("num_layers", "l_max", "parity",
                                          "num_scalar_features", "num_tensor_features")},
        )
        for src, target in (("scalar_embed", "scalar_embed"), ("latent", "allegro")):
            for field in ("width", "depth"):
                kwargs[f"{target}_mlp_hidden_layers_{field}"] = core[f"{src}_mlp_{field}"]
        for field in ("width", "depth"):
            kwargs[f"readout_mlp_hidden_layers_{field}"] = options["EdgeReadout"][f"hidden_layers_{field}"]
        for key in ("shifts", "scales"):
            kwargs[f"per_type_energy_{key}"] = dict(zip(names, self.affine(key).tolist(), strict=True))
        if self.size == "S":
            kwargs["pair_potential"] = dict(_target_="nequip.nn.pair_potential.ZBL",
                                            chemical_species=names, units="metal")
        net = AllegroEnergyModel(**kwargs)
        self._load_reference(net, dtype)
        return net

    @torch.no_grad()
    def _load_reference(self, net, dtype):
        # Check nonpersistent buffers as well. Old NequIP used Python
        # floats for alpha. Newer versions register scalar tensors.
        tensors = dict(net.named_parameters()) | dict(net.named_buffers())
        for key, value in self.state.items():
            if key.endswith(".alpha") and key not in tensors:
                owner = net.get_submodule(key.removesuffix(".alpha"))
                if float(value) != float(torch.tensor(owner.alpha, dtype=value.dtype)):
                    raise ValueError(f"Publisher scale changed at {key}.")
                owner.alpha = float(value)
                continue
            dest = tensors.pop(key)
            if value.shape != dest.shape or (dtype == torch.float32 and value.dtype != dest.dtype):
                raise ValueError(f"Incorrect shape or dtype at {key}.")
            if dest.requires_grad:
                dest.copy_(value)
            elif dtype == torch.float64:
                # This control regenerates structural constants in FP64.
                torch.testing.assert_close(dest, value.to(dest), rtol=1e-6, atol=1e-7)
            elif not torch.equal(value, dest):
                raise ValueError(f"Publisher buffer changed at {key}.")
        if tensors or adapter._species(net) != SPECIES:
            raise ValueError(f"Unmatched species or tensors {list(tensors)}.")

    def comparison(self, dtype):
        """Construct the publisher and recipe on CPU before parameter pullback."""
        from nequip.utils.global_state import set_global_state

        set_global_state()
        ref = self._reference(dtype)
        model = self._port(dtype, "recipe")
        return ref, model, adapter.transfer(ref, model, "allegro")

    @torch.no_grad()
    def model(self, atomic_numbers, *, backend="recipe"):
        """Load fixed published values into a named or bound Enerzyme model."""
        self.validate(atomic_numbers)
        net = self._port(torch.float32, backend)
        pending = {k: v for k, v in net.named_parameters() if v.requires_grad}

        def bind(key, value):
            dest = pending.pop(key)
            if dest.shape != value.shape or dest.dtype != value.dtype:
                raise ValueError(f"Unexpected destination at {key}.")
            dest.copy_(value)

        def linear(key):
            return (self.state[key + ".weight"] * self.state[key + ".alpha"]).T

        adapter._allegro(net, self.state, SPECIES, bind, linear)
        if pending:
            raise ValueError(f"Unmapped weights {list(pending)}.")
        return net.eval()
