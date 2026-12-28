"""Configuration entry point for a declarative short-range Core."""

from copy import deepcopy
from pathlib import Path

from ..mp.recipe import build_recipe, load_recipe
from ..newtonnet import LOSS_REGISTER as NEWTONNET_LOSSES
from ..physnet import LOSS_REGISTER as PHYSNET_LOSSES


LOSS_REGISTER = {**PHYSNET_LOSSES, **NEWTONNET_LOSSES}
_DEFAULT_MAX_ZA = 94
DEFAULT_BUILD_PARAMS = {"dim_embedding": 32, "num_rbf": 16, "max_Za": _DEFAULT_MAX_ZA, "cutoff_sr": 5.0}
DEFAULT_LAYER_PARAMS = [
    {"name": "RangeSeparation"},
    {"name": "GaussianRBF", "params": {"flavor": "SchNet", "apply_cutoff_fn": False}},
    {"name": "RandomAtomEmbedding"},
    {"name": "Core"},
    {
        "name": "SimpleReadout",
        "params": {
            "output_fields": ["Ea"],
            "head_type": "two_layer",
            "activation_fn": "shifted_softplus",
        },
    },
    {"name": "EnergyReduce"},
    {"name": "Force"},
]


def resolve_pipeline(source, ff_id="FF01"):
    """Return the selected architecture, layers and build options for inspection or calibration."""
    from ..mp.recipe.ir import check_recipe, load_model_document, modelhub_entry
    from . import get_architecture

    if isinstance(source, dict):
        spec = deepcopy(source)
        entry = modelhub_entry(spec, ff_id, allow_named=True)
    else:
        path = Path(source)
        if not path.is_file():
            if path.suffix or path.parent != Path("."):
                raise FileNotFoundError(path)
            if ff_id != "FF01":
                raise ValueError("--ff requires a Modelhub document.")
            return get_architecture(str(source)).name, None, None
        spec, entry = load_model_document(path, ff_id)
    if entry is not None:
        return get_architecture(entry["architecture"]).name, entry.get("layers"), entry.get("build_params")
    check_recipe(spec)
    return "recipe", None, _standalone_params(spec)


def _standalone_params(spec, **options):
    """Use the same standalone dimensions for Modelhub export, checks and timing."""
    return dict(dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], max_Za=_DEFAULT_MAX_ZA,
                cutoff_sr=spec["cutoff"], **options, recipe=spec)


def pipeline_layers(params):
    """Expand a potentially dimensionless inline recipe as the model builder does."""
    return default_layers({
        "channels": params["dim_embedding"], "num_rbf": params["num_rbf"],
        "cutoff": params["cutoff_sr"], **params["recipe"],
    })


def default_layers(spec):
    """Adapt the default energy pipeline to an inline or standalone recipe."""
    from ..mp.recipe import check_recipe
    from ..mp.recipe.ir import _width

    state, _ = check_recipe(spec)
    if "clouds" in spec:
        from ..tucip import DEFAULT_LAYER_PARAMS as cloud_layers

        return deepcopy(cloud_layers)
    channels = spec["channels"]
    if "readout" in spec and "Ea" not in spec["readout"]["fields"]:
        raise ValueError("the default Modelhub energy template requires an Ea readout")
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    if "readout" in spec:
        layers = [layer for layer in layers if layer["name"] != "SimpleReadout"]
    if spec.get("output_field") == "edge_feature":
        pos = next(i for i, layer in enumerate(layers) if layer["name"] == "SimpleReadout")
        layers[pos : pos + 1] = [
            {"name": "EdgeReadout", "params": {"output_fields": ["Eij"]}},
            {"name": "EdgeEnergyReduce"},
        ]
    pos = next(i for i, layer in enumerate(layers) if layer["name"] == "GaussianRBF")
    basis = spec.get("triplets", {}).get("basis", {})
    if basis.get("radial"):
        layers[pos] = {"name": "SmoothBesselRBF"}
    elif basis.get("kind") == "zonal":
        layers[pos] = {"name": "SphericalBesselRBF", "params": {"max_l": basis["degrees"]}}
    elif spec["num_rbf"] == 1:
        # SchNet derives the width from the spacing between two centers.
        layers[pos]["params"]["flavor"] = "PhysNet"
    for offset, field in enumerate(spec.get("radial_inputs", ()), 1):
        if field["name"] == basis.get("radial"):
            layers.insert(pos + offset, {"name": "SphericalBesselRBF", "params": {"max_l": basis["degrees"]}})
            continue
        width = field["width"]
        params = dict(num_rbf=width, flavor="SchNet" if width > 1 else "PhysNet", apply_cutoff_fn=False)
        layers.insert(pos + offset, {"name": "GaussianRBF", "params": params})
    embeddings = spec.get("embedding_inputs", {})
    for name, width in embeddings.items():
        if name == "edge_embedding":
            if "atom_embedding" not in embeddings:
                layers = [layer for layer in layers if layer["name"] != "RandomAtomEmbedding"]
            core = next(i for i, layer in enumerate(layers) if layer["name"] == "Core")
            params = {"dim_edge": _width(width, channels)}
            layers.insert(core, {"name": "PairChemicalRadial", "params": params})
            continue
        if name == "atom_embedding":
            if isinstance(width, dict):
                layout = state["x"].irrep.removeprefix("irreps:")
                if "x0e" not in layout:
                    raise ValueError("the default atom_embedding requires at least one 0e channel")
                pos = next(i for i, layer in enumerate(layers) if layer["name"] == "RandomAtomEmbedding")
                layers[pos] = {"name": "EquiformerNodeEmbedding", "params": {"irreps_node_embedding": layout}}
            continue
        if (
            isinstance(width, dict)
            or name not in ("charge_embedding", "spin_embedding")
            or _width(width, channels) != channels
        ):
            raise ValueError(f"provide a custom pre-Core layer for {name} in Modelhub")
        core = next(i for i, layer in enumerate(layers) if layer["name"] == "Core")
        params = dict(attribute=name.removesuffix("_embedding"), num_residual=1)
        layers.insert(core, {"name": "ElectronicEmbedding", "params": params})
    return layers


def recipe(
    dim_embedding,
    num_rbf,
    cutoff_sr,
    recipe=None,
    optimize=True,
    fuse_edges=True,
    use_cartesian=False,
    shallow_ensemble_size=None,
):
    """Inline recipes inherit dimensions from the surrounding layer stack."""
    spec = resolve_recipe(dim_embedding, num_rbf, cutoff_sr, recipe, shallow_ensemble_size)
    return build_recipe(spec, optimize=optimize, fuse_edges=fuse_edges, use_cartesian=use_cartesian)


def inline_recipe(entry):
    """Use the effective Core settings for checks without the optional layers."""
    params = entry["build_params"]
    if entry.get("layers") is not None:
        layers = entry["layers"]
        if not isinstance(layers, list) or not all(isinstance(layer, dict) for layer in layers):
            raise ValueError("expected a list of Modelhub layers")
        cores = [layer.get("params", {}) for layer in layers if layer.get("name") == "Core"]
        if len(cores) != 1 or not isinstance(cores[0], dict):
            raise ValueError("recipe inspection needs exactly one Core with mapping parameters")
        params = {**params, **cores[0]}
    for field in ("dim_embedding", "num_rbf", "cutoff_sr"):
        if field not in params:
            raise ValueError(f"missing Core parameter {field}")
    return resolve_recipe(params["dim_embedding"], params["num_rbf"], params["cutoff_sr"],
                          params.get("recipe"), params.get("shallow_ensemble_size"))


def resolve_recipe(dim_embedding, num_rbf, cutoff_sr, recipe=None, shallow_ensemble_size=None):
    """Resolve the Core source without allocating weights or compiling a graph."""
    sizes = {"channels": dim_embedding, "num_rbf": num_rbf, "cutoff": cutoff_sr}
    if recipe is None:
        example = Path(__file__).parents[2] / "config" / "recipes" / "hybrid.yaml"
        recipe = {**load_recipe(example), **sizes}
    if not isinstance(recipe, dict):
        raise ValueError("recipe must be an inline mapping")
    for key, value in sizes.items():
        if key in recipe and recipe[key] != value:
            raise ValueError(f"recipe {key}={recipe[key]} disagrees with layer stack value {value}")
    if shallow_ensemble_size is not None and isinstance(recipe.get("readout"), dict):
        head = recipe["readout"]
        if head.get("ensemble_size", shallow_ensemble_size) != shallow_ensemble_size:
            raise ValueError("recipe readout ensemble_size disagrees with shallow_ensemble_size")
        recipe = {**recipe, "readout": {**head, "ensemble_size": shallow_ensemble_size}}
    return {**sizes, **recipe}
