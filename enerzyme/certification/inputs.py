"""Read trusted model definitions, tensor-only checkpoints and one-graph inputs."""

import pickle
import random
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path


@contextmanager
def _construction(seed):
    import numpy as np
    import torch

    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected a nonnegative 32-bit initialization seed.")
    state, numpy = random.getstate(), np.random.get_state(legacy=False)
    with torch.random.fork_rng(devices=[]):
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(state)
            np.random.set_state(numpy)


def _weights(path):
    import torch

    try:
        info = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        raise ValueError("Cannot read this checkpoint safely. Export a tensor state_dict first.") from e
    if not isinstance(info, dict):
        raise ValueError("Expected a state_dict or a checkpoint containing one.")
    if "pytorch-lightning_version" in info:
        from ..tasks.trainer import _convert_lightning_state_dict
        info = _convert_lightning_state_dict(info)
    if "model_state_dict" not in info:
        state = info.get("state_dict", info.get("state", info))
        if state is info and isinstance(info.get("model"), dict):
            state = info["model"]
        info = dict(model_state_dict=state) if state is info else dict(info, model_state_dict=state)
    state = info["model_state_dict"]
    if not isinstance(state, dict) or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError("Expected a tensor state_dict.")
    return info


def _match_storage(model, state):
    """Load mixed FP32/FP64 states without rounding or promoting the whole net.

    The first matrix parameter sets the input precision convention. Nonpersistent
    buffers follow this precision. Keep per-tensor storage for persistent state,
    including any learned scalar scales or fixed quadrature tables.
    """
    import torch

    storage = {}
    primary = None
    for name, live in model.state_dict(keep_vars=True).items():
        if not live.is_floating_point() or name not in state:
            continue
        dtype = state[name].dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Specify a load dtype to convert a checkpoint outside FP32/FP64.")
        if storage.setdefault(id(live), dtype) != dtype:
            raise ValueError("Inconsistent checkpoint dtypes for a shared tensor.")
        if primary is None and isinstance(live, torch.nn.Parameter) and live.ndim >= 2:
            primary = dtype
    primary = primary or next(iter(storage.values()), torch.float32)
    # Use the normal module conversion path so aliases and nonpersistent
    # harmonic tables follow the same rules as Module.to().
    model._apply(lambda t: t.to(dtype=storage.get(id(t), primary)) if t.is_floating_point() else t)


def _check_tensor(name, value, expected):
    import torch

    if not torch.is_tensor(value) or value.is_meta or value.layout != torch.strided:
        raise ValueError(f"Expected a dense stored tensor for {name}.")
    if value.shape != expected.shape:
        raise ValueError(f"Checkpoint shape for {name} is {tuple(value.shape)}, "
                         f"expected {tuple(expected.shape)}. Check the model configuration and element table.")
    if expected.is_floating_point():
        if not value.is_floating_point():
            raise ValueError(f"Expected a floating-point tensor for {name}.")
    elif expected.dtype != value.dtype:
        raise ValueError(f"Expected {expected.dtype} for {name}, got {value.dtype}.")
    if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value.to(expected.dtype)).all():
        raise ValueError(f"Non-finite checkpoint values for {name} at {expected.dtype}.")


def _check_state(model, state):
    """Check upgraded tensors before hooks intended for transfer learning can resize them."""
    import torch

    aliases = {}
    for name, expected in model.state_dict(keep_vars=True).items():
        if name not in state:
            raise ValueError(f"Missing checkpoint tensor {name}. Check the model configuration.")
        supplied = state[name]
        _check_tensor(name, supplied, expected)
        other = aliases.setdefault(id(expected), name)
        if other != name and (state[other].dtype != supplied.dtype or not torch.equal(state[other], supplied)):
            raise ValueError(f"Conflicting checkpoint values for a shared tensor ({other}, {name}).")


def _fit_record(model, info):
    """Read optional fit metadata once. Frame IDs never become model inputs or weights."""
    import numpy as np
    import torch

    fit = {k: info[k] for k in ("seed", "step") if type(info.get(k)) is int and info[k] >= 0}
    splits = {}
    for name in ("train", "valid"):
        ids = info.get(name)
        if isinstance(ids, (tuple, list)) and all(type(i) is int for i in ids):
            if not all(-(2**63) <= i < 2**63 for i in ids):
                raise ValueError(f"{name} IDs must fit in signed 64-bit integers.")
            ids = torch.tensor(ids, dtype=torch.long)
        if (not torch.is_tensor(ids) or ids.device.type != "cpu" or ids.layout != torch.strided
                or ids.ndim != 1 or ids.dtype == torch.bool or ids.is_floating_point() or ids.is_complex()
                or ids.is_quantized):
            continue
        if ids.dtype == torch.uint64 and (ids.numpy() > np.iinfo(np.int64).max).any():
            raise ValueError(f"{name} IDs must fit in signed 64-bit integers.")
        ordered = ids.long().sort().values
        splits[name] = ordered
        fit[name] = dict(count=len(ids), sha256=tensor_digest([("index", ordered)]))
    if len(splits) == 2:
        fit["train_valid_overlap"] = int(np.intersect1d(splits["train"].numpy(), splits["valid"].numpy()).size)
    if splits:
        model._certification_splits = splits
    return fit


def _load_checkpoint(model, checkpoint, *, weights, dtype, normalization=None, fit=None):
    """Apply the same strict storage and EMA rules to all offline diagnostics."""
    from ..models.compat import upgrade_checkpoint

    info = upgrade_checkpoint(model, _weights(checkpoint))
    if fit is not None:
        fit.update(_fit_record(model, info))
    if normalization is not None:
        import math
        import torch

        for key in ("std", "mean"):
            value = info.get(key)
            if torch.is_tensor(value) and value.numel() == 1:
                value = value.item()
            if type(value) in (int, float) and math.isfinite(value):
                normalization[key] = float(value)
    state = info["model_state_dict"]
    if dtype is None:
        _match_storage(model, state)
    else:
        model.to(dtype=dtype)
    _check_state(model, state)
    model.load_state_dict(state, strict=True)
    if weights == "inference" and "ema_state_dict" in info:
        from torch_ema import ExponentialMovingAverage

        record = info["ema_state_dict"]
        shadows = record.get("shadow_params") if isinstance(record, dict) else None
        parameters = list(model.named_parameters())
        if not isinstance(shadows, list) or len(shadows) != len(parameters):
            raise ValueError("Expected one EMA shadow tensor per model parameter.")
        for (name, param), shadow in zip(parameters, shadows):
            _check_tensor(f"EMA {name}", shadow, param)
        ema = ExponentialMovingAverage(model.parameters(), decay=1)
        try:
            ema.load_state_dict(record)
        except (KeyError, TypeError, AssertionError, ValueError) as error:
            raise ValueError(f"Invalid EMA state ({error}).") from error
        ema.copy_to()
        return "EMA"
    return "stored"


def load_model(source, *, checkpoint=None, ff_id="FF01", init_seed=None, dtype=None, device="cpu",
               weights="inference", block_backend=None, test_mode=False):
    """Build an eval model from a preset, Modelhub or standalone recipe (file or mapping).

    Select either a checkpoint or an explicit initialization seed. By default
    keep the checkpoint's floating precision and use EMA when available, as
    in Enerzyme inference. 'stored' selects model_state_dict directly.
    For an untrained model, cast the full stack to the default floating
    dtype, including any isolated FP64 scalar basis parameters. Configuration
    files should be trusted. Checkpoints use weights_only=True. Explicit
    block_backend overrides the named preset's execution setting. Set
    test_mode=True for the test_only and test_exclude branches used by
    the predict command. This is distinct from Module.eval().

    Replacing tensors in the returned module invalidates the recorded
    fit and normalization. Load a new checkpoint here to bind its metadata.
    """
    model = _load_model(source, checkpoint=checkpoint, ff_id=ff_id, init_seed=init_seed, dtype=dtype,
                        device=device, weights=weights, block_backend=block_backend, test_mode=test_mode)
    model._certification_tensors_sha256 = model_digest(model)
    return model


def _with_precision(model, policy):
    if policy is None:
        return model
    import json
    from ..models.mp.rotation_precision import apply_rotation_precision

    if isinstance(policy, (str, Path)):
        policy = json.loads(Path(policy).read_text(encoding="utf8"))
    return apply_rotation_precision(model, policy)


def _same_setting(a, b):
    """Allow YAML 1 for a preset 1.0 without treating booleans as numbers."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_setting(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_setting(x, y) for x, y in zip(a, b))
    return (type(a) is type(b) or {type(a), type(b)} == {int, float}) and a == b


def _strip_execution(layers, params, execution):
    """Normalize private copies for unit checks. Preserve changes to the potential."""
    def clean(options, keys):
        for key in keys:
            options.pop(key, None)
        if options.get("cutoff_fn") == "cosine_multiply_first":
            options["cutoff_fn"] = "cosine"
        recipe = options.get("recipe")
        if isinstance(recipe, dict) and recipe.get("window_kind") in ("cosine", "cosine_multiply_first"):
            recipe.pop("window_kind")

    if params is not None:
        clean(params, execution)
    if not layers:
        return
    normalized = []
    pre_core = True
    for layer in layers:
        name = layer["name"]
        if name in ("DistanceLayer", "EdgeEnvelopeLayer"):
            name = layer["name"] = name.removesuffix("Layer")
        settings = layer.get("params") or {}
        if name == "Core":
            pre_core = False
        if name == "Distance":
            settings.pop("distance_reduction", None)
            # adopt_radius_stack supplies this prefix even when omitted.
            if pre_core and not settings and set(layer) <= {"name", "params"}:
                continue
        if name == "EdgeEnvelope":
            kind = settings.get("kind", (params or {}).get("kind", "cosine"))
            settings["kind"] = "cosine" if kind == "cosine_multiply_first" else kind
        clean(settings, execution if name == "Core" else ())
        if settings:
            layer["params"] = settings
        else:
            layer.pop("params", None)
        normalized.append(layer)
    layers[:] = normalized


def _load_model(source, *, checkpoint, ff_id, init_seed, dtype, device, weights, block_backend, test_mode):
    """A fresh private model can go straight into its first assessment."""
    import torch

    from ..models.pipeline import _EXECUTION_SETTINGS, build_model
    from ..models.presets import default_params, get_architecture
    from ..utils.config_handler import addict2dict

    if (init_seed is None) == (checkpoint is None):
        raise ValueError("Provide exactly one of checkpoint and init_seed.")
    if type(test_mode) is not bool:
        raise ValueError("Use a boolean for test_mode.")
    if weights not in ("inference", "stored") or (checkpoint is None and weights != "inference"):
        raise ValueError("Use 'inference' or select 'stored' for an explicit checkpoint.")
    if init_seed is not None and dtype is None:
        dtype = torch.get_default_dtype()
    if dtype not in (None, torch.float32, torch.float64):
        raise ValueError("Use torch.float32 or torch.float64.")
    if isinstance(source, dict) and type(source) is not dict:
        # The training YAML reader returns nested addict.Dict instances.
        # Normalize them before construction and source fingerprinting.
        source = addict2dict(source)
    from ..models.presets.recipe import resolve_pipeline

    name, layers, params = resolve_pipeline(source, ff_id)
    if block_backend is not None:
        if block_backend not in ("native", "recipe") or get_architecture(name).family in ("recipe", "wrapper"):
            raise ValueError("Choose block_backend='native' or 'recipe' for a named preset.")
        params = dict(params or {}, block_backend=block_backend)
        for layer in layers or ():
            if layer["name"] == "Core" and "block_backend" in (layer.get("params") or {}):
                layer["params"]["block_backend"] = block_backend
    # Fingerprint the selected definition before the builder changes it.
    # The named implementation is recorded separately as block_backend.
    definition = None
    uses_preset_defaults = None
    if isinstance(source, dict) or Path(source).is_file():
        import yaml

        family = get_architecture(name).family
        if family == "recipe" and layers is None and isinstance((params or {}).get("recipe"), dict):
            from ..models.presets.recipe import pipeline_layers

            layers = pipeline_layers(params)
        selected = addict2dict([name, layers, params])
        if family != "wrapper":
            execution = _EXECUTION_SETTINGS
            if family == "recipe":
                execution = execution | {"optimize", "fuse_edges", "use_cartesian"}
            else:
                defaults, template = addict2dict(default_params(name))
                if layers is None:
                    selected[1] = template
                if params is None or (params and params.keys() <= execution):
                    selected[2] = defaults
            _strip_execution(*selected[1:], execution)
            if family != "recipe":
                _strip_execution(template, defaults, execution)
                uses_preset_defaults = _same_setting(selected[1:], [template, defaults])
        definition = sha256(yaml.safe_dump(selected, sort_keys=True).encode()).hexdigest()
    with _construction(105 if init_seed is None else init_seed):
        model = build_model(name, layers, params, verbose=0)
    label = f"untrained, seed {init_seed}"
    normalization, fit = {}, {}
    if checkpoint is not None:
        label = _load_checkpoint(model, checkpoint, weights=weights, dtype=dtype, normalization=normalization, fit=fit)
    model = model.to(device=device, dtype=dtype).eval()
    if test_mode:
        if not hasattr(model, "test_mode"):
            raise ValueError("This model has no prediction test mode.")
        model.test_mode = True
    model._certification_source = dict(architecture=name, weights=label)
    if fit:
        model._certification_source["fit"] = fit
    if normalization:
        model._certification_source["normalization"] = normalization
    if get_architecture(name).family not in ("recipe", "wrapper"):
        model._certification_source["block_backend"] = "recipe" if hasattr(model, "block_recipe") else "native"
    if uses_preset_defaults is not None:
        model._certification_source["uses_preset_defaults"] = uses_preset_defaults
    if definition is not None:
        payload = yaml.safe_dump(source, sort_keys=True).encode() if isinstance(source, dict) else Path(source).read_bytes()
        model._certification_source.update(config_sha256=sha256(payload).hexdigest(), ff_id=ff_id,
                                           definition_sha256=definition)
    return model


def _indices(value, field):
    import torch

    if isinstance(value, (list, tuple)) and not value:
        return torch.empty(0, dtype=torch.long)
    t = torch.as_tensor(value, device="cpu")
    if t.dtype == torch.bool or t.is_floating_point() or t.is_complex() or t.ndim != 1:
        raise ValueError(f"{field} must be a one-dimensional integer array.")
    return t.detach().long().clone()


def _real(value, field):
    import torch

    # Passing dtype on construction avoids rounding a Python float through FP32.
    t = torch.as_tensor(value, device="cpu")
    if t.is_complex() or t.dtype == torch.bool:
        raise ValueError(f"{field} must contain real numbers.")
    x = torch.as_tensor(value, dtype=torch.float64, device="cpu").detach().clone()
    if not torch.isfinite(x).all():
        raise ValueError(f"{field} must be finite.")
    return x


def _separate_labels(sample, observables, index):
    """Validate observations without adding them to the model input graph."""
    if not isinstance(sample, dict):
        raise ValueError(f"Expected one graph at frame {index}.")
    raw = dict(sample)
    labels = {k: _real(raw.pop(k), k) for k in observables if k in raw}
    for key, y in labels.items():
        if ((key == "E" and y.numel() != 1)
                or (key == "Fa" and y.shape != (len(_indices(raw.get("Za", ()), "Za")), 3))
                or (key == "stress" and y.shape != (3, 3))):
            raise ValueError(f"Wrong {key} label shape at frame {index}.")
    return raw, labels


_ATOM_INPUTS = ("Q_init_a", "S_init_a", "cluster_ids", "hoh_o_mask")
_GRAPH_INPUTS = ("Q", "S")
_AUX_INPUTS = (*_ATOM_INPUTS, *_GRAPH_INPUTS)


def embedding_inputs(model):
    """Find external scalar inputs of the active embedding layers in execution order."""
    from ..models.layers import (BaseFFLayer, EnergyReduceLayer, GatherAtomEmbedding, GraphScalarBroadcastEmbedding,
                                 ScalarDenseEmbedding, ScalarResidualMLPEmbedding)
    from ..models.mp.fusion import _active

    fields, produced, reductions = {}, set(), []
    reserved = {"Ra", "Za", "N", "idx_i", "idx_j", "offsets", "batch_seg", "cell", "pbc", "Dij", "vij",
                "E", "E_per_atom", "F", "Fa", "stress", "energy", "forces", "index", "R", "z", "charge",
                "spin", "multiplicity", "cluster_ids", "hoh_o_mask"}
    for layer in (*getattr(model, "pre_sequence", ()), model, *getattr(model, "post_sequence", ())):
        if isinstance(layer, BaseFFLayer) and not _active(model, layer):
            continue
        mapping = getattr(layer, "_name_mapping", {})
        if type(layer) in (ScalarDenseEmbedding, ScalarResidualMLPEmbedding, GraphScalarBroadcastEmbedding):
            atomic = type(layer) is not GraphScalarBroadcastEmbedding
            field = layer.input_field if atomic else layer.embed_field
            key = mapping.get(field, field)
            if not isinstance(key, str) or not key:
                raise ValueError("Expected a nonempty embedding field name.")
            if key not in produced:
                kind = "atom" if atomic else "graph"
                if key in reserved or key.startswith("_"):
                    raise ValueError(f"Reserved embedding input {key!r}. Use a separate scalar field.")
                if key in _AUX_INPUTS:
                    if atomic != (key in _ATOM_INPUTS):
                        raise ValueError(f"Cannot use {key} as a per-{kind} embedding input.")
                elif fields.setdefault(key, kind) != kind:
                    raise ValueError(f"Embedding field {key} cannot have both atom and graph values.")
        if type(layer) in (EnergyReduceLayer, GatherAtomEmbedding):
            reductions.append((layer, produced.copy()))
        produced.update(mapping.get(k, k) for k in getattr(layer, "_output_fields", ()))
    # The raw field is present from the start, even before its embedding.
    # Never silently add an E…a descriptor to the predicted energy.
    for layer, hidden in reductions:
        if fields and (overlap := layer.get_relevant_input_fields(fields.keys() - hidden)):
            raise ValueError(f"Rename scalar inputs {sorted(overlap)} also consumed by {type(layer).__name__}.")
    return fields


def _npz_inputs(data, frames, atoms, *, fixed=False, source_ids=None, scalars=None):
    """Separate shared from per-frame network inputs without expanding arrays."""
    import numpy as np

    # NPZ is a ZIP archive. Repeated array names can silently select the
    # last copy. Ignore unrelated metadata without loading its contents.
    extra = scalars or {}
    keys = set(data.files)
    if len(keys) != len(data.files):
        known = {"R", "z", "N", "batch_seg", "cell", "pbc", "index", "E", "F", "stress", *_AUX_INPUTS, *extra}
        repeated = sorted(k for k in known if data.files.count(k) > 1)
        if repeated:
            raise ValueError(f"Duplicate NPZ fields {repeated}. Store one array per field.")
    if "charge" in keys:
        raise ValueError("Remove 'charge' from the NPZ. Use Q for total molecular charge.")
    ambiguous = sorted(keys & {"spin", "multiplicity"})
    if ambiguous:
        raise ValueError(f"Remove {ambiguous} from the NPZ. Use S = multiplicity - 1, for example S = 2 for a triplet.")

    if source_ids is not None and "index" in data.files:
        ids = data["index"]
        if ids.shape != (frames,) or ids.dtype.kind not in "iu":
            raise ValueError("Expected one integer source index per NPZ frame.")
        source_ids["index"] = ids

    # Both NPZ readers rebuild a single graph per frame. Never turn
    # independent molecules in a packed batch into interacting neighbors.
    if "N" in data.files:
        counts = data["N"]
        if (counts.shape not in ((), (1,), (1, 1), (frames,), (frames, 1))
                or counts.dtype.kind not in "iu" or not np.all(counts == atoms)):
            raise ValueError("Expected one molecule per NPZ frame with N equal to the number of atoms.")
    if "batch_seg" in data.files:
        segments = data["batch_seg"]
        if (segments.shape not in ((atoms,), (1, atoms), (frames, atoms))
                or segments.dtype.kind not in "iu" or np.any(segments)):
            raise ValueError("Expected one molecule per NPZ frame with zero batch_seg for every atom.")

    shared, columns = {}, {}
    for name in (*_AUX_INPUTS, *extra):
        if name not in data.files:
            continue
        value = data[name]
        shape = (atoms,) if name in _ATOM_INPUTS or extra.get(name) == "atom" else ()
        if not shape and value.shape == (frames, 1):
            value = value[:, 0]
        if value.shape == shape:
            shared[name] = value
        elif value.shape == (1, *shape):
            shared[name] = value[0]
        elif value.shape != (frames, *shape):
            raise ValueError(f"Expected {name} with shape {shape} or {(frames, *shape)}.")
        elif not fixed:
            columns[name] = value
        elif frames and np.all(value == value[0]):
            shared[name] = value[0]
        else:
            raise ValueError(f"Contact and swap probes require fixed {name} throughout the trajectory.")
    return shared, columns


def molecular_graph(data):
    """Normalize one molecule or a fixed graph without modifying its tensors.

    Provide Za and Ra in the model's input units. The default is all
    directed non-self pairs. Supply idx_i, idx_j and optional Cartesian
    offsets for a precomputed list (including periodic images). Unhandled
    inputs, including external geometry overrides, are rejected.
    """
    import torch

    allowed = {"Ra", "Za", "idx_i", "idx_j", "offsets", "N", "batch_seg", *_AUX_INPUTS}
    if not isinstance(data, dict) or not {"Ra", "Za"} <= data.keys() or data.keys() - allowed:
        raise ValueError("Expected one graph with Ra, Za and no unsupported input fields.")
    x, z = _real(data["Ra"], "Ra"), _indices(data["Za"], "Za")
    n = len(z)
    if not n or x.shape != (n, 3) or z.min() < 0:
        raise ValueError("Expected nonnegative species and a nonempty (atoms, 3) position matrix.")
    if "N" in data:
        count = torch.as_tensor(data["N"], device="cpu")
        if _indices(count.reshape(1) if count.ndim == 0 else count, "N").tolist() != [n]:
            raise ValueError("Expected a single molecule and matching N.")
    batch = torch.zeros(n, dtype=torch.long)
    if "batch_seg" in data and not torch.equal(_indices(data["batch_seg"], "batch_seg"), batch):
        raise ValueError("Expected a single molecule and zero batch_seg.")
    if {"idx_i", "idx_j"} <= data.keys():
        i, j = (_indices(data[k], k) for k in ("idx_i", "idx_j"))
        if len(i) != len(j) or any(((v < 0) | (v >= n)).any() for v in (i, j)):
            raise ValueError("Check edge array lengths and zero-based atom indices.")
    elif {"idx_i", "idx_j", "offsets"} & data.keys():
        raise ValueError("Provide both idx_i and idx_j for explicit edges or offsets.")
    else:
        i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    offsets = (_real(data["offsets"], "offsets") if "offsets" in data
               else torch.zeros(len(i), 3, dtype=torch.float64))
    if offsets.shape == (0,):
        offsets = offsets.reshape(0, 3)
    if offsets.shape != (len(i), 3):
        raise ValueError("Expected one Cartesian offset per directed edge.")
    graph = dict(Ra=x, Za=z, N=[n], batch_seg=batch, idx_i=i, idx_j=j, offsets=offsets)
    graph.update(_aux_inputs(data, z))
    return graph


def _embedding_graph(data, scalars, *, build=molecular_graph, index=None):
    """Separate exactly the declared external scalars from the strict geometry parser."""
    if not scalars or not isinstance(data, dict):
        return build(data)
    raw = dict(data)
    extra = {name: raw.pop(name) for name in scalars if name in raw}
    graph = build(raw)
    where = "" if index is None else f" at frame {index}"
    for name, domain in scalars.items():
        if name not in extra:
            raise ValueError(f"Missing embedding input {name}{where}. Supply one value per {domain}.")
        if getattr(extra[name], "grad_fn", None) is not None:
            raise ValueError(f"Expected fixed {name}{where}. This check cannot preserve an upstream gradient graph.")
        value = _real(extra[name], name)
        if ((domain == "atom" and value.shape != (len(graph["Za"]),))
                or (domain == "graph" and value.numel() != 1)):
            raise ValueError(f"Expected one {name} value per {domain}{where}.")
        graph[name] = value.reshape(-1)
    return graph


def _fixed_scope(scalars):
    if not scalars:
        return ""
    return (f" Supplied scalar values for {', '.join(scalars)} are held fixed. "
            "Force checks exclude any coordinate dependence of these inputs.")


def _aux_inputs(data, z):
    """Validate shared fields on graphs and at interpolated contact geometries."""
    import torch

    graph, n = {}, len(z)
    if "cluster_ids" in data:
        labels = _indices(data["cluster_ids"], "cluster_ids")
        if len(labels) != n or labels.min() < 0:
            raise ValueError("Supply one nonnegative cluster_ids index per atom.")
        graph["cluster_ids"] = labels
    for key in ("Q_init_a", "S_init_a"):
        if key in data:
            values = _real(data[key], key)
            if values.shape != (n,):
                raise ValueError(f"Expected one {key} value per atom.")
            graph[key] = values
    if "hoh_o_mask" in data:
        roles = torch.as_tensor(data["hoh_o_mask"], device="cpu")
        if (roles.shape != z.shape or roles.is_complex() or not
                ((roles == 0) | ((roles == 1) & (z == 8))).all()):
            raise ValueError("hoh_o_mask must be binary, match Za and mark only water oxygen atoms.")
        graph["hoh_o_mask"] = roles.bool().clone()
    for key in _GRAPH_INPUTS:
        if key in data:
            value = _real(data[key], key)
            if value.numel() != 1:
                raise ValueError(f"Expected one {key} for the whole graph.")
            graph[key] = value.reshape(1)
    return graph


def model_digest(model, *, parts=None):
    """Include effective lookup values, even on a cold or invalidated cache.

    Static reports can distinguish parameter changes from evaluation-table
    drift without reading large device tensors back to the host twice.
    """
    from ..models.mp.precision_tables import evaluation_buffers

    parameters = list(model.named_parameters())
    items = [*parameters, *evaluation_buffers(model)]
    if parts is None:
        return tensor_digest(items)
    weights, buffers = sha256(), sha256()
    names = {name for name, _ in parameters}
    digest = _tensor_digest(items, lambda name: weights if name in names else buffers)
    parts.update(parameters_sha256=weights.hexdigest(), buffers_sha256=buffers.hexdigest())
    return digest


def tensor_digest(items):
    """Fingerprint actual values, rejecting non-finite weights or numerical tables."""
    return _tensor_digest(items, None)


def _tensor_digest(items, partition):
    import torch

    h = sha256()
    for name, value in sorted(items):
        header = repr((name, tuple(value.shape), str(value.dtype))).encode()
        data = value.detach().cpu().resolve_conj().resolve_neg().contiguous().reshape(-1)
        if (data.is_floating_point() or data.is_complex()) and not torch.isfinite(data).all():
            raise ValueError(f"Non-finite tensor values for {name}.")
        raw = data.view(torch.uint8).numpy()
        h.update(header)
        h.update(raw)
        if partition is not None:
            part = partition(name)
            part.update(header)
            part.update(raw)
    return h.hexdigest()


def edge_multiset_digest(graph, *, input_dtype=None):
    """Check input overlap only. Preserve every directed edge and its image.

    Sort a private view of the normalized CPU graph. Offset bytes break
    ties between parallel edges. With input_dtype, compare the values
    after the model input cast and identify both signs of zero. These
    keys must never select a kernel or replace an ordered input digest.
    """
    import numpy as np
    import torch

    tensors = {k: v for k, v in graph.items() if torch.is_tensor(v)}
    if input_dtype is not None:
        for name, tensor in tensors.items():
            if tensor.is_floating_point():
                x = tensor.detach().to(dtype=input_dtype)
                tensors[name] = x.masked_fill(x == 0, 0.)
    keys = [tensors["idx_j"].numpy(), tensors["idx_i"].numpy()]
    if "offsets" in tensors:
        offsets = tensors["offsets"].detach().contiguous()
        keys.insert(0, offsets.numpy().view(f"V{3 * offsets.element_size()}").reshape(-1))
    order = torch.from_numpy(np.lexsort(keys))
    for key in ("idx_i", "idx_j", "offsets"):
        if key in tensors:
            tensors[key] = tensors[key].index_select(0, order)
    return tensor_digest(tensors.items())
