"""Statically checked, single-assignment programs for message passing.

Ports distinguish real e3nn irreps, full Cartesian tensors, packed STF
coordinates, flat spherical coordinates, global coefficients and edge-local
orders. Degree zero omits the magnetic axis.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import yaml

from ..dataflow import Op
from ..head import OUTPUT_MODES


@dataclass(frozen=True)
class Port:
    domain: str
    irrep: str
    width: int
    coefficients: int | None = None

    @property
    def degree(self):
        # Single-degree harmonics include the rank-six FACTO tower.
        # Port.shape also runs when constructing empty state inside a
        # coordinate VJP. A Python regexp can force a graph break there.
        _require(len(self.irrep) == 2 and self.irrep[0] in "0123456" and self.irrep[1] in "eo",
                 "expected a single irrep, got packed coefficients")
        return int(self.irrep[0])

    @property
    def edge_local(self):
        return self.irrep in ("local", "local_uniform") or self.irrep.startswith(("order:", "grid:local:"))

    @property
    def shape(self):
        if self.irrep == "sphc" or self.irrep.startswith("irreps:"):
            return (self.width,)
        if self.coefficients is not None:
            return (self.coefficients, self.width)
        return (2 * self.degree + 1, self.width) if self.degree else (self.width,)


@dataclass(frozen=True)
class Sphere:
    lmax: int
    mmax: int
    edge_sign: int

    @property
    def global_size(self):
        return (self.lmax + 1) ** 2

    @property
    def local_size(self):
        from ..equivariant.so2.utils import num_so2_components

        return num_so2_components(self.lmax, self.mmax)


@dataclass
class Program:
    ports: dict[str, Port]
    ops: list[Op]
    returns: tuple[str, ...]
    cutoff: float | None
    sphere: Sphere | None = None
    fixed_inputs: tuple[str, ...] = ()
    # Output -> (original operator, parameter path). A rewrite that changes
    # the operator must prove that it still represents a plain affine map.
    affine_paths: dict[str, tuple[str, str]] | None = None

    def describe(self):
        """Keep earlier calibration signatures for programs without fixed inputs."""
        result = asdict(self)
        if not self.fixed_inputs:
            result.pop("fixed_inputs")
        return result


def _require(valid, message):
    if not valid:
        raise ValueError(message)


class _Loader(yaml.SafeLoader):
    modelhub = False

    def compose_mapping_node(self, anchor):
        # Check each literal mapping once, before SafeLoader flattens <<
        # defaults. This also checks unanchored maps used only in a merge.
        node = super().compose_mapping_node(anchor)
        keys = set()
        for key, _ in node.value:
            merge = self.modelhub and key.tag == "tag:yaml.org,2002:merge"
            name = "<<" if merge else self.construct_object(key)
            valid = isinstance(name, str) or self.modelhub and type(name) in (int, float)
            _require(valid and name not in keys, f"non-string or duplicate key {name!r}")
            keys.add(name)
        return node


# PyYAML normally requires a decimal point and a signed exponent. JSON
# serializers also emit values such as 1e-12 and 2.5e3. Keep the resolver
# local to recipe documents and preserve quoted strings.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float", re.compile(r"^-?[0-9]+(?:\.[0-9]+)?[eE][+-]?[0-9]+$"), list("-0123456789")
)


class _ModelhubLoader(_Loader):
    # Accept numeric configuration keys and YAML merge defaults as in training.
    modelhub = True


class _TrainingLoader(_ModelhubLoader):
    # Match training YAML for both named and inline models, including scalars like 1e-6.
    yaml_implicit_resolvers = yaml.SafeLoader.yaml_implicit_resolvers


def load_recipe(path):
    """Load a YAML or JSON recipe document without evaluating Python."""
    return yaml.load(Path(path).read_text(encoding="utf8"), Loader=_Loader)


def check_recipe_placement(entry, ff_id="recipe", *, named=False):
    """Catch an ignored program before the default Core can be selected."""
    scopes = [(entry, "build_params")]
    if isinstance(entry.get("layers"), (list, tuple)):
        scopes.extend((layer, "params") for layer in entry["layers"]
                      if isinstance(layer, dict) and layer.get("name") == "Core")
    for owner, key in scopes:
        options = owner.get(key)
        fields = owner.keys() | (options.keys() if isinstance(options, dict) else set())
        if named:
            _require("recipe" not in fields and not {"blocks", "schedule"} <= fields,
                     f"Use architecture: recipe for an inline program at {ff_id}. "
                     "block_backend: recipe runs the named Core's own template.")
            continue
        _require("recipe" not in owner and not {"schema", "blocks", "schedule"}.intersection(fields),
                 f"Place the inline program under build_params.recipe or Core.params.recipe at {ff_id}.")


def modelhub_entry(config, ff_id="FF01", *, allow_named=False):
    """Select a Modelhub pipeline, or return None for a standalone program.

    Recipe template consumers require an inline recipe. Inspection and
    calibration also accept ordinary presets, including omitted defaults.
    """
    if (isinstance(config, dict) and "architecture" in config
            and set(config) <= {"architecture", "layers", "build_params", "active", "suffix", "loss",
                                "recipe", "schema", "blocks", "schedule"}):
        # A single, self-contained layer stack has no other IDs.
        config = {"Modelhub": {"internal_FFs": {"FF01": config}}}
    if not isinstance(config, dict) or "Modelhub" not in config:
        _require(not allow_named or ff_id == "FF01", "--ff requires a Modelhub document")
        return None
    hub = config["Modelhub"]
    _require(isinstance(hub, dict), "Modelhub must be a mapping")
    try:
        # Source-only proofs must inspect the same ID as ModelHub._init_models.
        fields = {**hub.get("internal_FFs", {}), **hub.get("external_FFs", {})}
        entry = fields[ff_id]
    except (KeyError, TypeError) as error:
        raise ValueError(f"expected Modelhub force field {ff_id!r} (select an ID with --ff)") from error
    _require(
        isinstance(entry, dict) and isinstance(entry.get("architecture"), str),
        f"expected a Modelhub architecture at {ff_id}",
    )
    # The preset registry is case-insensitive. Match it before deciding
    # which scalar resolver and required fields apply to this entry.
    from ...presets import get_architecture

    try:
        recipe = get_architecture(entry["architecture"]).name == "recipe"
    except NotImplementedError:
        if allow_named:  # A third-party entry can be read before its factory is registered.
            return entry
        recipe = False
    _require(recipe or allow_named, f"expected a Modelhub recipe pipeline at {ff_id}")
    check_recipe_placement(entry, ff_id, named=not recipe)
    if not recipe:
        return entry
    params = entry.get("build_params")
    if params is None:
        from ...presets.recipe import DEFAULT_BUILD_PARAMS

        params = DEFAULT_BUILD_PARAMS.copy()
    _require(isinstance(params, dict), f"expected Modelhub build_params at {ff_id}")
    return dict(entry, architecture="recipe", build_params=params)


def load_model_document(path, ff_id="FF01"):
    """Read an ordinary Modelhub configuration or a strictly typed recipe.

    Named configurations follow the YAML conventions used for training,
    including merge keys and numeric keys in unrelated data settings.
    All files reject duplicate keys. Standalone recipes require string keys.
    """
    text = Path(path).read_text(encoding="utf8")
    document = yaml.load(text, Loader=_TrainingLoader)
    entry = modelhub_entry(document, ff_id, allow_named=True)
    if entry is None:
        return yaml.load(text, Loader=_Loader), None
    if entry["architecture"] == "recipe" and Path(path).suffix.lower() == ".json":
        document = yaml.load(text, Loader=_ModelhubLoader)
        entry = modelhub_entry(document, ff_id, allow_named=True)
    return document, entry


def _name(value):
    return isinstance(value, str) and re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", value)


def _positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def _width(value, channels):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch("([1-9][0-9]*)?C", value):
        return int(value[:-1] or 1) * channels
    raise ValueError(f"invalid channel width {value!r}")


def _infer(op, operands, literal, count):
    if op == "harmonics":
        _require(type(literal) is int and 1 <= literal <= 6, "expected degree 1..6")
        return Port("edge", f"{literal}{'o' if literal % 2 else 'e'}", 1)
    a = operands[0]
    _require(all(p.domain != "parameter" for p in operands), f"{op} cannot consume a parameter")
    _require(all(p.irrep not in ("index", "mask") for p in operands), f"{op} cannot consume neighborhood metadata")
    _require(all(p.irrep != "frame" for p in operands), f"{op} cannot consume a local frame")
    if any(p.irrep.startswith("irreps:") for p in operands):
        _require(op in _DOMAINS or op == "add", f"{op} cannot mix packed irreps")
    if any(p.irrep == "sphc" for p in operands):
        _require(op in _DOMAINS or op == "add", f"{op} cannot mix sphc coefficients")
    if op == "split":
        _require(a.width % count == 0, f"cannot split {a.width} channels into {count} equal parts")
        return replace(a, width=a.width // count)
    if op in ("linear", "linear_no_bias", "axial_linear"):
        _require(op != "linear" or a.irrep == "0e" or a.irrep.startswith("grid:"), "bias requires 0e or a grid")
        if op == "axial_linear":
            _require(a.domain == "edge" and a.degree, "axial_linear needs a non-scalar edge feature")
        return replace(a, width=literal)
    if op in ("silu", "shifted_softplus", "softmax_receiver"):
        _require(a.irrep == "0e" or (op != "softmax_receiver" and a.irrep.startswith("grid:")), f"{op} needs 0e")
        _require(op != "softmax_receiver" or a.domain == "edge", "softmax_receiver needs edges")
        return a
    if op == "norm":
        _require(
            ((a.irrep.startswith("stf:") or a.degree) and _positive(literal))
            or (a.irrep == "1o" and literal == "l1"),
            "norm needs a non-scalar and positive squared epsilon",
        )
        return Port(a.domain, "0e", a.width)
    if op in _DOMAINS:
        src, dst = _DOMAINS[op]
        _require(
            not a.edge_local,
            "edge-local orders require rotate_inv before changing graph domain",
        )
        _require(a.domain == src or (op == "sender" and a.domain == "source"), f"{op} needs {src} features")
        return replace(a, domain=dst)
    if op == "transport_sum":
        _require(
            a.domain == "node" and a.irrep == "1o" and operands[1] == operands[2] == Port("edge", "0e", a.width),
            "transport_sum needs a polar node vector and two matching edge gates",
        )
        return a
    b = operands[1]
    _require(a.domain == b.domain, f"cannot combine {a.domain} and {b.domain}")
    if op == "add":
        _require(a == b, f"add requires identical ports, got {a} and {b}")
        return a
    if op == "concat":
        _require(a.irrep == b.irrep, "concat requires identical irreps")
        return replace(a, width=a.width + b.width)
    _require(a.width == b.width or 1 in (a.width, b.width), "incompatible channel widths")
    width = max(a.width, b.width)
    if op == "mul":
        if a.irrep.startswith("grid:"):
            _require(a == b, "pointwise multiplication needs identical grids and widths")
            return a
        _require(a.irrep == "0e", "first factor must be a 0e gate")
        return replace(b, width=width)
    if op == "dot":
        _require(
            a.irrep == b.irrep and (
                a.irrep in ("matrix", "stf_matrix", "sphere")
                or a.irrep.startswith(("stf:", "polynomial:", "polynomial_degree:"))
                or a.degree
            ),
            "dot needs two matching non-scalar irreps",
        )
        return Port(a.domain, "0e", width)
    if op == "couple":
        _require(
            type(literal) is int and abs(a.degree - b.degree) <= literal <= min(4, a.degree + b.degree),
            f"invalid coupling of {a.irrep} and {b.irrep} to degree {literal}",
        )
        parity = "e" if a.irrep[1] == b.irrep[1] else "o"
        return Port(a.domain, f"{literal}{parity}", width)
    raise ValueError(f"unknown operation {op!r}")


_DOMAINS = {
    "sender": ("node", "edge"),
    "receiver": ("node", "edge"),
    "sum_receiver": ("edge", "node"),
    "sum_sender": ("edge", "node"),
    "mean_receiver": ("edge", "node"),
    "incoming": ("edge", "triplet"),
    "outgoing": ("edge", "triplet"),
    "sum_triplets": ("triplet", "edge"),
}
_ARITY = {
    **dict.fromkeys((*_DOMAINS, "silu", "shifted_softplus", "softmax_receiver", "split"), 1),
    **dict.fromkeys(("add", "mul", "concat", "dot"), 2),
    "transport_sum": 3,
}
_WITH_LITERAL = {"linear": 1, "linear_no_bias": 1, "axial_linear": 1, "harmonics": 0, "couple": 2, "norm": 1}


def _instruction(line, ports, spec, sphere):
    _require(isinstance(line, list) and len(line) >= 3, "expected [output, operation, ...]")
    names, kind, *inputs = line
    channels = spec["channels"]
    _require(isinstance(kind, str), "expected an operation name")
    if kind == "matrix_product":
        _require(
            spec.get("equivariance_group") == "SO(3)",
            "matrix_product requires equivariance_group: SO(3), use anticommutator or matrix_square for O(3)",
        )
    if kind not in ("row_gather", "node_sum", "row_sum", "row_residual", "angular_bilinear"):
        _require(
            not any(isinstance(key, str) and key in ports and ports[key].irrep.startswith("rows:") for key in inputs),
            f"{kind} cannot consume row indices",
        )
    for key in inputs:
        if isinstance(key, str) and key in ports and ports[key].domain == "operator":
            if key == "spin_frame":
                _require(kind == "spin_convolution", f"{kind} cannot consume spin_frame")
            elif key == "slot_graph":
                from .biknn import GRAPH_OPS

                _require(kind in GRAPH_OPS, f"{kind} cannot consume slot_graph")
            else:
                _require(kind == "multipole_field", f"{kind} cannot consume a multipole operator")
    extended = kind not in _ARITY and kind not in _WITH_LITERAL
    _require(not extended or spec["schema"] == 2, f"unknown operation {kind!r}")
    if kind in ("split", "split_widths", "head_split"):
        _require(isinstance(names, list) and len(names) >= 2, "split needs at least two output names")
    elif kind == "so3_linear" and isinstance(names, list):
        _require(len(names) == 2, "tied so3_linear needs two output names")
    elif kind not in (
        "multipole_field",
        "site_vectors",
        "site_neighbors",
        "slot_split",
        "vector_norm",
        "coupled_rms",
        "tensor_rms",
        "split_degrees",
        "cartesian_harmonics",
        "matrix_split",
        "vector_tensor_invariants",
        "so2_linear",
        "so2_uv",
        "so2_split",
        "irreps_gate",
        "irreps_unpack",
        "irreps_bilinear_split",
    ) or not isinstance(names, list):
        names = [names]
    _require(names, "expected an output name")
    for name in names:
        _require(
            _name(name) and name not in ports and name not in ("v", "x"), f"invalid or duplicate name {name!r}"
        )
    _require(len(set(names)) == len(names), "duplicate split output")
    if extended:
        from .v2 import instruction

        return instruction(names, kind, inputs, ports, channels, sphere, spec.get("sphc"), spec.get("biknn"),
                           angle_views=spec.get("angle_views"))
    literal = None
    if spec["schema"] == 2 and kind == "softmax_receiver" and len(inputs) == 2:
        literal = inputs.pop()
        _require(
            isinstance(literal, dict)
            and set(literal) in ({"eps", "detach_max"}, {"clamp_min", "detach_max"})
            and _positive(literal.get("eps", literal.get("clamp_min")))
            and type(literal["detach_max"]) is bool,
            "softmax_receiver needs positive eps or clamp_min and boolean detach_max",
        )
    if kind in _WITH_LITERAL:
        literal = inputs.pop()
        if spec["schema"] == 2 and kind in ("linear", "linear_no_bias") and isinstance(literal, dict):
            _require(
                (set(literal) == {"width", "gain"} and _positive(literal["gain"]))
                or (set(literal) == {"width", "init"} and literal["init"] in ("torch", "identity", "he_orthogonal"))
                or (
                    kind == "linear"
                    and set(literal) == {"width", "init", "bias"}
                    and literal["init"] in ("zero", "torch")
                    and type(literal["bias"]) in (float, int)
                    and math.isfinite(literal["bias"])
                ),
                "linear needs width and positive Xavier gain or init: torch, identity, he_orthogonal or zero with bias",
            )
            literal = {**literal, "width": _width(literal["width"], channels)}
        elif kind in ("linear", "linear_no_bias", "axial_linear"):
            literal = _width(literal, channels)
    _require(len(inputs) == _ARITY.get(kind, _WITH_LITERAL.get(kind)), f"wrong operand count for {kind}")
    for key in inputs:
        _require(isinstance(key, str) and key in ports, f"undefined input {key!r}")
    inferred = literal
    if kind in ("linear", "linear_no_bias") and isinstance(literal, dict):
        inferred = literal["width"]
        if literal.get("init") == "identity":
            _require(inferred == ports[inputs[0]].width, "identity initialization requires a square map")
    port = _infer(kind, [ports[key] for key in inputs], inferred, len(names))
    ports.update(dict.fromkeys(names, port))
    return Op(tuple(names), kind, tuple(inputs), literal)


def _instructions(lines, schema):
    """Expand one level of reusable sequences in the surrounding block's scope."""
    _require(isinstance(lines, list), "ops must be a list")
    for index, line in enumerate(lines):
        position = f"ops[{index}]"
        if schema == 2 and isinstance(line, dict):
            _require(
                set(line) == {"sequence"} and isinstance(line["sequence"], list) and line["sequence"],
                f"{position} needs a nonempty instruction sequence",
            )
            for offset, item in enumerate(line["sequence"]):
                yield f"{position}.sequence[{offset}]", item
        else:
            yield position, line


def _checked_op(line, ports, spec, sphere, ops):
    op = _instruction(line, ports, spec, sphere)
    if op.kind in ("tempered", "layer_norm") and isinstance(op.literal, dict) and "share" in op.literal:
        key = op.literal["share"]
        first = next((item for item in ops if item.kind == op.kind and item.name == key), None)
        options = first.literal if first else None
        if not isinstance(options, dict):
            options = {} if options is None else {"eps": options}
        _require(first is not None and "share" not in options and ports[key].width == ports[op.name].width,
                 f"share requires an earlier {op.kind} definition with the same width")
        # Keep the definition on each use so that an extracted subprogram
        # can still materialize its parameter owner if the first call is dead.
        op = replace(op, literal={**options, "share": key})
    return op


def _program(body, state, spec, sphere, fixed):
    _require(
        isinstance(body, dict) and set(body) in ({"ops", "returns"}, {"ops", "returns", "cutoff"}),
        "expected ops, returns and optional cutoff",
    )
    cutoff = body.get("cutoff")
    if "cutoff" in body:
        _require(_positive(cutoff) and cutoff <= spec["cutoff"], "block cutoff exceeds short-range graph")
        _require(
            all(p.domain == "node" for p in state.values()),
            "subgraphs cannot carry edge or triplet state across graph boundaries",
        )
    ports = {
        **state,
        **fixed,
        "window": Port("edge", "0e", 1),
        "direction": Port("edge", "1o", 1),
    }
    ops = []
    # Bind optional geometry on a free reference. Earlier recipes may use
    # these names for their own values or have cached program signatures.
    geometry = {
        "bond_direction": Port("edge", "1o", 1),
        "bond_length": Port("edge", "0e", 1),
        "bond_vector": Port("edge", "1o", 1),
        "total_charge": Port("node", "0e", 1),
    }
    for position, line in _instructions(body["ops"], spec["schema"]):
        try:
            if spec["schema"] == 2 and isinstance(line, list):
                for key, port in geometry.items():
                    if key not in ports and key in line[2:]:
                        ports[key] = port
                        fixed = {**fixed, key: port}
            op = _checked_op(line, ports, spec, sphere, ops)
            ops.append(op)
        except ValueError as exc:
            raise ValueError(f"{position} {line!r} — {exc}") from exc
    result = body["returns"]
    if isinstance(result, dict):
        _require(result.keys() == state.keys(), f"returns must bind {list(state)}")
        result = [result[key] for key in state]
    else:
        _require(
            set(state) <= {"x", "v"} and isinstance(result, list) and len(result) == len(state),
            f"expected returns for {list(state)}",
        )
    for key, value in zip(state, result):
        _require(isinstance(value, str) and value in ports, f"undefined output {value!r}")
        _require(ports[value] == state[key], f"return {key} requires {state[key]}, got {ports[value]}")
    if "site_bounds" in spec or any(op.kind.startswith("site_") for op in ops):
        from .sites import check_bounds

        check_bounds(spec, state, ops, fixed, result, cutoff or spec["cutoff"])
    used = set(result).union(*(op.inputs for op in ops))
    if cutoff is not None:
        full_graph = {k for k, p in fixed.items() if p.domain != "node" and k != "rbf" and k not in geometry}
        _require(not used.intersection(full_graph), "full-graph inputs cannot be used on a subgraph")
    unused = [op.name for op in ops if used.isdisjoint(op.outputs)]
    _require(not unused, f"unused results {unused}")
    fixed_inputs = tuple(k for k in fixed if k != "rbf" and k in used)
    if any(op.kind == "edge_reverse" for op in ops):
        _require(cutoff is None, "edge_reverse requires the main edge graph")
        fixed_inputs += ("_reverse",)
    if any(op.kind == "species_mlp" for op in ops):
        fixed_inputs += ("_element_groups",)
    if any(op.kind == "axial_product" for op in ops):
        _require("node_position" in fixed, "axial_product requires a neighborhood with centered node positions")
        fixed_inputs += ("_axial_frame",)
    if any(
        op.kind == "species_linear"
        or (op.kind == "species" and op.literal["endpoint"] == "node")
        or (
            op.kind in ("irreps_symmetric", "irreps_fc") and len(op.inputs) == 2
            and op.inputs[1] == "attributes" and "element_types" in spec
        )
        for op in ops
    ):
        fixed_inputs += ("_atomic_numbers",)
    if "fragments" in spec:
        from .fragments import INDEX

        fixed_inputs += tuple(dict.fromkeys(INDEX[op.kind] for op in ops if op.kind in INDEX))
        if (
            "_membership" in fixed_inputs
            and "fragment_position" in fixed
            and "fragment_position" not in fixed_inputs
        ):
            fixed_inputs += ("fragment_position",)
    return Program(ports, ops, tuple(result), cutoff, sphere, fixed_inputs)


def check_recipe(spec):
    """Validate the complete program before creating any trainable parameters."""
    required = {"schema", "channels", "num_rbf", "cutoff", "edge_convention", "vectors", "blocks", "schedule"}
    _require(isinstance(spec, dict), "recipe must be a mapping")
    _require(required <= spec.keys(), f"missing recipe fields {required - spec.keys()}")
    _require(type(spec["schema"]) is int and spec["schema"] in (1, 2), "expected schema 1 or 2")
    if "clouds" in spec:
        from .clouds import check_clouds

        return check_clouds(spec, required)
    extra = set(spec) - required - {"state", "output_mode"}
    sphere = None
    if spec["schema"] == 2:
        from .v2 import check_options

        extra -= {
            "equivariance_group",
            "site_bounds",
            "bond_graph",
            "edge_views",
            "angle_views",
            "torsion_views",
            "roles",
            "sphere",
            "sphere_backend",
            "rotation_type",
            "inverse_rescale",
            "harmonics_sign",
            "normalize_harmonics",
            "element_types",
            "fragments",
            "neighbors",
            "biknn",
            "sphc",
            "vector_channels",
            "sphere_channels",
            "window_kind",
            "window_input",
            "edge_set",
            "spin_grid",
            "window_exponent",
            "window_cutoff",
            "output_state",
            "triplets",
            "multipoles",
            "radial_inputs",
            "readout",
            "embedding_inputs",
            "add_embeddings",
            "output_field",
            "isolated_references",
            "local_frame",
            "output_features",
        }
        sphere = check_options(spec)
    _require(not extra, f"unknown recipe fields {extra}")
    _require(spec.get("equivariance_group", "O(3)") in ("O(3)", "SO(3)"), "equivariance_group must be O(3) or SO(3)")
    c = spec["channels"]
    _require(
        type(c) is int
        and c > 0
        and type(spec["num_rbf"]) is int
        and spec["num_rbf"] >= 1
        and _positive(spec["cutoff"]),
        "invalid recipe dimensions",
    )
    _require(spec.get("edge_set", "sr") in ("sr", "lr"), "edge_set must be sr or lr")
    if spec.get("edge_set") == "lr":
        _require(spec.get("window_input") != "cutoff_values_sr",
                 "the original edge list cannot use the short-range cutoff_values_sr")
    _require(spec["edge_convention"] in ("receiver_i", "swap"), "invalid edge_convention")
    _require(spec.get("output_mode", "feature") in OUTPUT_MODES, "invalid output_mode")
    _require(type(spec["vectors"]) is bool, "vectors must be boolean")
    fixed = {"rbf": Port("edge", "0e", spec["num_rbf"])}
    if spec["schema"] == 2:
        from .v2 import geometry_ports

        fixed = geometry_ports(spec)
    state = {"x": Port("node", "0e", c)}
    if "atom_embedding" in spec.get("embedding_inputs", {}):
        state["x"] = fixed["atom_embedding"]
    additions = spec.get("add_embeddings", [])
    _require(
        isinstance(additions, list)
        and all(
            _name(k) and k.endswith("_embedding") and k not in ("atom_embedding", "edge_embedding")
            for k in additions
        )
        and len(set(additions)) == len(additions)
        and not ("edge_embedding" in fixed and "atom_embedding" not in fixed and additions)
        and all(key not in fixed or fixed[key] == state["x"] for key in additions),
        "add_embeddings needs distinct compatible atom embedding fields",
    )
    _require(
        not state["x"].irrep.startswith("irreps:") or sphere is None,
        "sphere initialization requires scalar atom_embedding",
    )
    if "vector_channels" in spec:
        _require(spec["vectors"] and type(spec["vector_channels"]) is int and spec["vector_channels"] > 0,
                 "vector_channels requires vectors and a positive width")
    if spec["vectors"]:
        state["v"] = Port("node", "1o", spec.get("vector_channels", c))
    if "sphere_channels" in spec:
        _require(sphere and type(spec["sphere_channels"]) is int and spec["sphere_channels"] > 0,
                 "sphere_channels requires sphere and a positive width")
    if sphere:
        state["s"] = Port("node", "sphere", spec.get("sphere_channels", c), sphere.global_size)
    if "sphc" in spec:
        state["chi"] = replace(fixed["sh"], domain="node")
    extra = spec.get("state", {})
    _require(isinstance(extra, dict) and all(_name(k) for k in extra), "state needs named ports")
    for name in sorted(extra):
        item = extra[name]
        if spec["schema"] == 2 and isinstance(item, dict) and set(item) == {"domain", "irreps"}:
            from .irreps import _packed, _target

            _require(name not in state and name not in fixed and name not in ("x", "v", "window", "direction")
                     and item["domain"] in ("node", "edge"), f"invalid packed state port {name!r}")
            state[name] = _packed(item["domain"], _target(item["irreps"], c))
            continue
        _require(
            name not in state
            and name not in fixed
            and name not in ("x", "v", "rbf", "window", "direction")
            and isinstance(item, dict)
            and set(item) == {"domain", "irrep", "width"}
            and (
                item["domain"] in ("node", "edge", "triplet")
                or (item["domain"] == "slot" and item["irrep"] == "0e" and "biknn" in spec)
                or (item["domain"] in ("bond", "bond_angle") and "bond_graph" in spec)
                or (isinstance(item["domain"], str) and any(
                    item["domain"].startswith(prefix) and item["domain"][len(prefix):] in spec.get(key, {})
                    for prefix, key in (("edges:", "edge_views"), ("angles:", "angle_views"), ("torsions:", "torsion_views"))
                ))
                or (item["domain"] == "fragment_edge" and any(p.domain == "fragment_edge" for p in fixed.values()))
                or (item["domain"] in ("neighbor", "fragment_neighbor") and item["domain"] + "_source" in fixed)
            )
            and isinstance(item["irrep"], str)
            and (
                re.fullmatch("[0-6][eo]", item["irrep"])
                or (spec["schema"] == 2 and re.fullmatch("cartesian:[2-6]", item["irrep"]))
                or (spec["schema"] == 2 and item["irrep"] in ("matrix", "stf_matrix"))
                or (spec["schema"] == 2 and re.fullmatch("stf:[2-4]", item["irrep"]))
                or (spec["schema"] == 2 and re.fullmatch("polynomial:[1-4]", item["irrep"]))
                or (spec["schema"] == 2 and re.fullmatch("polynomial_degree:[2-4]", item["irrep"]))
                or (item["domain"] == "node" and sphere is not None and item["irrep"] == "sphere")
            ),
            f"invalid state port {name!r}",
        )
        width = item["width"]
        if spec["schema"] == 2 and isinstance(width, str) and re.fullmatch(r"([1-9][0-9]*)?C\+R", width):
            width = _width(width[:-2], c) + fixed["rbf"].width
        size = sphere.global_size if item["irrep"] == "sphere" else None
        if item["irrep"] in ("matrix", "stf_matrix"):
            size = 9
        if item["irrep"].startswith("cartesian:"):
            size = 3 ** int(item["irrep"].split(":")[1])
        if item["irrep"].startswith(("stf:", "polynomial_degree:")):
            size = 2 * int(item["irrep"].split(":")[1]) + 1
        if item["irrep"].startswith("polynomial:"):
            from ..basis.angular import angular_dim

            size = angular_dim(int(item["irrep"].split(":")[1]))
        state[name] = Port(item["domain"], item["irrep"], _width(width, c), size)
    source = spec.get("output_state", "x")
    edge_output = spec.get("output_field") == "edge_feature"
    if "output_field" in spec:
        _require(edge_output, "output_field must be edge_feature")
    valid_source = _name(source) and source not in {"scalar", "equi"} and source in state
    if edge_output:
        _require(
            valid_source
            and state[source].domain == "edge"
            and state[source].irrep == "0e"
            and spec.get("output_mode", "feature") == "feature"
            and "readout" not in spec
            and "output_features" not in spec,
            "edge_feature requires a scalar edge output_state in feature mode",
        )
    else:
        _require(
            valid_source
            and state[source].domain == "node"
            and (
                state[source].irrep == "0e"
                or (
                    (state[source].irrep == "sphere" or (source in extra and state[source].irrep.startswith("irreps:")))
                    and spec.get("output_mode", "feature") in ("feature", "layers")
                    and "readout" not in spec
                )
            ),
            "output_state must be a scalar node state or a sphere or packed irreps with a feature head (scalar and equi are reserved)",
        )
    if "readout" in spec:
        from .residual import check_readout

        _require("output_mode" not in spec, "choose either readout or output_mode")
        check_readout(spec["readout"], state[source].width)
    if "output_features" in spec:
        outputs = spec["output_features"]
        _require("readout" not in spec, "output_features requires a feature head")
        _require(isinstance(outputs, dict) and outputs, "output_features must map feature names to states")
        for field, key in outputs.items():
            feature = (
                _name(field)
                and field.endswith("_feature")
                and field not in ("atom_feature", "atom_vector_feature", "atom_sphere_feature")
            )
            if isinstance(key, dict):
                _require(
                    set(key) == {"state", "reduce"} and key["reduce"] == "sum",
                    "output_features reduction requires state and reduce: sum",
                )
                source_key = key["state"]
                _require(
                    _name(source_key)
                    and source_key in state
                    and state[source_key].domain == "node"
                    and (state[source_key].irrep == "1o" or (feature and state[source_key].irrep == "0e"))
                    and (feature or field == "latent_force"),
                    "output_features channel sum needs a scalar or polar vector node state and a distinct output field",
                )
                continue
            if field == "charge_channels":
                _require(
                    _name(key) and key in extra and state[key].domain == "node" and state[key].irrep == "0e",
                    "charge_channels needs a scalar node state",
                )
                continue
            if field == "atom_feature_charge":
                _require(
                    _name(key) and key in extra and state[key] == state[source] and state[key].irrep == "0e"
                    and spec.get("output_mode", "feature") == "feature",
                    "atom_feature_charge must select scalar node features of the readout width",
                )
                continue
            if field == "atom_vector_feature":
                _require(
                    _name(key)
                    and key in extra
                    and state[key].domain == "node"
                    and ((spec["vectors"] and state[key].irrep == "1o")
                         or (state[key].irrep == "polynomial:2" and "atom_l2_feature" not in outputs)),
                    "atom_vector_feature must select a polar vector node state or a polynomial:2 node state "
                    "that supplies both vector and degree-two outputs",
                )
                continue
            _require(
                feature and _name(key) and key in extra and state[key].domain == "node",
                "output_features needs a distinct *_feature field and an auxiliary node state",
            )
    blocks, schedule = spec["blocks"], spec["schedule"]
    _require(
        isinstance(blocks, dict)
        and blocks
        and isinstance(schedule, list)
        and all(_name(k) for k in schedule)
        and set(blocks) == set(schedule),
        "schedule must use exactly the declared blocks",
    )
    programs = {}
    # First use fixes parameter indices even when a YAML writer sorts mapping keys.
    for name in dict.fromkeys(schedule):
        try:
            if "roles" in spec:
                from .roles import program

                programs[name] = program(blocks[name], state, spec, sphere, fixed)
            else:
                programs[name] = _program(blocks[name], state, spec, sphere, fixed)
        except ValueError as exc:
            raise ValueError(f"blocks.{name} — {exc}") from exc
    if "spin_grid" in spec:
        _require(all(p.cutoff is None for p in programs.values()), "spin_grid cannot use block cutoffs")
        _require(any("spin_frame" in p.fixed_inputs for p in programs.values()), "spin_grid needs spin_convolution")
    if "isolated_references" in spec:
        _require(type(spec["isolated_references"]) is bool, "isolated_references must be boolean")
    if spec.get("isolated_references"):
        # Only the scalar embeddings and the initial zero fields receive
        # disconnected copies. Graph-wide attention and external node
        # metadata would also need a matching second set of graph IDs.
        unsupported = {
            "sphere", "spin_grid", "sphc", "fragments", "neighbors", "biknn", "embedding_inputs", "multipoles",
            "element_types", "local_frame",
        }
        external = {"performer", "euclidean_attention", "species_linear", "species_mlp", "graph_softmax", "graph_drop_path"}
        _require(
            spec.get("output_mode") == "layers"
            and not spec["vectors"]
            and unsupported.isdisjoint(spec)
            and "isolated_atom_feature" not in spec.get("output_features", {})
            and all("total_charge" not in program.fixed_inputs for program in programs.values())
            and all(
                op.kind not in external and not (op.kind == "species" and op.literal["endpoint"] == "node")
                for program in programs.values() for op in program.ops
            ),
            "isolated_references requires local message passing and scalar layer outputs",
        )
    return state, programs
