"""Type rules for packed spherical tensors and attention on sparse edges."""

from dataclasses import replace
import math

from .ir import Op, Port, Sphere, _name, _positive, _require, _width
from . import focus as focus_ops
from . import conditioning, moments, polar, roles
from . import biknn, directional
from . import line, sites, spin
from . import axial, density, fragments, ladder, neighbors, pair, powers, recouple, rotary, sphere_nn, stf, vector
from . import cartesian_moments, descriptor, matrix, polynomial


def _integer(value):
    return type(value) is int and value > 0


def geometry_ports(spec):
    """Read-only fields shared by all blocks on the original graph."""
    radial = spec["num_rbf"]
    ports = {"rbf": Port("edge", "0e", radial)}
    if "spin_grid" in spec:
        ports["spin_frame"] = spin.frame(spec)
    if "biknn" in spec:
        ports.update(biknn.ports(spec))
    if "fragments" in spec and not neighbors.bounded(spec):
        ports.update(fragments.ports(spec["fragments"]))
    if "element_types" in spec:
        _require(_integer(spec["element_types"]), "element_types needs a positive vocabulary size")
        ports["attributes"] = Port("node", "0e", spec["element_types"])
    if "local_frame" in spec:
        frame = spec["local_frame"]
        _require(
            isinstance(frame, dict)
            and set(frame) == {"center", "eps"}
            and frame["center"] in ("molecule", "neighbors")
            and _positive(frame["eps"]),
            "local_frame needs center molecule or neighbors and positive eps",
        )
        ports["frame_direction"] = Port("edge", "1o", 1)
        ports["edge_frame"] = Port("edge", "frame", 3, 3)
        if frame["center"] == "molecule":
            ports["node_frame"] = Port("node", "frame", 3, 3)
    embeddings = spec.get("embedding_inputs", {})
    _require(isinstance(embeddings, dict), "embedding_inputs must map field names to widths")
    for key, width in embeddings.items():
        if key == "edge_harmonics":
            from .irreps import _packed, _target

            _require(isinstance(width, dict) and set(width) == {"irreps"}, "edge_harmonics requires irreps")
            ports[key] = _packed("edge", _target(width["irreps"], spec["channels"]))
            continue
        if key == "edge_radial_features":
            _require("sphere" in spec, "edge_radial_features needs a sphere")
            size = _width(width, spec["channels"]) * (spec["sphere"]["lmax"] + 1)
            ports[key] = Port("edge", "0e", size)
            continue
        if key in ("graph_state", "electronic_state"):
            _require(type(width) is int and width == (3 if key == "graph_state" else 4),
                     "graph_state needs width 3 and electronic_state needs width 4")
            ports[key] = Port("node", "0e", width)
            continue
        _require(_name(key) and key.endswith("_embedding"), "expected an *_embedding field")
        if key == "atom_vector_embedding":
            irrep = "1o"
            if isinstance(width, dict):
                _require(set(width) == {"irrep", "width"} and width["irrep"] in ("1o", "polynomial:2"),
                         "atom_vector_embedding requires a width and 1o or polynomial:2")
                irrep, width = width["irrep"], width["width"]
            ports[key] = Port("node", irrep, _width(width, spec["channels"]), 8 if irrep == "polynomial:2" else None)
            continue
        if key == "edge_embedding":
            ports[key] = Port("edge", "0e", _width(width, spec["channels"]))
            continue
        if isinstance(width, dict):
            from .irreps import _packed, _target

            _require(set(width) == {"irreps"}, "expected an embedding width or irreps layout")
            ports[key] = _packed("node", _target(width["irreps"], spec["channels"]))
            continue
        size = _width(width, spec["channels"])
        _require(key != "atom_embedding" or size == spec["channels"], "atom_embedding must have width C")
        ports[key] = Port("node", "0e", size)
    if "multipoles" in spec:
        options = spec["multipoles"]
        _require(
            isinstance(options, dict) and set(options) - {"charges", "backend", "switch_width"} == {"cutoff"}
            and _positive(options["cutoff"]) and type(options.get("charges", False)) is bool
            and type(options.get("switch_width", 0)) in (int, float)
            and 0 <= options.get("switch_width", 0) <= options["cutoff"]
            and options.get("backend", "auto") in ("auto", "dense", "sparse"),
            "multipoles needs a positive cutoff, 0 <= switch_width <= cutoff, optional boolean charges "
            "and auto, dense or sparse backend",
        )
        components = 4 if options.get("charges") else 3
        ports["field_operator"] = Port("operator", f"multipole:{components}", 1)
    if "sphc" in spec:
        ports["sh"] = Port("edge", "sphc", sum(2 * d + 1 for d in spec["sphc"]["degrees"]))
    if "triplets" in spec:
        t = spec["triplets"]
        _require(
            isinstance(t, dict) and t.get("kind") in ("path", "receiver", "line_graph"),
            "expected path, receiver or line_graph triplets",
        )
        receiver = t["kind"] == "receiver"
        keys = {"kind", "basis"} | (
            {"cutoff", "window_exponent", "include_self", "strict", "exclude_same_sender"} if receiver else set()
        )
        if t["kind"] == "line_graph":
            keys.add("backtracking")
            _require(type(t.get("backtracking", False)) is bool, "triplets.backtracking must be boolean")
        _require(set(t) <= keys, "invalid triplet options")
        for flag in ("include_self", "strict", "exclude_same_sender"):
            _require(type(t.get(flag, False)) is bool, f"triplets.{flag} must be boolean")
        if "cutoff" in t:
            _require(_positive(t["cutoff"]) and t["cutoff"] <= spec["cutoff"], "invalid triplet cutoff")
        if "window_exponent" in t:
            _require(_integer(t["window_exponent"]), "invalid triplet window exponent")
            ports["triplet_window"] = Port("triplet", "0e", 1)
        if "basis" in t and t["kind"] == "line_graph":
            basis = t["basis"]
            _require(
                isinstance(basis, dict) and set(basis) == {"kind", "width"}
                and basis["kind"] == "gaussian_cosine" and _integer(basis["width"]) and basis["width"] >= 2,
                "gaussian_cosine needs at least two centers",
            )
            ports["angular"] = Port("triplet", "0e", basis["width"])
        elif "basis" in t:
            basis = t["basis"]
            expected = "zonal" if receiver else "spherical_bessel"
            fields = {"kind", "degrees"} if receiver else {"kind", "degrees", "exponent"}
            if receiver and isinstance(basis, dict) and basis.get("kind") == "zonal" and "radial" in basis:
                fields.add("radial")
                _require(_name(basis["radial"]), "zonal radial must name an auxiliary radial input")
            _require(
                isinstance(basis, dict)
                and set(basis) == fields
                and (basis["kind"] == expected or (receiver and basis["kind"] == "legendre"))
                and _integer(basis["degrees"])
                and (receiver or _integer(basis["exponent"]))
                and radial <= 64,
                f"invalid {expected} triplet basis",
            )
            legendre = basis["kind"] == "legendre"
            width = basis["degrees"] if legendre else radial * basis["degrees"]
            ports["angular"] = Port("triplet", "0e", width)
            if legendre:
                ports["triplet_target"] = Port("triplet", "rows:edge", 1)
            elif receiver and "radial" not in basis:
                # The external basis has one bank of radial functions per degree.
                ports["rbf"] = Port("edge", "0e", width)
    if "neighbors" in spec or neighbors.bounded(spec):
        # Padded rows gather the actual primary expansion, including all
        # degrees of a zonal spherical Bessel basis.
        ports.update(neighbors.ports(spec, ports["rbf"].width))
    additional = spec.get("radial_inputs", [])
    _require(isinstance(additional, list), "radial_inputs must be a list")
    for entry in additional:
        _require(
            isinstance(entry, dict)
            and set(entry) == {"name", "width"}
            and _name(entry["name"])
            and entry["name"] not in ports
            and ("sphc" not in spec or entry["name"] != "chi")
            and entry["name"] not in ("x", "v", "s", "rbf", "window", "direction", "angular", "triplet_window")
            and _integer(entry["width"]),
            "expected a unique radial input name and positive width",
        )
        ports[entry["name"]] = Port("edge", "0e", entry["width"])
    source = spec.get("triplets", {}).get("basis", {}).get("radial")
    if source:
        _require(any(r["name"] == source and r["width"] == ports["angular"].width for r in additional),
                 "zonal radial input must have degrees * num_rbf channels")
    if any(key in spec for key in ("edge_views", "angle_views", "torsion_views")):
        from .views import add_ports

        add_ports(spec, ports)
    if "bond_graph" in spec:
        from . import bonds

        bonds.add_ports(spec, ports)
    return ports


def check_options(spec):
    if "normalize_harmonics" in spec:
        _require(type(spec["normalize_harmonics"]) is bool, "normalize_harmonics must be boolean")
    if "harmonics_sign" in spec:
        sign = spec["harmonics_sign"]
        _require(type(sign) is int and sign in (-1, 1), "harmonics_sign must be +1 or -1")
    if "inverse_rescale" in spec:
        _require(spec.get("sphere_backend") == "quaternion" and spec["inverse_rescale"] in ("retained", "degree"),
                 "inverse_rescale requires a quaternion sphere and either retained or degree")
    if "rotation_type" in spec:
        _require(spec.get("sphere_backend") == "recursive" and spec["rotation_type"] in ("quaternion", "polar"),
                 "rotation_type requires the recursive sphere backend and either quaternion or polar")
    if "sphere_backend" in spec:
        _require(
            "sphere" in spec and spec["sphere_backend"] in ("fused", "recursive", "direct", "quaternion", "polar"),
            "sphere_backend needs sphere and one of fused, recursive, direct, quaternion or polar",
        )
    if "window_input" in spec:
        _require(spec["window_input"] in ("edge_envelope_weight", "cutoff_values_sr"), "invalid window_input")
    if "window_kind" in spec:
        from ..basis.envelope import CUTOFF_REGISTER

        kind = spec["window_kind"]
        _require(isinstance(kind, str) and kind in CUTOFF_REGISTER, "unknown window_kind")
        _require("window_exponent" not in spec, "choose either window_kind or window_exponent")
    if "window_exponent" in spec:
        _require(_integer(spec["window_exponent"]), "window_exponent must be a positive integer")
    if "window_cutoff" in spec:
        _require(
            _positive(spec["window_cutoff"]) and _positive(spec["cutoff"]) and spec["window_cutoff"] <= spec["cutoff"],
            "window_cutoff must be positive and within the short-range graph",
        )
    if "sphc" in spec:
        s = spec["sphc"]
        _require("sphere" not in spec, "choose one atom_sphere_feature layout: sphere or sphc")
        _require(
            isinstance(s, dict)
            and set(s) == {"degrees", "edge_sign", "init"}
            and isinstance(s["degrees"], list)
            and s["degrees"]
            and all(type(d) is int and 0 <= d <= 4 for d in s["degrees"])
            and type(s["edge_sign"]) is int
            and s["edge_sign"] in (-1, 1)
            and s["init"] in ("zeros", "weighted_sum"),
            "sphc needs degrees in [0, 4], edge_sign ±1 and init zeros or weighted_sum",
        )
    if "sphere" not in spec:
        return None
    s = spec["sphere"]
    _require(isinstance(s, dict) and set(s) == {"lmax", "mmax", "edge_sign"}, "expected lmax, mmax, edge_sign")
    limits = (0, 5) if spec.get("sphere_backend") == "polar" else (1, 4)
    _require(
        all(type(x) is int for x in s.values())
        and limits[0] <= s["lmax"] <= limits[1]
        and 0 <= s["mmax"] <= s["lmax"]
        and s["edge_sign"] in (-1, 1),
        f"expected 0 <= mmax <= lmax, {limits[0]} <= lmax <= {limits[1]} and edge_sign ±1",
    )
    return Sphere(**s)


_PLAIN = {
    **sites.PLAIN,
    **directional.PLAIN,
    **spin.PLAIN,
    **polynomial.PLAIN,
    **neighbors.PLAIN,
    **axial.PLAIN,
    **cartesian_moments.PLAIN,
    **matrix.PLAIN,
    "equilibrate_charge": 3,
    **descriptor.PLAIN,
    **density.PLAIN,
    **ladder.PLAIN,
    **powers.PLAIN,
    **sphere_nn.PLAIN,
    **biknn.PLAIN,
    **roles.PLAIN,
    **{key: 2 if key == "fragment_residual" else 1 for key in fragments.INDEX},
    **rotary.PLAIN,
    **vector.PLAIN,
    "pair_distance": 2,
    **conditioning.PLAIN,
    **polar.PLAIN,
    **stf.PLAIN,
    "ones_like": 1,
    "normalized_silu": 1,
    "irreps_to_sphere": 1,
    "sphere_to_irreps": 1,
    "index_add_receiver": 1,
    "sphere_seed": 1,
    "rotate_transpose": 1,
    "so2_split": 1,
    "so2_merge": None,  # one input per retained order
    "so2_complex": 2,
    "s2_project": 1,
    "irreps_rms_norm": 1,
    "irreps_unpack": 1,
    "ones": 1,
    "irreps_layer_norm": 1,
    "irreps_head_mul": 2,
    "normalized_smooth_leaky_relu": 1,
    **moments.PLAIN,
    "irreps_pack": 2,
    "rotary": 2,
    "frame_reduce": 2,
    "channel_scale": 1,
    "sub": 2,
    "sphc_invariants": 1,
    "sphc_gate": 2,
    "rotate": 1,
    "rotate_inv": 1,
    "degree_gate": 2,
    "head_mul": 2,
    "smooth_leaky_relu": 1,
    "sigmoid": 1,
    "abs": 1,
    "relu": 1,
    "leaky_relu": 1,
    "softplus": 1,
    "gelu": 1,
    "layer_norm": 1,
    "edge_residual": 2,
    "row_residual": 3,
}
_LITERAL = {
    **biknn.LITERAL,
    **sites.LITERAL,
    **directional.LITERAL,
    **line.LITERAL,
    **polynomial.LITERAL,
    **recouple.LITERAL,
    **neighbors.LITERAL,
    **axial.LITERAL,
    **pair.LITERAL,
    **cartesian_moments.LITERAL,
    "coupled_rms": None,  # scalar followed by one or more angular fields
    "repeat_channels": 1,
    **descriptor.LITERAL,
    **density.LITERAL,
    **ladder.LITERAL,
    **powers.LITERAL,
    **sphere_nn.LITERAL,
    **focus_ops.LITERAL,
    **roles.LITERAL,
    "exp_normal": 1,
    **rotary.LITERAL,
    **vector.LITERAL,
    "windowed_sine": 1,
    "power_window": 1,
    "species_select": 2,
    **conditioning.LITERAL,
    **polar.LITERAL,
    **stf.LITERAL,
    "irreps_affine": 1,
    "irreps_conditioned": 2,
    "irreps_square": 1,
    "irreps_uuu": 2,
    "s2_grid": 1,
    **moments.LITERAL,
    "irreps_embed": 1,
    "irreps_channelwise": 3,
    "irreps_bilinear_split": 1,
    "irreps_so3_harmonics": 0,
    "irreps_linear_rs": 1,
    "irreps_fc_rs": 2,
    "irreps_depthwise": 3,
    "irreps_depthwise_shared": 2,
    "irreps_sigmoid_gate": 1,
    "irreps_harmonics": 0,
    "irreps_linear": 1,
    "irreps_tp": 3,
    "irreps_symmetric": 2,
    "irreps_fc": 2,
    "irreps_gate": 1,
    "mps_phase": 2,
    "complex_contract": 2,
    "frame_pair": 2,
    "zero_linear_no_bias": 1,
    "residual_stack": 1,
    "residual_mlp": 1,
    "unit_harmonics": 0,
    "performer": 3,
    **spin.LITERAL,
    "divide": 1,
    "split_widths": 1,
    "head_split": 1,
    "head_linear": 1,
    "zero_linear": 1,
    "euclidean_attention": 3,
    "clamp": 1,
    "silut": 1,
    "where_lt": 3,
    "scale": 1,
    "learned_scale": 1,
    "gated_mlp": 1,
    "feature_norm": 1,
    "dropout": 1,
    "species": 0,
    "radial_mlp": 1,
    "degree": 1,
    "so3_linear": 1,
    "so2_linear": 1,
    "zonal_seed": 1,
    "s2_swiglu": 2,
    "head_norm": 1,
    "head_score": 1,
    "head_dot": 2,
    "contract": None,  # arity comes from the indexed equation
    "attention": 2,
}


def instruction(names, kind, inputs, ports, channels, sphere, sphc, slot_options=None, *, angle_views=None):
    _require(kind in _PLAIN or kind in _LITERAL, f"unknown operation {kind!r}")
    literal = inputs.pop() if kind in _LITERAL else None
    if kind in ("slot_attention", "sinc_attention"):
        literal = slot_options
    if kind == "row_residual":
        literal = angle_views
    if kind == "neighbor_harmonics" and len(inputs) == 2:
        literal = inputs.pop()
        _require(literal in ("component", "integral", "norm"), "invalid neighbor_harmonics normalization")
    if kind == "irreps_rms_norm" and len(inputs) == 2:
        literal = inputs.pop()
        _require(isinstance(literal, dict), "irreps_rms_norm options must be a mapping")
    if kind == "frame_reduce" and len(inputs) == 3:
        literal = inputs.pop()
        _require(isinstance(literal, dict) and set(literal) == {"projection_smoothing"},
                 "frame_reduce accepts a projection_smoothing option")
    if kind == "equilibrate_charge" and len(inputs) == 4:
        from ...layers.electrostatics import CHARGE_BALANCE_MODES

        literal = inputs.pop()
        _require(
            isinstance(literal, dict) and set(literal) == {"mode"} and literal["mode"] in CHARGE_BALANCE_MODES,
            f"equilibrate_charge needs a mode in {CHARGE_BALANCE_MODES}",
        )
    if kind == "channel_scale" and len(inputs) == 2:
        literal = inputs.pop()
        _require(
            (type(literal) in (int, float) and math.isfinite(literal))
            or (isinstance(literal, dict) and set(literal) == {"std"} and _positive(literal["std"])),
            "channel_scale needs a finite initial value or a positive normal std",
        )
    if kind == "layer_norm" and len(inputs) == 2:
        literal = inputs.pop()
        if isinstance(literal, dict) and set(literal) == {"share"}:
            _require(_name(literal["share"]), "layer_norm requires a shared normalization name")
        elif isinstance(literal, dict):
            _require(
                set(literal) <= {"eps", "affine"}
                and type(literal.get("affine", True)) is bool
                and _positive(literal.get("eps", 1e-5)),
                "layer_norm needs positive eps and boolean affine",
            )
        else:
            _require(_positive(literal), "layer_norm needs positive eps")
    arity = _PLAIN.get(kind, _LITERAL.get(kind))
    if kind in ("vector_norm", "multipole_field") and len(inputs) == arity + 1:
        arity += 1  # optional scalar charge alongside the dipoles
    if kind == "irreps_fc" and len(inputs) == 3:
        arity = 3  # An explicit row of channel weights replaces the shared bank.
    if kind == "so3_linear" and len(inputs) == 2:
        arity = 2  # Apply one projection to two independently indexed banks.
    if kind == "species_mlp" and len(inputs) == 2:
        arity = 2  # Condition the expert on additional per-node features.
    if kind == "feature_norm" and len(inputs) == 2:
        arity = 2  # Optional domain whose rows enable the update.
    if kind == "index_add_receiver" and len(inputs) == 2:
        arity = 2  # Optional initial node features.
    if kind == "attention" and len(inputs) == 3:
        _require(literal == {"normalization": "softplus"}, "eta requires softplus attention")
        arity = 3
    if kind == "so2_merge":
        _require(sphere is not None, "so2_merge requires sphere")
        arity = sphere.mmax + 1
    if arity is not None:
        _require(len(inputs) == arity, f"wrong operand count for {kind}")
    for key in inputs:
        _require(isinstance(key, str) and key in ports, f"undefined input {key!r}")
    args = [ports[k] for k in inputs]
    if kind not in ("shell_mix", "power_mix"):
        _require(all(p.domain != "parameter" for p in args), f"{kind} cannot consume a parameter")
    if kind == "axial_product":
        _require(inputs[0] == "node_position", "axial_product requires the shared node_position frame")
    if kind in fragments.INDEX:
        _require(
            ("fragment_distance" in ports and ports["fragment_distance"].domain == "fragment_edge")
            or (
                kind == "fragment_mean"
                and "fragment_position" in ports
                and ports["fragment_position"].domain == "fragment"
            ),
            f"{kind} requires fragments",
        )
    if kind == "head_split":
        literal = literal, len(names)
    outputs, literal = _infer(kind, args, literal, channels, sphere, sphc)
    if kind == "gaunt_bispectrum":
        for i in (1, 2):
            _require(
                args[i].irrep != args[i - 1].irrep or inputs[i] == inputs[i - 1],
                "gaunt_bispectrum needs the same input for repeated degrees",
            )
    _require(len(names) == len(outputs), f"{kind} needs {len(outputs)} output names")
    ports.update(zip(names, outputs))
    return Op(tuple(names), kind, tuple(inputs), literal)


def _infer(kind, args, opt, channels, sphere, sphc):
    if kind == "contract":
        from .contractions import infer

        return infer(args, opt)
    if kind in sites.PLAIN or kind in sites.LITERAL:
        return sites.infer(kind, args, opt)
    if kind in spin.PLAIN or kind in spin.LITERAL:
        return spin.infer(kind, args, opt, channels)
    if kind in biknn.PLAIN or kind in biknn.LITERAL:
        return biknn.infer(kind, args, opt, channels)
    if kind in directional.PLAIN or kind in directional.LITERAL:
        return directional.infer(kind, args, opt, channels)
    if kind in line.LITERAL:
        return line.infer(kind, args, opt, channels)
    if kind in roles.PLAIN or kind in roles.LITERAL:
        return roles.infer(kind, args, opt, channels, sphere)
    def edge(width):
        return Port("edge", "0e", width)

    def widths(items):
        _require(isinstance(items, list), "expected a list of widths")
        return [_width(item, channels) for item in items]

    if kind == "pair_distance":
        a, b = args
        _require(a.domain == b.domain and a.domain in ("node", "edge") and a.irrep == b.irrep == "1o",
                 "pair_distance needs two polar vectors on the same nodes or edges")
        return [Port(a.domain, "0e", a.width * b.width)], None
    if kind in ("windowed_sine", "power_window"):
        sine = kind == "windowed_sine"
        keys = {"cutoff", "modes"} if sine else {"cutoff", "power"}
        _require(args[0].domain in ("node", "edge") and args[0].irrep == "0e"
                 and isinstance(opt, dict) and set(opt) == keys and _positive(opt["cutoff"])
                 and _integer(opt["modes" if sine else "power"]),
                 f"{kind} needs scalar distances, a positive cutoff and a positive integer {'modes' if sine else 'power'}")
        return [replace(args[0], width=args[0].width * opt.get("modes", 1))], opt
    if kind == "species_select":
        a, b = args
        _require(a == b == edge(a.width) and isinstance(opt, dict) and set(opt) == {"endpoint", "element"}
                 and opt["endpoint"] in ("sender", "receiver") and _integer(opt["element"]),
                 "species_select needs matching scalar edges, an endpoint and a positive atomic number")
        return [a], opt
    if kind in ("frame_pair", "frame_reduce"):
        vectors, frame = args
        _require(vectors == Port("node", "1o", vectors.width), f"{kind} requires polar node vectors")
        if isinstance(opt, dict) and "projection_smoothing" in opt:
            width = opt["projection_smoothing"]
            _require(type(width) in (int, float) and math.isfinite(width) and width >= 0,
                     "projection_smoothing must be a nonnegative finite number")
        if kind == "frame_reduce":
            _require(frame == Port("node", "frame", 3, 3), "frame_reduce needs a node frame")
            return [Port("node", "0e", vectors.width)], opt
        _require(frame == Port("edge", "frame", 3, 3), "frame_pair needs an edge frame")
        _require(
            isinstance(opt, dict)
            and set(opt) - {"projection_smoothing"} == {"order", "normalize"}
            and opt["order"] in ("sender_receiver", "receiver_sender")
            and type(opt["normalize"]) is bool,
            "frame_pair needs order sender_receiver or receiver_sender and boolean normalize",
        )
        return [edge(2 * vectors.width)], dict(opt)
    if kind in axial.PLAIN or kind in axial.LITERAL:
        return axial.infer(kind, args, opt, channels, sphere)
    if kind in pair.LITERAL:
        return pair.infer(kind, args, opt, channels, sphere)
    if kind in cartesian_moments.PLAIN or kind in cartesian_moments.LITERAL:
        return cartesian_moments.infer(kind, args, opt, channels, sphere)
    if kind in polynomial.PLAIN or kind in polynomial.LITERAL:
        return polynomial.infer(kind, args, opt)
    if kind == "coupled_rms":
        _require(
            len(args) >= 2
            and args[0].irrep == "0e"
            and all(p.domain == args[0].domain and p.degree > 0 for p in args[1:])
            and _positive(opt),
            "coupled_rms needs a scalar and nonzero degrees on the same domain, then positive epsilon",
        )
        return args, opt
    if kind == "repeat_channels":
        _require(args[0].irrep == "0e" and _integer(opt), "repeat_channels needs scalars and a positive count")
        return [replace(args[0], width=args[0].width * opt)], opt
    if kind in descriptor.PLAIN or kind in descriptor.LITERAL:
        return descriptor.infer(kind, args, opt, channels, sphere)
    if kind in density.PLAIN or kind in density.LITERAL:
        return density.infer(kind, args, opt, channels, sphere)
    if kind in ladder.PLAIN or kind in ladder.LITERAL:
        return ladder.infer(kind, args, opt, channels, sphere)
    if kind in powers.PLAIN or kind in powers.LITERAL:
        return powers.infer(kind, args, opt, channels)
    if kind in recouple.LITERAL:
        return recouple.infer(kind, args, opt, channels, sphere)
    if kind in neighbors.PLAIN or kind in neighbors.LITERAL:
        return neighbors.infer(kind, args, opt, sphere)
    _require(all(p.irrep not in ("index", "mask") for p in args), f"{kind} cannot consume neighborhood metadata")
    if kind in sphere_nn.PLAIN or kind in sphere_nn.LITERAL:
        return sphere_nn.infer(kind, args, opt, channels, sphere)
    if kind in focus_ops.LITERAL:
        return focus_ops.infer(kind, args, opt, channels, sphere)
    _require(all(p.irrep != "frame" for p in args), f"{kind} cannot consume a local frame")
    if kind in fragments.INDEX or kind == "exp_normal":
        return fragments.infer(kind, args, opt)
    if kind in vector.PLAIN or kind in vector.LITERAL:
        return vector.infer(kind, args, opt, channels)
    if kind in polar.PLAIN or kind in polar.LITERAL:
        return polar.infer(kind, args, opt, channels, sphere)
    if kind in conditioning.PLAIN or kind in conditioning.LITERAL:
        return conditioning.infer(kind, args, opt, channels)
    if kind in stf.PLAIN or kind in stf.LITERAL:
        return stf.infer(kind, args, opt, channels)
    if kind in matrix.PLAIN:
        return matrix.infer(kind, args)
    if kind == "equilibrate_charge":
        raw, weights, target = args
        _require(
            raw == weights == Port("node", "0e", raw.width) and target == Port("node", "0e", 1),
            "equilibrate_charge needs matching scalar node channels and one molecular total per atom",
        )
        return [raw], opt
    if kind in rotary.PLAIN or kind in rotary.LITERAL:
        return rotary.infer(kind, args, opt, channels, sphere)
    if kind == "index_add_receiver":
        a = args[0]
        _require(a.domain == "edge" and not a.edge_local, "index_add_receiver requires global edge features")
        node = replace(a, domain="node")
        _require(len(args) == 1 or args[1] == node, "index_add_receiver needs matching initial node features")
        return [node], None
    if kind == "ones":
        return [Port(args[0].domain, "0e", 1)], None
    if kind in ("ones_like", "normalized_silu"):
        _require(args[0].irrep == "0e", f"{kind} needs scalar features")
        return [args[0]], None
    if kind in ("irreps_to_sphere", "sphere_to_irreps"):
        from .irreps import sphere_layout

        _require(sphere is not None, f"{kind} requires sphere")
        return sphere_layout(kind, args[0], sphere)
    if kind in moments.PLAIN or kind in moments.LITERAL:
        return moments.infer(kind, args, opt)
    if kind.startswith("irreps_"):
        from .irreps import infer

        return infer(kind, args, opt, channels)
    if any(p.irrep.startswith("irreps:") for p in args):
        _require(kind in ("scale", "divide", "sub"), f"{kind} cannot mix packed irreps")
    if kind in ("mps_phase", "rotary", "complex_contract"):
        from .phases import infer

        return infer(kind, args, opt, channels)
    if kind == "unit_harmonics":
        _require(type(opt) is int and 1 <= opt <= 4, "expected degree 1..4")
        return [Port("edge", f"{opt}{'o' if opt % 2 else 'e'}", 1)], opt
    if kind == "species":
        _require(
            isinstance(opt, dict)
            and set(opt) - {"init"} == {"endpoint", "elements", "width"}
            and opt.get("init", "uniform") in ("uniform", "normal", "padded_normal")
            and opt["endpoint"] in ("sender", "receiver", "node")
            and _integer(opt["elements"])
            and (opt.get("init") != "padded_normal" or (opt["endpoint"] == "node" and opt["elements"] > 1)),
            "species needs endpoint, elements and width",
        )
        opt = {**opt, "width": _width(opt["width"], channels)}
        return [Port("node" if opt["endpoint"] == "node" else "edge", "0e", opt["width"])], opt

    a = args[0]
    if kind in ("abs", "silut"):
        _require(a.irrep == "0e", f"{kind} needs scalar features")
        _require(kind != "silut" or _positive(opt), "silut needs a positive threshold")
        return [a], opt
    if kind == "where_lt":
        left, right = args[1:]
        _require(
            type(opt) in (int, float) and math.isfinite(opt) and left == right and left.irrep == "0e"
            and a == Port(left.domain, "0e", 1),
            "where_lt needs a scalar test, two matching scalar fields on the same domain and a finite threshold",
        )
        return [left], opt
    if kind == "learned_scale":
        _require(type(opt) in (int, float) and math.isfinite(opt), "learned_scale needs a finite scalar")
        return [a], opt
    if kind == "channel_scale":
        _require(a.irrep != "sphc", "channel_scale cannot scale individual sphc coefficients")
        return [a], opt
    if kind in ("residual_stack", "residual_mlp"):
        from .residual import check_residual

        _require(a.irrep == "0e", f"{kind} requires scalar features")
        check_residual(opt, a.width, projection=kind == "residual_mlp")
        return [a], dict(opt)
    if kind in ("sphc_invariants", "sphc_gate"):
        _require(sphc is not None and a.irrep == "sphc", f"{kind} needs sphc coordinates")
        degrees = tuple(sphc["degrees"])
        gates = Port(a.domain, "0e", len(degrees))
        if kind == "sphc_gate":
            _require(args[1] == gates, "sphc_gate needs one scalar per degree on the same domain")
            return [a], degrees
        return [gates], degrees
    if kind == "sub":
        b = args[1]
        _require(a == b or (a.irrep in ("0e", "1o") and 1 in (a.width, b.width)
                            and replace(a, width=b.width) == b), "sub requires identical ports or a singleton channel")
        return [replace(a, width=max(a.width, b.width))], None
    if kind == "divide":
        if isinstance(opt, dict):
            _require(
                set(opt) - {"skip_empty"} == {"value", "trainable"}
                and type(opt["value"]) in (int, float) and math.isfinite(opt["value"]) and opt["value"] != 0
                and type(opt["trainable"]) is bool and type(opt.get("skip_empty", False)) is bool,
                "divide requires a finite nonzero value, boolean trainable and optional boolean skip_empty",
            )
            return [a], opt
        _require(
            type(opt) in (int, float) and math.isfinite(opt) and opt != 0, "divide needs a finite nonzero scalar"
        )
        return [a], opt
    if kind == "head_split":
        heads, parts = opt
        _require(a.irrep in ("0e", "local") and _integer(heads) and a.width % (heads * parts) == 0,
                 "head_split needs scalar or local channels divisible by heads times output count")
        return [replace(a, width=a.width // parts)] * parts, (heads, parts, a.width // (heads * parts))
    if kind == "split_widths":
        sizes = widths(opt)
        _require(a.irrep != "sphc" and sum(sizes) == a.width, "split_widths must partition feature channels")
        return [replace(a, width=size) for size in sizes], sizes
    if kind == "head_linear":
        _require(a.irrep == "0e" and _integer(opt) and a.width % opt == 0, "heads must divide the scalar width")
        return [a], opt
    if kind in ("zero_linear", "zero_linear_no_bias"):
        if kind == "zero_linear":
            _require(a.irrep == "0e", "zero_linear needs 0e")
        else:
            _require(
                a.irrep in ("0e", "1o", "sphere", "local") or a.irrep.startswith(("stf:", "cartesian:")),
                "zero_linear_no_bias needs a scalar, a Cartesian tensor or spherical coefficients",
            )
        size = _width(opt, channels)
        return [replace(a, width=size)], size
    if kind in ("euclidean_attention", "performer"):
        _, k, v = args
        _require(
            a == k and a.domain == v.domain == "node" and a.irrep == v.irrep == "0e",
            f"{kind} needs scalar node features with matching queries and keys",
        )
        if kind == "performer":
            return [v], _width(opt, channels)
        from ..nonlocal_.attention import validate_efa_aggregate

        _require(
            isinstance(opt, dict) and set(opt) <= {"lebedev_num", "max_frequency", "max_length", "integration"},
            "invalid euclidean_attention options",
        )
        validate_efa_aggregate(a.width, **opt)
        return [v], dict(opt)
    if kind == "edge_residual":
        _require(a.domain == "node" and a == args[1], "edge_residual needs matching node features")
        return [a], None
    if kind == "row_residual":
        # A mixed angle update can be gated by the existence of source
        # edges even when none of them form a valid angle. Only a declared
        # source-to-target pair can use this cross-view condition.
        rows = args[2]
        source = rows.irrep == "rows:node" and any(
            rows.domain == "edges:" + view["source"] and a.domain == "edges:" + view["target"]
            for view in (opt or {}).values()
        )
        _require(
            a == args[1] and a.irrep == "0e" and (rows.irrep == "rows:" + a.domain or source),
            "row_residual needs matching scalar features and indices addressing their domain or an angle source",
        )
        return [a], None
    if kind == "clamp":
        _require(
            a.irrep == "0e" and isinstance(opt, dict) and opt and set(opt) <= {"min", "max"}
            and all(type(v) in (int, float) and math.isfinite(v) for v in opt.values())
            and opt.get("min", -math.inf) <= opt.get("max", math.inf),
            "clamp needs scalar features and ordered finite min or max bounds",
        )
        return [a], dict(opt)
    if kind == "scale":
        if opt == "inv_sqrt_C":
            return [a], 1.0 / math.sqrt(channels)
        _require(type(opt) in (int, float) and math.isfinite(opt), "scale needs a finite scalar")
        return [a], opt
    if kind == "dropout":
        opts = opt if isinstance(opt, dict) else {"p": opt}
        p = opts.get("p")
        _require(
            a.irrep == "0e" and type(p) in (int, float) and 0 <= p <= 1
            and set(opts) <= {"p", "skip_empty"} and type(opts.get("skip_empty", False)) is bool,
            "dropout needs scalar features, probability p in [0, 1] and optional boolean skip_empty",
        )
        return [a], dict(opts)
    if kind == "feature_norm":
        _require(
            all(p.irrep == "0e" and p.coefficients is None for p in args) and opt in ("layer", "batch"),
            "feature_norm needs scalar features, optional scalar rows and layer or batch",
        )
        return [a], opt
    if kind in ("sigmoid", "gelu", "relu", "leaky_relu", "softplus", "layer_norm", "gated_mlp"):
        if kind in ("sigmoid", "gelu") and a.irrep.startswith("grid:"):
            return [a], None
        _require(a.irrep == "0e", f"{kind} needs 0e")
        if kind == "gated_mlp":
            _require(
                isinstance(opt, dict)
                and set(opt) - {"norm", "dropout"} == {"widths", "bias", "activate_last"}
                and opt.get("norm") in (None, "layer", "batch")
                and type(opt.get("dropout", 0)) in (int, float) and 0 <= opt.get("dropout", 0) < 1
                and type(opt["bias"]) is bool
                and type(opt["activate_last"]) is bool,
                "gated_mlp needs widths, bias, activate_last, optional layer or batch norm and dropout in [0, 1)",
            )
            sizes = widths(opt["widths"])
            _require(sizes, "gated_mlp needs an output width")
            return [replace(a, width=sizes[-1])], {**opt, "widths": sizes}
        return [a], opt
    if kind == "head_mul":
        value = args[1]
        # An ordered angular basis also weights one contiguous bank of
        # scalar radial channels per order, with no reduction over rows.
        named = a.domain.startswith(("edges:", "angles:", "torsions:")) and value.irrep == "0e"
        _require(
            (a.domain in ("edge", "fragment_edge", *neighbors.DOMAINS) or named)
            and a.irrep == "0e"
            and value.domain == a.domain
            and value.irrep != "sphc"
            and value.width % a.width == 0,
            "head_mul needs edge weights [E,H] and values with H*D channels on the same domain",
        )
        return [value], None
    if kind == "head_dot":
        _require(
            a.domain in ("edge", "fragment_edge", *neighbors.DOMAINS) and a.irrep == "0e" and a == args[1],
            "head_dot needs matching queries and keys on one edge domain",
        )
        _require(_integer(opt) and a.width % opt == 0, "heads must divide the channel width")
        return [replace(a, width=opt)], opt
    if kind in (
        "head_norm",
        "head_score",
        "smooth_leaky_relu",
        "normalized_smooth_leaky_relu",
        "attention",
        "radial_mlp",
    ):
        padded = (kind in ("radial_mlp", "smooth_leaky_relu", "head_norm", "head_score")
                  and a.domain in neighbors.DOMAINS and a.irrep == "0e")
        _require(a == edge(a.width) or padded, f"{kind} needs scalar edge features")
        if kind == "head_norm" and isinstance(opt, dict):
            heads = opt.get("heads")
            _require(
                set(opt) == {"heads", "norm"} and opt["norm"] == "rms" and _integer(heads) and a.width % heads == 0,
                "head_norm requires an integer head count dividing the channel width and norm rms",
            )
            return [a], dict(opt)
        if kind == "radial_mlp":
            if isinstance(opt, dict):
                _require(
                    (set(opt) - {"activation"} == {"widths", "style"} and opt["style"] == "e3nn")
                    or (set(opt) == {"widths", "output_gain"} and _positive(opt["output_gain"]))
                    or (set(opt) == {"widths", "init_scale"} and _positive(opt["init_scale"])),
                    "radial_mlp needs widths with style e3nn, a positive output_gain or a positive init_scale",
                )
                if "activation" in opt:
                    from ..nn.activation import resolve_scalar_activation

                    _require(isinstance(opt["activation"], str), "expected a radial activation name")
                    resolve_scalar_activation(opt["activation"])
            else:
                opt = {"widths": opt}
            layers = widths(opt["widths"])
            _require(layers, "radial_mlp needs output widths")
            return [replace(a, width=layers[-1])], {**opt, "widths": layers}
        if kind in ("smooth_leaky_relu", "normalized_smooth_leaky_relu"):
            return [a], None
        if kind == "head_score" and isinstance(opt, dict):
            _require(
                set(opt) == {"heads", "init"}
                and opt["init"] == "glorot"
                and _integer(opt["heads"])
                and a.width % opt["heads"] == 0,
                "head_score needs init: glorot and heads dividing the scalar width",
            )
            return [replace(a, width=opt["heads"])], dict(opt)
        if kind == "attention":
            _require(args[1] == edge(1), "attention requires one scalar cutoff per edge")
            _require(isinstance(opt, dict), "expected attention options")
            mode = opt.get("normalization")
            if mode == "dpa4":
                focus = opt.get("focus")
                _require(
                    set(opt) == {"normalization", "eps", "focus"}
                    and _positive(opt["eps"])
                    and _integer(focus)
                    and a.width % focus == 0,
                    "dpa4 needs positive eps and a focus count dividing the logit width",
                )
                return [edge(focus)], dict(opt)
            if mode == "softplus":
                _require(set(opt) == {"normalization"}, "softplus only requires normalization")
                _require(len(args) == 2 or args[2] == a, "eta must match the shape of attention logits")
                return [a], dict(opt)
            _require(
                mode in ("graph_softmax", "softmax")
                and "eps" in opt
                and (_positive(opt["eps"]) or (type(opt["eps"]) in (int, float)
                     and opt["eps"] == 0 and "null_mass" in opt))
                and set(opt) <= {"normalization", "eps", "null_mass", "softcap"}
                and ("softcap" not in opt or (mode == "graph_softmax" and _positive(opt["softcap"])))
                and ("null_mass" not in opt or (mode == "softmax" and _positive(opt["null_mass"]))),
                "invalid attention normalization, eps or null_mass or softcap",
            )
            return [a], dict(opt)
        _require(_integer(opt) and a.width % opt == 0, "heads must divide the channel width")
        return [a if kind == "head_norm" else replace(a, width=opt)], opt

    _require(sphere is not None, f"{kind} requires sphere")
    if kind in ("sphere_seed", "so2_split", "so2_merge", "so2_complex", "s2_grid", "s2_project"):
        from .spherical import infer

        return infer(kind, args, opt, sphere)
    if kind == "degree":
        _require(
            type(opt) is int and ((a.irrep == "sphere" and 0 <= opt <= sphere.lmax)
                                  or (a.irrep == "local" and opt == 0)),
            "degree requires a global sphere and a degree within lmax, or local scalar degree 0",
        )
        return [replace(a, irrep=f"{opt}{'o' if opt % 2 else 'e'}", coefficients=None)], opt
    if kind == "so3_linear":
        _require(a.irrep == "sphere", "so3_linear needs global spherical features")
        _require(all(replace(port, domain=a.domain) == a for port in args),
                 "tied so3_linear inputs need matching global spherical features")
        if isinstance(opt, dict):
            _require(
                (set(opt) == {"width", "scalar_gain"} and _positive(opt["scalar_gain"]))
                or (set(opt) == {"width", "bias"} and type(opt["bias"]) is bool),
                "so3_linear needs width and positive scalar_gain or boolean bias",
            )
            width = _width(opt["width"], channels)
            return [replace(port, width=width) for port in args], {**opt, "width": width}
        width = _width(opt, channels)
        return [replace(port, width=width) for port in args], width

    if kind == "degree_gate" and (a.domain in (*neighbors.DOMAINS, "node") or (a.domain == "edge" and a.width == 1)):
        gates = args[1]
        _require(
            a.irrep == "sphere"
            and gates == Port(a.domain, "0e", gates.width)
            and gates.width % (sphere.lmax + 1) == 0
            and a.width in (1, gates.width // (sphere.lmax + 1)),
            "degree_gate needs matching scalar gates for each degree on one neighborhood",
        )
        width = gates.width // (sphere.lmax + 1)
        return [replace(a, width=width)], width
    _require(a.domain == "edge", f"{kind} needs edges")
    if kind == "zonal_seed":
        width = _width(opt, channels)
        _require(a == edge((sphere.lmax + 1) * width), "zonal_seed needs one scalar block per degree")
        return [Port("edge", "local", width, sphere.local_size)], width
    if kind in ("rotate", "degree_gate"):
        _require(a.irrep == "sphere", f"{kind} needs global spherical features")
        if kind == "rotate":
            return [replace(a, irrep="local", coefficients=sphere.local_size)], None
        _require(args[1] == edge((sphere.lmax + 1) * a.width), "degree_gate needs (lmax + 1) * width scalar gates")
        return [a], None
    _require(a.irrep == "local", f"{kind} needs edge-local orders")
    if kind in ("rotate_inv", "rotate_transpose"):
        return [replace(a, irrep="sphere", coefficients=sphere.global_size)], None
    if kind == "so2_linear":
        _require(
            isinstance(opt, dict)
            and set(opt) - {"scalar_gain", "m0_gain_rows"} in ({"width"}, {"width", "extra"})
            and _positive(opt.get("scalar_gain", 1)),
            "so2_linear needs width, optional extra m=0 widths and optional positive scalar_gain",
        )
        width, extra = _width(opt["width"], channels), widths(opt.get("extra", []))
        if "m0_gain_rows" in opt:
            _require("scalar_gain" in opt and _integer(opt["m0_gain_rows"])
                     and opt["m0_gain_rows"] <= (sphere.lmax+1)*width,
                     "m0_gain_rows needs scalar_gain and a valid number of m=0 output rows")
        return [replace(a, width=width), *map(edge, extra)], {**opt, "width": width, "extra": extra}
    if kind == "s2_swiglu":
        _require(
            a.width % 2 == 0 and args[1] == edge(3 * (a.width // 2)),
            "s2_swiglu needs 2D local channels and 3D scalar channels",
        )
        _require(
            isinstance(opt, list)
            and len(opt) == 2
            and all(_integer(n) for n in opt)
            and opt[0] % 2 == 0
            and opt[0] >= 2 * (sphere.lmax + 1)
            and opt[1] > 3 * sphere.mmax,
            "expected [even latitude >= 2(lmax+1), longitude > 3*mmax] to avoid order aliasing",
        )
        return [replace(a, width=a.width // 2)], {"grid": list(opt)}
    raise AssertionError(kind)
