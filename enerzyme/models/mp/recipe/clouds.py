"""Schema 2 for a lifted Cartesian graph with persistent Gaussian centers.

Ports distinguish candidate edges from current support. Only the restored
memory may escape an interaction. Normalization, contractions and the two
state transitions borrow the same parameters as a named cloud block.
"""

from copy import deepcopy
from dataclasses import asdict, fields
import math
import operator

from torch import fx

from ...tucip import CloudOptions, build_clouds
from ..dataflow import Op
from ..nn.radial_projection import parallel_linear
from .ir import Port, Program, _name, _require
from .optimize import plan
from .sites import check_memory


_INPUTS = ("x", "v", "q", "mu", "sigma", "w", "b", "graph", "mu0", "movable", "r0")
_MODULES = dict(
    cloud_norm="norm1",
    cloud_radial="rbf",
)
_PROJECTIONS = dict(
    bond_projection="htr_b_gate",
    attention_projection="attn_edge_proj",
    message_projection="edge_gv",
)
_SIZES = {"hidden_dim", "num_radial", "r_max", "num_layers"}


def options(spec):
    config = spec["clouds"]
    _require(isinstance(config, dict), "clouds must be a mapping")
    unknown = config.keys() - ({f.name for f in fields(CloudOptions)} - _SIZES)
    _require(not unknown, f"unknown cloud options {unknown}")
    return CloudOptions(
        hidden_dim=spec["channels"],
        num_radial=spec["num_rbf"],
        r_max=spec["cutoff"],
        num_layers=len(spec["schedule"]),
        **config,
    )


def _types(p):
    """Use distinct types for distances, mass and gated messages even at equal widths."""

    def cloud(width, irrep="0e", components=None):
        return Port("cloud", irrep, width, components)

    def pair(width, irrep="0e", components=None):
        return Port("cloud_pair", irrep, width, components)

    x, v, q = (
        cloud(p.hidden_dim),
        cloud(p.num_vec_channels, "1o"),
        cloud(p.num_quad_channels, "2e", 9),
    )
    center, shape = cloud(1, "center", 3), cloud(1, "covariance", 9)
    w, b = Port("cloud_edge", "0e", p.d_edge), Port("cloud_edge", "1o", p.d_bond_vec)
    state = dict(x=x, v=v, q=q, mu=center, sigma=shape, w=w, b=b)
    graph = Port("cloud_edge", "graph", 1, 1)
    fixed = dict(
        graph=graph,
        mu0=center,
        movable=cloud(1, "mask", 1),
        r0=Port("cloud_edge", "radius", 1, 1),
    )
    g = pair(1, "graph", 1)
    we, be = pair(p.d_edge, "memory", 1), pair(p.d_bond_vec, "memory", 3)
    vec, t2 = pair(1, "vector", 3), pair(1, "2e", 9)
    r2, soft, dist, env = (
        pair(1, t, 1) for t in ("r2", "soft", "distance", "envelope")
    )
    scalar = pair(1, "statistic", 1)
    ev, eq, db, s = p.d_edge_vec, p.d_edge_quad, p.d_bond_vec, p.num_fourier_shells
    bv, qu, vj, qj = pair(db, "1o"), pair(eq, "1o"), pair(ev, "1o"), pair(eq, "2e", 9)
    angular = (3 + int(p.use_4body_triple)) * p.num_torsion + 5 * eq + 4 * db
    geometry = pair(
        angular + p.num_radial + 6 * p.overlap_features + 3 * s * p.use_edge_8shell
    )
    edge = pair(geometry.width + p.d_edge)
    bias, att = pair(p.num_heads), pair(p.num_heads, "attention", 1)
    gs, gv, gq = (
        pair(width, "weighted", 1) for width in (p.hidden_dim, 4 * ev + db, 3 * eq + db)
    )
    shift, vcov = cloud(1, "displacement", 3), cloud(ev, "covariance_vectors", 3)
    signatures = {
        "cloud_norm": ((x, v, q), (x, v, q)),
        "cloud_pairs": (
            (graph, center, fixed["r0"], w, b),
            (g, we, be, vec, r2, soft, dist, vec, t2),
        ),
        "cloud_radial": ((r2,), (pair(p.num_radial), env)),
        "gaussian_overlap": (
            (g, shape, vec, vec),
            (vec, scalar, scalar, scalar, pair(6)),
        ),
        "cloud_moments": (
            (g, v, q, vec, t2, be),
            (pair(angular), pair(5 * s), bv, bv, qu, qu, vj, qj),
        ),
        "gaussian_shells": (
            (pair(5 * s), scalar, scalar, scalar, r2, soft),
            (pair(3 * s),),
        ),
        "cloud_features": (
            (pair(6), pair(p.num_radial), pair(3 * s), pair(angular)),
            (geometry,),
        ),
        "scalar_memory": (
            (g, x, we, geometry, env),
            (pair(p.d_edge, "updated", 1), edge),
        ),
        "bond_projection": ((edge,), (pair(4 * db),)),
        "attention_projection": ((edge,), (bias,)),
        "message_projection": ((edge,), (pair(2 * p.hidden_dim),)),
        "vector_memory": (
            (be, pair(4 * db), env, vec, bv, bv, qu, qu),
            (pair(db, "updated", 3),),
        ),
        "restore_edges": (
            (g, w, b, pair(p.d_edge, "updated", 1), pair(db, "updated", 3)),
            (w, b),
        ),
        "anchor_attention": (
            (g, x, bias, env, dist),
            (att, pair(p.hidden_dim), pair(p.hidden_dim)),
        ),
        "cloud_filters": (
            (att, pair(p.hidden_dim), pair(p.hidden_dim), pair(2 * p.hidden_dim)),
            (gs, gv, gq),
        ),
        "cloud_sum": (
            (g, gs, gv, gq, vec, vec, vj, qu, pair(db, "updated", 3), t2, qj),
            (x, v, q),
        ),
        "intra_cloud": ((x, v, q), (x, v, q, vcov, shift)),
        "move_cloud": ((center, center, fixed["movable"], shift), (center,)),
        "site_step": ((center, center, fixed["movable"], shift), (center,)),
        "cloud_shape": ((x, vcov, q), (shape,)),
    }
    return state, fixed, signatures


def operation_names():
    # Three polymorphic instructions are checked directly by _program.
    return set(_types(CloudOptions())[2]) | {"add", "scale", "contract"}


def _program(body, p, state, fixed, signatures):
    _require(
        isinstance(body, dict)
        and body.keys() == {"ops", "returns"}
        and isinstance(body["ops"], list),
        "expected cloud ops and returns",
    )
    ports = {**state, **fixed}
    ops = []
    for line in body["ops"]:
        _require(isinstance(line, list) and len(line) >= 3, "invalid cloud instruction")
        target, kind, *inputs = line
        outputs = tuple(target) if isinstance(target, list) else (target,)
        _require(
            _name(kind)
            and all(_name(k) and k not in ports for k in outputs)
            and len(set(outputs)) == len(outputs),
            f"invalid or duplicate cloud output {target}",
        )
        literal = None
        if kind == "contract":
            literal = inputs.pop()
        if kind == "site_step":
            opt = inputs.pop()
            _require(
                isinstance(opt, dict) and set(opt) == {"memory"},
                "cloud site_step needs memory",
            )
            literal = check_memory(opt["memory"])
        if kind == "scale":
            literal = inputs.pop()
            _require(
                type(literal) in (int, float) and math.isfinite(literal),
                "invalid scale",
            )
        _require(
            all(_name(k) and k in ports for k in inputs), f"undefined input to {kind}"
        )
        if kind == "contract":
            from .contractions import infer

            expected = tuple(ports[k] for k in inputs)
            _require(
                all(p.domain == "cloud" for p in expected),
                "cloud contractions require per-site features",
            )
            result, literal = infer(expected, literal)
        elif kind in ("add", "scale"):
            _require(
                inputs and ports[inputs[0]] in (state["x"], state["v"], state["q"]),
                "arithmetic requires a scalar, vector or quadrupole cloud state",
            )
            result = (ports[inputs[0]],)
            expected = result * (2 if kind == "add" else 1)
        else:
            _require(kind in signatures, f"unknown cloud operation {kind}")
            expected, result = signatures[kind]
        _require(
            tuple(ports[k] for k in inputs) == expected and len(outputs) == len(result),
            f"incompatible ports for {kind} in {line}",
        )
        # These constraints also prove that C3 pruning preserves edges and the
        # role-specific Verlet bound even when users change the node update.
        if kind == "cloud_pairs":
            _require(
                inputs == ["graph", "mu", "r0", "w", "b"]
                and all(o.kind != kind for o in ops),
                "cloud_pairs requires one common candidate graph",
            )
            literal = bool(p.k_bond_splats and p.max_shift and not p.dropout)
        elif kind == "restore_edges":
            _require(
                inputs[1:3] == ["w", "b"],
                "restore_edges must preserve both incoming memories",
            )
        elif kind in ("move_cloud", "site_step"):
            _require(inputs[0] == "mu0", "motion must be tethered to mu0")
        ops.append(Op(outputs, kind, tuple(inputs), literal))
        ports.update(zip(outputs, result))
    returns = body["returns"]
    _require(
        isinstance(returns, dict) and returns.keys() == state.keys(),
        "expected seven cloud state returns",
    )
    for key, value in returns.items():
        _require(
            _name(value) and ports.get(value) == state[key],
            f"invalid cloud return {key}",
        )
    return Program(
        ports,
        ops,
        tuple(returns[k] for k in state),
        p.r_max,
        fixed_inputs=tuple(fixed),
        affine_paths={
            o.name: (o.kind, _PROJECTIONS[o.kind])
            for o in ops
            if o.kind in _PROJECTIONS
        },
    )


def check_clouds(spec, required):
    _require(
        spec.keys() == required | {"clouds"}
        and spec["schema"] == 2
        and spec["vectors"] is True
        and spec["edge_convention"] == "receiver_i",
        "clouds requires schema 2, vectors and receiver_i",
    )
    blocks, schedule = spec["blocks"], spec["schedule"]
    _require(
        isinstance(blocks, dict)
        and blocks
        and all(map(_name, blocks))
        and isinstance(schedule, list)
        and all(map(_name, schedule))
        and set(schedule) == blocks.keys(),
        "cloud schedule must use every declared block",
    )
    p = options(spec)
    state, fixed, signatures = _types(p)
    return state, {
        key: _program(body, p, state, fixed, signatures) for key, body in blocks.items()
    }


def lower_clouds(program, *, fixed=None):
    """Emit the checked operations in dependency order, retaining every live port."""
    graph = fx.Graph()
    owner = graph.placeholder("owner")
    values = {name: graph.placeholder(name) for name in _INPUTS}
    if fixed is not None:
        fixed.start(graph, owner, program)
    for op in program.ops:
        args = tuple(values[k] for k in op.inputs)
        if fixed is not None:
            outputs = fixed.emit(op, args)
            if outputs is not None:
                values.update(zip(op.outputs, outputs, strict=True))
                continue
        if op.kind == "shared_outer":
            from ..ops.contraction import packed_outer

            call = graph.call_function(packed_outer, args)
        elif op.kind == "gaussian_overlap" and op.literal:
            call = graph.call_method(op.kind, (owner, *args), op.literal)
        elif op.kind == "contract":
            from .contractions import emit

            call = emit(graph, op, args, [program.ports[k] for k in op.inputs])
        elif op.kind == "parallel_linear":
            layers = tuple(
                graph.call_function(getattr, (owner, name)) for name in op.literal
            )
            call = graph.call_function(parallel_linear, (*args, *layers))
        elif op.kind in _PROJECTIONS:
            call = graph.call_method(_PROJECTIONS[op.kind], (owner, *args))
        elif op.kind == "add":
            call = graph.call_function(operator.add, args)
        elif op.kind == "scale":
            call = graph.call_function(operator.mul, (*args, op.literal))
        elif op.kind == "site_step":
            call = graph.call_method("move_cloud", (owner, *args, op.literal))
        elif op.kind == "compact_cloud_pairs":
            call = graph.call_method("cloud_pairs", (owner, *args), {"compact": True})
        else:
            call = graph.call_method(_MODULES.get(op.kind, op.kind), (owner, *args))
        for i, key in enumerate(op.outputs):
            values[key] = (
                call
                if len(op.outputs) == 1
                else graph.call_function(operator.getitem, (call, i))
            )
    graph.output(tuple(values[k] for k in program.returns))
    if fixed is not None:
        return fixed.finish()
    return fx.GraphModule({}, graph)


def support_mismatch(core, spec=None, *, compact=True):
    """Check live support before adding skin rows or skipping dormant updates."""
    from torch.nn import Linear
    from ..nn.field_norm import BiasFreeRMSNorm
    from ...tucip.embedding import CloudInitializer, CloudLiftLayer
    from ...tucip.interaction import CloudBlock
    from ..basis.hybrid import HybridExpSincRBF
    from ..nn.guards import can_inline

    p = core.options if spec is None else options(spec)
    radius = math.sqrt(p.r_max * p.r_max + p.r0 * p.r0) - p.r0

    def radial(rbf):
        return (type(rbf) is HybridExpSincRBF and can_inline(rbf) and rbf.r0 == p.r0
                and rbf.r_max == p.r_max and rbf.d_eff_max == radius)

    # The constructor puts the lift last, after user-supplied layers.
    lift = core.pre_sequence[-1] if core.pre_sequence else None
    if (type(lift) is not CloudLiftLayer or not can_inline(lift)
            or core.options != p or lift.options != p or core.embed.options != p
            or type(lift.initializer) is not CloudInitializer or not can_inline(lift.initializer)
            or lift.initializer.r_max != p.r_max or lift.initializer.max_shift != p.max_shift
            or not radial(lift.initializer.rbf) or not radial(lift.edge_init_rbf)):
        return ("cloud_lift",)
    names = range(len(core.blocks)) if spec is None else spec["blocks"]
    for name, block in zip(names, core.blocks, strict=True):
        if (type(block) is not CloudBlock or block.r_max != p.r_max
                or block.max_shift != p.max_shift or not radial(block.rbf)):
            return (name, "cloud")
        # Even a full skin can add dormant rows. They must not change
        # normalization of the active rows.
        for attr in ("edge_norm", "bond_vec_norm"):
            norm = getattr(block, attr)
            if type(norm) is not BiasFreeRMSNorm or not can_inline(norm):
                return (name, attr)
        # The vector projection is after the envelope. Even a zero bias
        # has a derivative if the same pair returns in a later block.
        layer = block.htr_b_out
        if compact and (type(layer) is not Linear or layer.bias is not None or not can_inline(layer)):
            return (name, "vector_memory")


def _attach(core, spec, programs, optimize, fuse_edges):
    from ...preset_source import record_recipe
    from .bind import register_stage

    core.block_recipe = dict(
        preset="tucip",
        template=deepcopy(spec),
        schedule=core.schedule.copy(),
        bound_blocks=list(range(len(core.blocks))),
        bindings={},
        rewrites=[],
    )
    diagnostics = {}
    for index, (name, program) in enumerate(programs.items()):
        block = core.blocks[index]
        planned, changes = plan(program, optimize, fuse_edges=fuse_edges)
        block.fn = lower_clouds(planned)
        block._recipe_program = planned.describe()
        register_stage(core, name, f"blocks.{index}", name, (), {})
        core.block_recipe["rewrites"].extend(changes)
        diagnostics[name] = dict(
            index=index,
            rewrites=changes,
            program=block._recipe_program,
            cache_radial=False,
            parameters={k: f"blocks.{index}.{k}" for k, _ in block.named_parameters()},
        )
    core.recipe_spec = deepcopy(spec)
    core.recipe_plan = dict(
        schema=2,
        clouds=deepcopy(spec["clouds"]),
        optimize=optimize,
        fuse_edges=fuse_edges,
        use_cartesian=False,
        requires=asdict(core.requires),
        blocks=diagnostics,
        schedule=core.schedule.copy(),
    )
    record_recipe(core)
    return core


def build(spec, programs, optimize, fuse_edges):
    index = {key: i for i, key in enumerate(programs)}
    core = build_clouds(options(spec), [index[k] for k in spec["schedule"]])
    core.architecture = "recipe"
    return _attach(core, spec, programs, optimize, fuse_edges)


def native_spec(core):
    """Specialize the native interaction template without mutating the Core."""
    from .bind import _template

    spec = _template("tucip")
    p = core.options
    spec.update(
        channels=p.hidden_dim,
        num_rbf=p.num_radial,
        cutoff=p.r_max,
        clouds={k: v for k, v in asdict(p).items() if k not in _SIZES},
    )
    body = spec["blocks"]["first"]
    spec["blocks"] = {f"layer{i}": deepcopy(body) for i in range(len(core.blocks))}
    spec["schedule"] = [f"layer{i}" for i in core.schedule]
    return spec


def bind(core):
    from .ir import check_recipe

    spec = native_spec(core)
    _, programs = check_recipe(spec)
    _attach(core, spec, programs, True, True)
