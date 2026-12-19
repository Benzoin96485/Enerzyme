"""Actions on lifted molecular sites, moving centers and persistent edge memory."""

import torch
from torch import fx, nn

from ...tucip import CloudBlock, CloudEmbed, CloudLiftLayer, CloudReadout
from ...tucip.embedding import CloudInitializer
from ..nn.field_norm import PerIrrepO3RMSNorm
from .clouds import lower_clouds, native_spec, options
from .ir import Port
from .model_symmetry import _Pipeline, _expect, _standard
from .optimize import plan
from .symmetry import ACTIONS, _analyze_source, _diagnostics, _record, _representations

_RULES = {
    "lift": "Replicate roles per atom. Use species, distances, polar directions and traceless dyads. "
            "Add bounded vector shifts to the parent points. Pair selection depends on scalar radii.",
    "cloud_norm": "Scale scalar, vector and quadrupole channels by functions of their invariant norms.",
    "cloud_pairs": "Index the same candidate pair. Subtract points, soften lengths and form traceless dyads.",
    "gaussian_overlap": "The adjugate transforms by conjugation. Determinant, trace, quadratic forms and "
                        "the determinant clamp are invariant. Applied precision maps vectors to vectors.",
    "cloud_moments": "Contract matched Cartesian axes. A triple product changes by det(Q), so the product "
                     "of the two triples is even. Leave polar and quadrupole message indices free.",
    "scalar_map": "Apply a shared channel map to invariant features on corresponding rows.",
    "vector_memory": "Combine polar directions, memory and tensor-vector products with invariant weights.",
    "restore_edges": "Return both memories to their original candidate rows, preserving inactive rows.",
    "anchor_attention": "Scalar logits, a scalar self anchor and a reindexed neighborhood give scalar weights.",
    "cloud_sum": "Reduce scalar-weighted vectors and traceless tensors over the corresponding incident pairs.",
    "intra_cloud": "Gate by scalar contractions. Contract matrix-vector products and remove tensor traces.",
    "site_step": "Scale a polar update plus the previous displacement by a function of its squared norm. "
                 "Add the result to the initial center, so the translation occurs exactly once.",
    "cloud_shape": "Add scalar identity, weighted dyads and quadrupoles to form A. AA^T transforms by conjugation.",
    "cartesian": "Pair contracted indices by the orthogonal metric and carry the free axes through unchanged.",
    "channels": "Add two matching fields or multiply by a scalar constant.",
    "cloud_readout": "Sum invariant tap projections, relative center lengths, traces, determinants, scalar "
                     "pair energies and species contributions, preserving the parent and role indices.",
}
_OPERATIONS = {
    **{op: op for op in ("cloud_norm", "cloud_pairs", "gaussian_overlap", "cloud_moments", "vector_memory",
                          "restore_edges", "anchor_attention", "cloud_sum", "intra_cloud", "cloud_shape", "site_step")},
    **dict.fromkeys(("cloud_radial", "gaussian_shells", "cloud_features", "scalar_memory", "bond_projection",
                     "attention_projection", "message_projection", "cloud_filters"), "scalar_map"),
    "move_cloud": "site_step", "contract": "cartesian", "add": "channels", "scale": "channels",
}
_DROPOUT = {"scalar_memory", "cloud_sum", "intra_cloud"}


def _action(port):
    kind = port["irrep"]
    if kind == "center":
        return "point"
    if kind in ("covariance", "2e"):
        return "cartesian:2"
    if kind in ("memory", "updated"):
        return "1o" if port["coefficients"] == 3 else "0e"
    if kind in ("vector", "displacement", "covariance_vectors"):
        return "1o"
    if kind.startswith("cartesian:") or kind == "1o":
        return kind
    return "index" if kind == "graph" else "0e"


def _actions(report):
    # The pair IR uses semantic tags for quantities of equal width. In
    # particular memory with three components is polar, unlike scalar memory.
    for node in report["values"].values():
        if node["port"]["domain"] in ("cloud", "cloud_pair", "cloud_edge"):
            node["action"] = _action(node["port"])
    report["representations"].update({
        "point": dict(rotation="wigner_d", degree=1, inversion=-1, translation="add"),
        "1o": dict(rotation="wigner_d", degree=1, inversion=-1),
        "0e": dict(rotation="wigner_d", degree=0, inversion=1),
        "cartesian:2": dict(rotation="conjugation", inversion=1),
        "index": dict(rotation="identity", inversion=1, permutation="induced"),
    })
    if "2e" in report["representations"]:
        report["representations"]["2e"] = dict(rotation="conjugation", inversion=1, traceless=True)
    return report


def trace_clouds(spec, state, programs, report, pipeline):
    """Unroll the actual seven simultaneous returns, preserving fixed lift fields."""
    p = options(spec)
    model = pipeline.core if pipeline else None
    values = report["values"]
    report["assumptions"] = [
        "Nonperiodic molecules. Relabel the atom in each (atom, role) and reindex candidate and active pairs.",
        "Use the standard cloud lift, valid species and fixed group membership. Recompute geometry from Ra. "
        "The ordinary forward has no externally prepared pairs, fixed trajectory or precision override.",
        "Real arithmetic, faithful lowering and defined operations. Differentiate at fixed discrete memberships "
        "away from branch transitions. Hold random masks fixed for spatial transformations.",
    ]
    report["graph"] = dict(edge_set="internal", edge_convention="receiver_i", roles=1 + p.k_bond_splats,
                           radius=p.r_max, max_shift=p.max_shift, periodic=False,
                           paired_triples=p.use_4body_triple, anisotropic=p.anisotropic)
    seeds = ["input.Ra", "input.Za", "input.batch_seg"] if pipeline else []
    first = next(iter(programs.values()))
    if pipeline:
        pipeline.check_programs(programs)
    initial = {}
    for name in (*state, *first.fixed_inputs):
        initial[name] = _record(values, f"initial.{name}", first.ports[name], seeds, "cloud_lift",
                                "initial", "lift", None)
    current = {k: initial[k] for k in state}
    for index, name in enumerate(spec["schedule"]):
        block = programs[name]
        training = model is None or model.blocks[model.schedule[index]].training
        env = {**initial, **current}
        for pos, op in enumerate(block.ops):
            inputs = [env[k] for k in op.inputs]
            rule, issue = _OPERATIONS.get(op.kind), None
            if not rule:
                issue = ("unknown", ACTIONS, f"No cloud action for {op.kind}.")
            elif op.kind in _DROPOUT and p.dropout and training:
                issue = ("conditional", ("permutation",), "Training dropout requires co-permuted masks.")
            for out in op.outputs:
                env[out] = _record(values, f"{index}.{name}.{out}", block.ports[out], inputs,
                                   f"blocks.{name}.ops[{pos}]", op.kind, rule, issue, op.literal)
        current = {k: env[v] for k, v in zip(state, block.returns, strict=True)}
        step = dict(step=index, block=name, cutoff=block.cutoff, returns=current)
        if pipeline:
            step["module"] = f"blocks.{model.schedule[index]}"
        report["steps"].append(step)
    for key, root in current.items():
        report["outputs"][key] = dict(inputs=[root], source_port=values[root]["port"], state=key,
                                      checks=values[root]["checks"], diagnostics=list(_diagnostics(values, [root])))
    report["rules"] = {k: _RULES[k] for k in {n["rule"] for n in values.values()} if k in _RULES}
    report["representations"] = _representations(values)
    return _actions(report)


def _validate(core, spec):
    p = options(spec)
    _expect(getattr(core, "layer_plan", None) is None and not getattr(core, "_precision_steps", None),
            "Cloud fusion and precision plans require separate validation.")
    _expect(not p.direct_forces and type(core.head) is CloudReadout and not core.head.direct_forces,
            "The direct cloud force head has no energy-gradient contract.")
    _expect(len(core.pre_sequence) == 1 and type(core.pre_sequence[0]) is CloudLiftLayer
            and type(core.embed) is CloudEmbed and core.requires.edge_set == "internal",
            "Expected the standard nonperiodic cloud lift and embedding.")
    lift = core.pre_sequence[0]
    init = lift.initializer
    _expect(type(init) is CloudInitializer and not init.wide_centers and not lift.wide_radial
            and not (lift.test_only or lift.test_exclude or lift.train_only or lift.eval_only)
            and core.options == core.embed.options == lift.options == p,
            "Cloud lift or options differ from the declared program.")
    _expect(all(name == alias for layer in (core, lift) for name, alias in layer._name_mapping.items())
            and core._output_fields == {"Ea"}, "Cloud field mapping needs a separate contract.")
    _expect(all(_standard(m) for m in core.modules()), "Unverified cloud hook or forward override.")
    _expect("_messages" not in vars(init) and not {"_cloud_graph", "_atoms", "topology"}.intersection(vars(lift)),
            "Unverified cloud lift override.")
    _expect(core.head.roles == init.n_roles == 1 + p.k_bond_splats
            and core.head.long_range == p.long_range and core.head.covalent_core == p.covalent_core,
            "Cloud parent roles or energy terms disagree.")
    names = list(spec["blocks"])
    _expect(len(names) == len(core.blocks) and core.schedule == [names.index(k) for k in spec["schedule"]],
            "The cloud schedule or sharing differs from the source.")
    if init.anisotropic:
        _expect(type(init.cov_v_proj) is nn.Linear and init.cov_v_proj.bias is None,
                "Initial covariance needs a bias-free vector projection.")
    for block in core.blocks:
        _expect(type(block) is CloudBlock and block.n_roles == core.head.roles and block.max_shift == p.max_shift
                and block.anisotropic == init.anisotropic == p.anisotropic and block.use_4body_triple == p.use_4body_triple
                and block.dropout == p.dropout and block.r_max == p.r_max,
                "Cloud block options disagree with the lift.")
        _expect(all(type(getattr(block, k)) is nn.Linear and getattr(block, k).bias is None
                    for k in ("v_edge_all", "q_edge_all", "htr_b_out", "v_msg_out", "q_msg_out",
                              "tp_v_all", "tp_q_all", "tp_v_out", "tp_q_out")),
                "Polar and quadrupole channels require bias-free projections.")
        _expect(type(block.norm1) is type(block.norm2) is PerIrrepO3RMSNorm
                and not any(k in vars(block) for k in (*_OPERATIONS, "eager")),
                "Unverified cloud normalization or operation override.")
    for owner in (init, *core.blocks):
        eye = owner.eye3
        _expect(torch.equal(eye, torch.eye(3, device=eye.device, dtype=eye.dtype)),
                "Covariance identity buffer selects a preferred direction.")


def analyze_cloud_model(core):
    """Specialize native blocks or inspect the actual inline cloud program."""
    from .ir import check_recipe

    spec = core.recipe_spec if hasattr(core, "recipe_spec") else native_spec(core)
    _validate(core, spec)
    _, programs = check_recipe(spec)
    for block, program in zip(core.blocks, programs.values(), strict=True):
        if hasattr(core, "recipe_spec"):
            target, _ = plan(program, core.recipe_plan["optimize"], fuse_edges=core.recipe_plan["fuse_edges"])
            fn = getattr(block, "fn", None)
            _expect(isinstance(fn, fx.GraphModule) and str(fn.graph) == str(lower_clouds(target).graph),
                    "The lifted graph differs from the declared cloud block.")
        else:
            _expect(not hasattr(block, "fn"), "Native cloud block replaced by an unverified graph.")
    pipeline = _Pipeline(core, spec)
    source = _analyze_source(spec, pipeline)
    features = source.pop("outputs")
    # CloudReadout projects the initial features, every intermediate tap
    # and the final state. The parent energy also depends on the nuclei.
    fields = ("x", "v", "q", "mu", "sigma")
    roots = [f"initial.{k}" for k in (*fields, "mu0")]
    roots.extend(step["returns"][k] for step in source["steps"] for k in fields)
    roots.extend(["input.Ra", "input.Za", "input.batch_seg", "input.N"])
    energy = _record(pipeline.values, "Core.Ea", Port("node", "0e", 1), roots, "Core.head",
                     "CloudReadout", "cloud_readout", None)
    source["rules"]["cloud_readout"] = _RULES["cloud_readout"]
    pipeline.fields["Ea"] = ("Ea", energy)
    pipeline.layers.extend([
        dict(location="pre_sequence[0]", operation="CloudLiftLayer", active=True, training=core.pre_sequence[0].training),
        dict(location="Core.head", operation="CloudReadout", active=True, training=core.head.training,
             long_range=core.head.long_range, covalent_core=core.head.covalent_core, outputs={"Ea": energy}),
    ])
    return _actions(pipeline.finish(source, features))
