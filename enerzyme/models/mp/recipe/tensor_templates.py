"""Specialize the shipped matrix recipes to the native stack and charge taps."""

from copy import deepcopy

from .bind import _template
from .ir import _instructions


_CHARGE = dict(
    charge_norm="charge_head.norm",
    charge_in="charge_head.mlp.0",
    charge_hidden="charge_head.mlp.2",
    charge_out="charge_head.mlp.4",
)


def _paths(charged):
    seed = dict(
        pair_mix="embedding.pair_mix",
        init_norm="embedding.init_norm",
        gate_hidden="embedding.linears_scalar.0",
        gate_out="embedding.linears_scalar.1",
    )
    layer = {f"edge_{part}": f"interaction.linears_scalar.{i}" for i, part in enumerate(("in", "hidden", "out"))}
    for i, kind in enumerate("ias"):
        seed[f"radial_{kind}"] = f"embedding.distance_proj{i + 1}"
        seed[f"proj_{kind}"] = f"embedding.linears_tensor.{i}"
        layer[f"proj_{kind}"] = f"interaction.linears_tensor.{i}"
        layer[f"out_{kind}"] = f"interaction.linears_tensor.{i + 3}"
    if charged:
        seed.update(_CHARGE)
        layer.update(_CHARGE)
    return seed, layer, dict(out_norm="out_norm", out_linear="out_linear")


def _charge_history(spec, seed, update, head, depth, width):
    """The standalone program needs one molecular-charge tap per stage.

    The bound preset already collects these for its native head. Its
    interactions only read the latest charge vector and produce its successor.
    """
    taps = [f"tap{k}" for k in range(depth)] + ["q"]
    state = {"tensor": spec["state"]["tensor"]}
    state.update({name: dict(domain="node", irrep="0e", width=width) for name in taps})
    state["history"] = dict(domain="node", irrep="0e", width=len(taps) * width)
    spec["state"] = state
    carry = {key: key for key in ("x", "v", *state)}
    for block in (seed, update):
        for _, op in _instructions(block["ops"], 2):
            if op[0] == "charge_out":
                op[3] = dict(op[3], width=2 * width)
        block["returns"] = dict(carry, tensor="updated", q="corrected", **dict(zip(taps[:-1], taps[1:])))

    # The final feature head concatenates taps in seed-to-last order.
    head["ops"] = [op for op in head["ops"] if op[0] not in ("earlier", "stages")]
    joined = taps[0]
    for index, tap in enumerate(taps[1:], 1):
        label = f"history{index}"
        head["ops"].append([label, "concat", joined, tap])
        joined = label
    head["returns"] = dict(carry, x="feature", v="polar", history=joined)


def make_template(core, name):
    spec = _template(name)
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr)
    seed, update, head = (spec["blocks"][key] for key in ("seed", "update", "project"))
    if core.equivariance_group == "SO(3)":
        # The ordered product has no charge multiplier. The residual square
        # still uses the molecular charge factor in the first TensorNet.
        spec["equivariance_group"] = "SO(3)"
        ops = update["ops"]
        start = next(i for i, op in enumerate(ops) if op[1] == "anticommutator")
        end = next(i for i, op in enumerate(ops) if op[0] == "mixed")
        ops[start : end + 1] = [["ordered", "matrix_product", "node", "message"], ["mixed", "scale", "ordered", 2]]
    charged = name == "tensornet2"
    if charged:
        _charge_history(spec, seed, update, head, len(core.blocks), core.q_dim)
        mode = core.embed.charge_head.charge_balance
        if any(block.charge_head.charge_balance != mode for block in core.blocks):
            raise ValueError("TensorNet2 expects the same charge_balance at each stage")
        if mode != "legacy":
            for block in (seed, update):
                for _, op in _instructions(block["ops"], 2):
                    # The packaged template shares a YAML sequence across stages.
                    if op[1] == "equilibrate_charge" and len(op) == 5:
                        op.append({"mode": mode})
        ports = (["tensor", "q", "total_charge"], ["updated", "corrected"])
    else:
        for op in update["ops"]:
            if op[0] == "offset":
                op[3] = core.charge_scale
        # Compute the total-charge factor once in the native embedding.
        ports = (["tensor", "factor"], ["updated"])

    seed_paths, layer_paths, head_paths = _paths(charged)
    blocks = {f"layer{i}": deepcopy(update) for i in range(len(core.blocks))}
    spec["blocks"] = dict(seed=seed, **blocks, project=head)
    spec["schedule"] = list(spec["blocks"])
    bindings = {key: layer_paths.copy() for key in blocks}
    return spec, seed_paths, bindings, head_paths, dict.fromkeys(blocks, ports)
