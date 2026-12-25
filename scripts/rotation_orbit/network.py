"""Handwritten replay of the two-block EquiformerV3 source and shared local bounds."""

import numpy as np
import torch
from flint import arb

from enerzyme.certification._orbit.ffn_grid import gated_grid
from enerzyme.certification._orbit.frames import jd_residual
from enerzyme.certification._orbit.jets import (
    Jet,
    activate,
    cat,
    constant,
    graph_attention,
    multiply,
    zeros,
)
from enerzyme.certification._orbit.scores import normalized_scores
from enerzyme.certification._orbit.network import (
    array,
    degree_linear,
    extra_maps,
    fresh_maps,
    geometry,
    grid_maps,
    layer_norm,
    linear,
    order_linear,
    product,
    scalar,
    scalar_branch,
    seed,
    sphere_norm,
    swiglu,
    total,
)
from enerzyme.models.mp.equivariant.rotation.wigner_jd import _Jd


def radial(block, rbf, src, dst):
    e = np.concatenate(
        [array(block.op_source_embedding.weight[src]), array(block.op_target_embedding.weight[dst])]
    )
    x = cat([rbf, constant(e, len(rbf.j))])
    for mod in block.op_rad_func.net:
        if isinstance(mod, torch.nn.Linear):
            x = linear(mod)(x)
        elif isinstance(mod, torch.nn.LayerNorm):
            x = layer_norm(x, mod)
        elif isinstance(mod, torch.nn.SiLU):
            x = activate(x)
        else:
            raise ValueError(type(mod))
    return x


def edge(block, pair, rad, frame, local):
    # The radial network is independent of the orientation.
    if rad.r != 0 or rad.g != 0:
        raise ValueError("unexpected orientation dependence of radial features")
    k = len(pair.a)
    # Apply the gate first to charge the frame error on the actual
    # modulated features in the value and scalar-gate branches.
    gates = rad.a.reshape(k, 3, -1)[:, [0, 1, 1, 1, 2, 2, 2, 2, 2]]
    gated = frame.apply(multiply(pair.view(-1), Jet(gates.reshape(k, -1))).view(9, -1))
    a = order_linear(gated, block.op_so2_linear_1)
    width = a.v.shape[-1] // 2
    split = block.op_alpha_dot.weight.numel()
    projection, gate_map = extra_maps(block.op_so2_linear_1, (split, 3 * width))
    scalar_gates = gate_map(Jet(gated.a[:, :3].reshape(k, -1), gated.r, gated.g, gated.gap))
    # For scores, commute the degree-wise gate through the Wigner blocks
    # to contract it with the full score derivative on the m=0 rows.
    rotated = frame.apply(pair)
    zonal = Jet(rotated.a[:, :3].reshape(k, -1), rotated.r, rotated.g, rotated.gap)
    norm = block.op_alpha_norm
    scores = normalized_scores(
        zonal,
        rad,
        projection,
        array(norm.weight),
        array(norm.bias),
        norm.eps,
        arb(block.op_activated.alpha),
        array(block.op_alpha_dot.weight),
    )
    beta = activate(scalar_gates.part(slice(2 * width, None)), sigmoid=True)
    z = local.split(a, frame.twist)
    act = multiply(z, beta) + seed(swiglu(scalar_gates, width))
    return scores, order_linear(act, block.op_so2_linear_2)


def ffn(block, residual, world):
    x = sphere_norm(residual, block.op_norm_2)
    up, down = grid_maps(block.op_up, block.op_down, block.op_grid_linear_1, block.op_grid_linear_2)
    split = degree_linear(x, block.op_up, up, folded_bias=True)
    width = split.v.shape[-1] // 2
    left, right = split.part(slice(width)), split.part(slice(width, None))
    a = world.split(split)
    gate_map = linear(block.op_gate)
    raw = gate_map(scalar(x))
    gate = activate(raw, sigmoid=True)
    grid = degree_linear(multiply(a, gate), block.op_down, down)
    grid = gated_grid(x, gate_map, up, down, left, right, gate, raw, world, a, grid)
    return residual + grid + seed(scalar_branch(block.op_scalar_mlp, block.op_down, scalar(x)))


@fresh_maps()
def evaluate(model, data, record):
    """One connected graph. Source endpoints are swapped, then edge_sign=-1."""
    pos, species = array(data["Ra"]), data["Za"].tolist()
    basis = next(m for m in model.pre_sequence if hasattr(m, "coeff"))
    embedding = next(m for m in model.pre_sequence if hasattr(m, "embedding"))
    jd = jd_residual(_Jd[1].numpy(), _Jd[2].numpy())
    edges = [[] for _ in species]
    for i, j, off in zip(data["idx_i"].tolist(), data["idx_j"].tolist(), array(data["offsets"]), strict=True):
        if i == j:
            raise ValueError("self edges are outside this experiment")
        edges[j].append((i, *geometry(pos, off, i, j, basis, jd)))
    initial, first, last = [b.fn for b in model.blocks]
    nodes = []
    for j, incoming in enumerate(edges):
        x = constant(array(embedding.weight[species[j]]), pos.size)
        base = seed(linear(initial.op_projection)(x))
        terms = []
        for i, frame, window, rbf in incoming:
            rad = radial(initial, rbf, species[i], species[j])
            local = zeros(base.a.shape)
            local[:, :3] = multiply(rad, window).a.reshape(len(local), 3, -1)
            terms.append(frame.apply(Jet(local), inverse=True))
        nodes.append(base + total(terms).scale(1 / arb(15.57930850982666)))
    record("seed", nodes)
    for name, block in (("first", first), ("final", last)):
        grid = block.op_act.so3_grid
        local = product(grid.to_grid_mat, grid.from_grid_mat, local=True)
        world = product(block.op_grid.matrix, block.op_coefficients.matrix)
        h = [sphere_norm(x, block.op_norm_1) for x in nodes]
        residuals = []
        for j, incoming in enumerate(edges):
            logits, windows, values = [], [], []
            for i, frame, window, rbf in incoming:
                rad = radial(block, rbf, species[i], species[j])
                logit, value = edge(block, cat([h[i], h[j]]), rad, frame, local)
                logits.append(logit)
                windows.append(window)
                values.append(frame.apply(value, inverse=True))
            aggregate = graph_attention(logits, windows, arb(1e-16), values)
            residuals.append(nodes[j] + degree_linear(aggregate, block.op_proj))
        record(name + ".attention", residuals)
        nodes = [ffn(block, x, world) for x in residuals]
        record(name + ".ffn", nodes)
    out = [linear(model.post_sequence[0].head)(scalar(sphere_norm(x, last.op_norm))) for x in nodes]
    result = total(out)
    record("energy", [result])
    return result
