"""Full-molecule xPaiNN messages factored into radial and angular moments.

For a radial basis B and filter coefficients W, the scalar message is
sum_k W[k,c] * sum_j B[i,j,k] * source[j,c]. The equivariant edge message
uses the same contraction with B[i,j,k] * Y_lm[i,j]. This places the hidden
channels on atoms and computes each complete receiver row with matrix products.
"""

import torch
from torch.utils.checkpoint import checkpoint


def _radial_and_harmonics(embedding, pos, first, stop):
    vec = pos[first:stop, None] - pos[None, :]
    nodes = torch.arange(len(pos), device=pos.device)
    pair = nodes[first:stop, None] != nodes[None, :]
    # The rectangular tile includes its diagonal. Give these dummy edges a
    # regular direction before calling Bessel functions, then zero their weight.
    vec = torch.where(pair[..., None], vec, 1.0)
    flat = vec.reshape(-1, 3)
    dist = torch.linalg.vector_norm(flat, dim=-1, keepdim=True)
    rbf = embedding.rbf(dist)
    radial = torch.cat((rbf, torch.ones_like(dist)), dim=-1)
    radial = radial * (embedding.cutoff_fn(dist) * pair.reshape(-1, 1))
    unit = torch.nn.functional.normalize(flat[:, [1, 2, 0]], dim=-1)
    y = embedding.sph_harm.sph_func(embedding.edge_irreps.lmax, *unit.unbind(dim=-1))
    rows = stop - first
    return (radial.view(rows, len(pos), -1).transpose(1, 2).contiguous(),
            y.view(rows, len(pos), -1).transpose(1, 2))


def _contract(irreps, radial, harmonics, source, edge_sources, radial_weights, edge_weights, scalar_dim):
    # The radial linear map has one coefficient per (frequency, channel).
    # It can act on a sum over senders because its weights are independent
    # of the edge. The last radial channel carries its learned bias.
    combined = ((radial @ source) * radial_weights).sum(dim=1)
    scalar, state = combined[:, :scalar_dim], combined[:, scalar_dim:]
    parts = []
    for (mul, ir), features, weight in zip(irreps, edge_sources, edge_weights):
        if ir.l == 0:
            # Component-normalized Y_0^0 is one for every direction.
            parts.append(((radial @ features) * weight).sum(dim=1))
            continue
        basis = harmonics[:, ir.l**2:(ir.l + 1)**2]
        angular_radial = basis[:, :, None, :] * radial[:, None, :, :]
        rows = radial.shape[0]
        moments = (angular_radial.flatten(1, 2) @ features).view(rows, ir.dim, radial.shape[1], mul)
        parts.append((moments * weight).sum(dim=2).transpose(1, 2).reshape(rows, mul * ir.dim))
    angular = torch.cat(parts, dim=-1)
    return scalar, (state + angular if state.shape[1] else angular)


def _receiver_messages(embedding, pos, first, stop, sources):
    return _contract(embedding.edge_irreps, *_radial_and_harmonics(embedding, pos, first, stop), *sources)


def _sender_features(message, embedding, scalar, equi, first_block):
    projected = message.scalar_mlp(message.norm(scalar))
    sizes = (message.edge_num_irreps, message.edge_num_irreps, message.node_dim)
    state_gate, edge_gate, scalar_gate = projected.split(sizes, dim=1)
    # Coupling an irrep to a 0e gate is diagonal in its magnetic index.
    # Use the configured tensor product to retain its normalization.
    edge = message.rsh_conv(torch.ones_like(equi), edge_gate)
    linear = message.rbf_lin
    coeff = torch.cat((linear.weight, linear.bias[:, None]), dim=1).T
    state_w, edge_w, scalar_w = coeff.split(sizes, dim=1)
    mult = [mul for mul, ir in embedding.edge_irreps]
    source, weights = scalar_gate, scalar_w
    if not (first_block and type(message.o3norm) is torch.nn.Identity):
        state = message.rsh_conv(message.o3norm(equi), state_gate)
        state_w = torch.cat([w.repeat_interleave(ir.dim, dim=1)
                             for w, (_, ir) in zip(state_w.split(mult, dim=1), embedding.edge_irreps)], dim=1)
        source = torch.cat((source, state), dim=1)
        weights = torch.cat((weights, state_w), dim=1)
    edge_sources = [edge[:, sl].reshape(len(edge), mul, ir.dim)[:, :, 0].contiguous()
                    for sl, (mul, ir) in zip(embedding.edge_irreps.slices(), embedding.edge_irreps)]
    return source, edge_sources, weights, edge_w.split(mult, dim=1), message.node_dim


def full_graph_atomic_energies(core, inputs, rows, *, share_geometry=False):
    embedding = core.embed.embedding
    pos = inputs["Ra"]
    scalar = embedding.node_lin(embedding.int2c1e(inputs["Za"]))
    equi = scalar.new_zeros((len(pos), embedding.edge_irreps.dim))
    slices = [(first, min(first + rows, len(pos))) for first in range(0, len(pos), rows)]
    if share_geometry:
        geometry = [checkpoint(_radial_and_harmonics, embedding, pos, first, stop,
                               use_reentrant=False, preserve_rng_state=False) for first, stop in slices]
    for depth, index in enumerate(core.schedule):
        block = core.blocks[index]
        sources = _sender_features(block.message, embedding, scalar, equi, depth == 0)
        if share_geometry:
            parts = [checkpoint(_contract, embedding.edge_irreps, radial, harmonic, *sources,
                                use_reentrant=False, preserve_rng_state=False) for radial, harmonic in geometry]
        else:
            parts = [checkpoint(_receiver_messages, embedding, pos, first, stop, sources,
                                use_reentrant=False, preserve_rng_state=False) for first, stop in slices]
        ds, de = (torch.cat(p, dim=0) for p in zip(*parts))
        scalar, equi = block.update(scalar + ds, equi + de)
    return core.head.output.out_mlp(scalar).squeeze(-1)
