"""Optional upstream checks. Put Hyra-results/AI4Science/hyff/src on PYTHONPATH.

The reference models are initialized locally. Compare the learned short-range
energy before element offsets, pair terms, ZBL and long-range contributions.
"""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.hyff import build_params


def _copy_v1(block, ref):
    block.sender.load_state_dict(ref.scalar_message.state_dict())
    block.radial.load_state_dict(ref.radial_filter.state_dict())
    block.s_out.load_state_dict(ref.edge_scalar_out.state_dict())
    for name, prefix in (("v", "vector"), ("t", "tensor")):
        for direction in ("in", "out"):
            key = f"edge_{prefix}_{direction}"
            if hasattr(ref, key):
                getattr(block, f"{name}_{direction}").load_state_dict(getattr(ref, key).state_dict())
        weights = [getattr(ref, f"{prefix}_{suffix}").weight for suffix in ("u", "v")]
        getattr(block, f"{name}_mix").weight.copy_(torch.cat(weights))
    if block.cross:
        block.cross_gain.copy_(torch.stack([ref.vector_tensor_gain, ref.vector_vector_gain]))
    block.closure.weight.copy_(
        torch.cat([ref.invariant_vector_out.weight, ref.invariant_tensor_out.weight], 1)
    )
    for index, expert in enumerate(ref.update_mlp.experts):
        block.expert.first[index].copy_(expert[0].weight)
        block.expert.bias[index].copy_(expert[0].bias)
        block.expert.second[index].copy_(expert[2].weight)
        block.expert.bias_out[index].copy_(expert[2].bias)


def _copy_flash(block, ref):
    block.radial[0].load_state_dict(ref.radial_fc1[0].state_dict())
    block.radial[2].load_state_dict(ref.radial_fc1[2].state_dict())
    block.radial[4].load_state_dict(ref.radial_fc2.state_dict())
    if hasattr(ref, "out"):
        for name in ("norm", "sender", "receiver", "out"):
            getattr(block, name).load_state_dict(getattr(ref, name).state_dict())
        return
    block.sender.load_state_dict(ref.sender_proj.state_dict())
    block.receiver.load_state_dict(ref.receiver_proj.state_dict())
    block.exponent.copy_(ref.deg_logit)
    block.s_out.load_state_dict(ref.edge_scalar_out.state_dict())
    if not block.scalar_only:
        block.v_mix.load_state_dict(ref.vector_uv.state_dict())
        block.t_mix.load_state_dict(ref.tensor_uv.state_dict())
        block.closure.load_state_dict(ref.invariant_out.state_dict())
        block.cross_gain.copy_(torch.stack([ref.vector_tensor_gain, ref.vector_vector_gain]))
    block.attention.score.load_state_dict(ref.elec_attn.score_mlp.state_dict())
    block.attention.inject.load_state_dict(ref.elec_attn.inject.state_dict())
    block.expert.condition.load_state_dict(ref.update_mlp.condition.state_dict())
    for key, source in (
        ("down", "w_in"),
        ("first", "w_gate_up"),
        ("bias", "bias"),
        ("second", "w_down"),
        ("up", "w_out"),
    ):
        getattr(block.expert, key).copy_(getattr(ref.update_mlp, source)[1:])
    block.expert.gain.copy_(ref.update_mlp.out_gate)


def _copy_pro(block, ref):
    for name, layer in (
        ("sender", ref.src_scalar),
        ("receiver", ref.dst_scalar),
        ("rbf", ref.radial[0]),
        ("up", ref.mlp.inp),
        ("down", ref.mlp.out),
        ("agg", ref.agg_out),
        ("to_scalar", ref.ffn.to_scalar),
        ("grid_scalar", ref.ffn.scalar_in),
    ):
        getattr(block, name).load_state_dict(layer.state_dict())
    block.condition.weight.copy_(torch.cat([ref.rad_src.weight, ref.rad_dst.weight]))
    block.filter[1].load_state_dict(ref.radial[2].state_dict())
    block.filter[3].weight.copy_(ref.radial_out.weight[: block.filter[3].out_features])
    block.inv.weight.copy_(torch.cat([ref.inv_u.weight, ref.inv_v.weight], -1))
    block.grid_in.weight.copy_(ref.ffn.maps.weight)
    block.grid_in.gain.copy_(ref.ffn.norm.gain.reshape_as(block.grid_in.gain))
    if block.grid_out is not None:
        block.grid_out.weight.copy_(ref.ffn.out.weight)
    block.bias.copy_(ref.so2[0].b0)
    block.axial.weight.copy_(ref.so2[0].w0.T[:, : block.axial.in_features])
    if not block.first:
        block.project.weight.copy_(torch.cat([ref.src_proj.weight, ref.dst_proj.weight], -1))
        block.project.gain.copy_(ref.x_norm.gain.reshape_as(block.project.gain))
        for layer, weight in zip(block.transverse, ref.so2[0].wm):
            layer.fc.weight.copy_(weight.T)


@pytest.mark.parametrize("preset", ["presto", "mol-flash", "mat-pro"])
def test_short_range_parity(preset):
    hyff = pytest.importorskip("hyff")
    from hyff.models import base_model
    from hyff.models.fast import model as flash
    from hyff.models.flagship import model as pro

    torch.manual_seed(251)
    config = Path(hyff.__file__).parent / "checkpoints" / preset / "weights.json"
    cfg = json.loads(config.read_text())["model_config"]
    params = build_params(preset)
    if preset == "mat-pro":
        cfg.update(
            hidden=16,
            channels=8,
            edge_channels=4,
            mlp_hidden=32,
            ffn_channels=16,
            radial_hidden=16,
            long_range_mode="none",
            zbl=False,
        )
        params.update(
            dim_embedding=16,
            tensor_channels=8,
            edge_channels=4,
            mlp_hidden=32,
            ffn_channels=16,
            radial_hidden=16,
            readout_hidden=8,
        )
    module, transfer = {
        "presto": (base_model, _copy_v1),
        "mol-flash": (flash, _copy_flash),
        "mat-pro": (pro, _copy_pro),
    }[preset]
    ref = module.build_model(cfg).double().eval()
    model = build_model("hyff", build_params=params, verbose=0).double().eval()
    embed = model.pre_sequence[-1]
    readout = model.post_sequence[0]
    with torch.no_grad():
        if preset == "presto":
            embed.element.weight.copy_(ref.embedding.weight[:84])
            embed.condition.weight.copy_(ref.state_projection.weight)
        else:
            chem = ref.chem_embedding if preset == "mol-flash" else ref.chem
            embed.element.weight.copy_(chem(torch.arange(params["max_Za"] + 1)))
            embed.condition.weight.copy_(ref.state_proj.weight)
            embed.project.load_state_dict(ref.init_scalar.state_dict())
        if preset == "mol-flash":
            model.embed.chem.weight.copy_(ref.radial_src.weight)
        for block, source in zip(model.blocks, ref.blocks):
            transfer(block, source)
        for i, head in enumerate(readout.heads):
            head.load_state_dict(ref.readouts["3" if preset == "mol-flash" else i].state_dict())
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.3], [-1.2, 0.4, 0.7], [2.7, 0.3, -0.4], [4.0, 1.0, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    z = torch.tensor([6, 1, 8, 7, 1])
    i, j = torch.where(~torch.eye(len(z), dtype=torch.bool))
    batch = torch.zeros_like(z)
    charge = pos.new_ones(1)
    observed = []
    for layer in ref.readouts.values() if preset == "mol-flash" else ref.readouts:
        layer.register_forward_hook(lambda _, args, out: observed.append(out))
    ref(
        dict(
            positions=pos,
            atomic_numbers=z,
            edge_index=(j, i),
            batch=batch,
            ptr=torch.tensor([0, len(z)]),
            total_charge=charge,
            multiplicity=charge + 1,
        )
    )
    energy = sum(x.sum() for x in observed) / len(observed) ** 0.5
    force = -torch.autograd.grad(energy, pos)[0]
    result = model(dict(Ra=pos, Za=z, idx_i=i, idx_j=j, Q=charge, S=charge, batch_seg=batch))
    torch.testing.assert_close(result["E"].sum(), energy, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(result["Fa"], force, atol=1e-8, rtol=1e-6)


def test_projector_mixing_matches_upstream():
    pytest.importorskip("hyff")
    from hyff.models.efm_backbone import GeneralEdgeFrameMixing
    from hyff.models.l2_potential import _quadrupole

    from enerzyme.models.hyff.common import switch
    from enerzyme.models.hyff.frame import FrameMixing
    from enerzyme.models.mp.block import BlockState
    from enerzyme.models.mp.graph import GraphContext

    torch.manual_seed(23)
    ref = GeneralEdgeFrameMixing(12, 6, 8, 8, 2, False, 0.25, layers=3).double()
    native = FrameMixing(12, 6, 8, 4, 1, 3.5, True).double()
    for layer, old in zip(native.exit, [ref.exit_scalar, ref.exit_vector, ref.exit_tensor]):
        old.load_state_dict(layer.state_dict())  # upstream normally initializes exits to zero
    for attr in ("scalar", "vector", "tensor"):
        getattr(native, attr[0]).load_state_dict(getattr(ref, "node_" + attr).state_dict())
    native.radial.load_state_dict(ref.radial.state_dict())
    for key in ("m0", "gate", "m1", "m2"):
        old = getattr(ref, key + "_a" if key in ("m1", "m2") else key)
        getattr(native.layers[0], key).load_state_dict(old.state_dict())
    for new, old in zip(native.layers[1:], ref.layers):
        new.load_state_dict(old.state_dict())
    i, j = torch.where(~torch.eye(5, dtype=torch.bool))
    pos = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
    vec = pos[j] - pos[i]
    r = vec.norm(dim=-1)
    u = vec / r[:, None]
    rbf, s = torch.randn(len(i), 8).double(), torch.randn(5, 12).double()
    v, t = torch.randn(5, 3, 6).double(), torch.randn(5, 5, 6).double()
    graph = GraphContext(i, j, 5, vec=vec, dist=r, rbf=rbf)
    # Upstream STF coordinates in the order (xx-yy, xy, xz, yz, xx+yy-2zz).
    xyz = torch.eye(3, dtype=torch.double)
    basis = torch.stack(
        [torch.autograd.functional.hessian(lambda x: 0.5 * _quadrupole(x)[k], xyz[0]) for k in range(5)]
    )
    native_out = native(s, BlockState(s, (v, t), aux={"stf": basis}), graph)
    expected = ref(s, v, t, rbf, u, _quadrupole(u), j, i, switch(r, 3.5, 1.0, False))
    torch.testing.assert_close(native_out, expected)
