"""PENNe equations, force fitting, batch isolation, and deployable layer stacks."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from enerzyme.models.ff import build_model, get_ff_core
from enerzyme.models.layers.virtual_sites import VirtualSiteEmbeddingLayer
from enerzyme.models.mp.core import ComposableCore
from enerzyme.models.presets import default_params


def _model(**options):
    torch.manual_seed(17)
    p, layers = default_params("penne")
    p.update(dim_embedding=12, vector_channels=3, num_sites=2, num_rbf=5)
    layers[3]["params"].update(message_hidden=[20, 16], **options)
    layers[4]["params"] = {"readout_hidden": [18, 14]}
    layers[5]["params"]["scf_tol"] = 1.e-10
    return build_model("penne", layers, p, 0).double()


def _inputs():
    pos = torch.tensor([[0., 0., 0.], [1.2, 0., 0.], [-.4, 1., .2], [4.9, -.2, .3],
                        [-.1, 0., .1]], dtype=torch.double)
    seg = torch.tensor([0, 0, 0, 0, 1])
    i, j = ((seg[:, None] == seg) & ~torch.eye(5, dtype=torch.bool)).nonzero().T
    return dict(Ra=pos.requires_grad_(), Za=torch.tensor([1, 6, 8, 1, 6]), batch_seg=seg, N=[4, 1],
                idx_i=i, idx_j=j, Q=torch.tensor([0., 1.]), Q_init_a=pos.new_tensor([-1., 0., .5, .5, 1.]))


def test_registry_yaml_and_layer_boundaries():
    folder = Path(__file__).resolve().parents[1] / "enerzyme/config"
    factory, params, layers = get_ff_core("PENNe")
    for file, name in (("penne_layers_example.yaml", "FF01"), ("train.yaml", "FF43")):
        config = yaml.safe_load((folder / file).read_text())["Modelhub"]["internal_FFs"][name]
        assert config["build_params"] == params and config["layers"] == layers
    m = build_model("penne", verbose=0).double()
    assert isinstance(m, ComposableCore)
    assert m._output_fields == {"atom_feature", "atom_vector_feature", "charge_feature"}
    assert len(m.blocks) == 4 and m.dim_feature_out == 64
    assert [b.cutoff for b in m.blocks] == [6., 6., 6., 4.]
    out = m(_inputs())
    torch.testing.assert_close(out["Embd"][0], out["E_mbd_a"][:4].sum())
    assert out["atom_vector_feature"].shape == (5, 3, 8)
    assert out["site_offset"].shape == (5, 4, 3)
    assert (out["site_offset"].norm(dim=-1) <= .8).all()
    assert ((out["site_width"] >= .01) & (out["site_width"] <= .2)).all()
    torch.testing.assert_close(out["core_charge"] + 4 * out["site_charge"], out["Qa"])
    torch.testing.assert_close(out["Qa"][:4].sum(), out["Qa"].new_zeros(()))
    assert out["Qa"][4] == 1 and out["Fa"][4].count_nonzero() == 0
    with pytest.raises(ValueError, match="layer_cutoffs"):
        factory(cutoff_sr=5.)


def test_direct_message_equations():
    # Reconstruct S1–S7 one edge at a time, without any graph scatter or caching.
    m = _model()
    data = m.pre_sequence(_inputs())
    h, core, q = (data[k] for k in ("atom_embedding", "initial_core", "initial_charge"))
    c = m.vector_channels
    v = h.new_zeros(len(h), 3, c)
    for block in m.blocks:
        updated, vector, charge = h.clone(), v.clone(), q.clone()
        augmented = torch.cat((h, core[:, None], ((q - core) / c)[:, None].expand(-1, c)), 1)
        for i, j in zip(data["idx_i"], data["idx_j"]):
            r = data["Ra"][i] - data["Ra"][j]
            d = r.norm()
            if d >= block.cutoff:
                continue

            def basis(length):
                x = length / block.cutoff
                return torch.sin(torch.pi * torch.arange(1, 6, dtype=h.dtype) * x[..., None]) * (1 - x[..., None]).relu()**6

            rv = r[:, None] + v[i]
            features = basis(d)
            if not block.first:
                vv = (rv[:, :, None] - v[j, :, None, :]).norm(dim=0) - d
                features = torch.cat([features, basis(rv.norm(dim=0)).flatten(), vv.flatten()])
            left, right = block.nodes.weight.chunk(2, 0)
            inputs = block.geometry.weight @ features + left @ augmented[i] + right @ augmented[j]
            raw = block.experts[int(data["Za"][i] != 1)](inputs)
            w = 0.01 * (1 - d / block.cutoff)**2
            updated[i] += w * raw[:-c-1]
            vector[i] += w * .5 * raw[-c:].tanh() * rv
            charge[i] -= w * raw[-c-1]
            charge[j] += w * raw[-c-1]
        h, v, q = updated, vector, charge
    out = m._forward(data)
    for name, ref in zip(("atom_feature", "atom_vector_feature", "charge_feature"), (h, v, q)):
        torch.testing.assert_close(out[name], ref, atol=1.e-10, rtol=1.e-9)


def test_reference_tiling_and_force_gradients():
    dense = _model(prune_edges=False, route_experts=False, chunk_size=0)
    tiled = _model(chunk_size=3)
    tiled.post_sequence[1].pair_chunk = 2
    tiled.post_sequence[2].pair_chunk = 2
    tiled.load_state_dict(dense.state_dict())

    def fit(model):
        out = model(_inputs())
        (out["Fa"].square().mean() + out["E"].square().mean()).backward()
        grads = {k: p.grad for k, p in model.named_parameters()}
        assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
        assert grads["blocks.0.geometry.weight"].abs().max() > 0
        assert grads["post_sequence.0.project.weight"].abs().max() > 0
        return {k: out[k] for k in ("E", "Fa", "Qa", "site_offset", "drude_offset")}, grads

    torch.testing.assert_close(fit(tiled), fit(dense), rtol=1.e-8, atol=1.e-8)


@pytest.mark.parametrize("groups", [100, 512])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA reduction"))])
def test_resonant_charge_cancellation_is_checked_per_structure(groups, device):
    # Each three equivalent sites share -1 e. Grouping the negatives first
    # exposes both FP32 summation error and rounding of the individual thirds.
    layer = VirtualSiteEmbeddingLayer(8).to(device, torch.float32)
    q = torch.tensor([-1 / 3] * (3 * groups) + [1.] * groups + [.5, .5], dtype=torch.float32, device=device)
    z = torch.ones(len(q), dtype=torch.long, device=device)
    batch = torch.zeros_like(z)
    batch[-2:] = 1
    target = q.new_tensor([0., 1.])
    out = layer.get_output(z, q, target, batch)
    torch.testing.assert_close(out["initial_charge"], q, rtol=0, atol=0)
    # The large structure's numerical allowance must not mask an error in the small one.
    with pytest.raises(ValueError, match="sum to Q"):
        layer.get_output(z, q, target + q.new_tensor([0., 5.e-5]), batch)
    with pytest.raises(ValueError, match="sum to Q"):
        layer.get_output(z, q, target.flip(0), batch)
    # FP64 inputs still use the original tolerance even on a float32 model.
    precise = q.double()
    precise[:3 * groups] = -1 / 3
    with pytest.raises(ValueError, match="sum to Q"):
        layer.get_output(z, precise, target + q.new_tensor([2.e-5, 0.]), batch)


def test_ase_infers_resonant_charge_in_double_precision():
    from ase import Atoms
    from enerzyme.tasks.calculator import ASECalculator

    q = np.array([-1 / 3] * 300 + [1.] * 100, dtype=np.float32)
    atoms = Atoms(numbers=np.ones(len(q), dtype=int))
    atoms.new_array("Q_init_a", q)
    model = _model().float().eval()
    calc = ASECalculator(model=model, dtype=torch.float32, device="cpu")
    inputs = calc._prepare_input(atoms)
    assert inputs["Q"].item() == pytest.approx(q.sum(dtype=np.float64), abs=1.e-10)
    model.pre_sequence[-1](inputs)
    atoms.info["charge"] = 1.
    with pytest.raises(ValueError, match="sum to Q"):
        model.pre_sequence[-1](calc._prepare_input(atoms))


def test_input_charges_and_ase_cache():
    from ase import Atoms
    from enerzyme.tasks.calculator import ASECalculator
    from enerzyme.tasks.md_pairs import molecular_pair_cutoff

    m = _model().eval()
    assert molecular_pair_cutoff(m) == 6.
    inputs = _inputs()
    inputs.pop("Q_init_a")
    torch.testing.assert_close(m(inputs)["initial_charge"], inputs["Ra"].new_tensor([0., 0., 0., 0., 1.]))
    m.pre_sequence[-1].require_resonant = True
    with pytest.raises(ValueError, match="Q_init_a"):
        m(inputs)
    with pytest.raises(ValueError, match="sum to Q"):
        m({**_inputs(), "Q": torch.zeros(2)})
    atoms = Atoms("HO", positions=[[0, 0, 0], [1.2, 0, 0]])
    atoms.new_array("Q_init_a", np.array([-.5, .5]))
    calc = ASECalculator(model=m, dtype=torch.double, device="cpu")
    atoms.calc = calc
    old = atoms.get_potential_energy()
    atoms.arrays["Q_init_a"] *= 2
    assert "Q_init_a" in calc.check_state(atoms)
    assert old != atoms.get_potential_energy()


def test_empty_radius_graph_and_nonlocal_force():
    m = _model()
    p = torch.tensor([[0., 0., 0.], [10., 0., 0.]], dtype=torch.double, requires_grad=True)
    empty = torch.empty(0, dtype=torch.long)
    inputs = dict(Za=torch.tensor([1, 8]), Ra=p, idx_i=empty, idx_j=empty, Q_init_a=p.new_tensor([-1., 1.]))
    out = m(inputs)
    assert out["Fa"][0, 0] > 3 and out["E_pol_a"].sum() < 0
    assert not out["site_offset"].count_nonzero()
    torch.testing.assert_close(out["Fa"].sum(0), torch.zeros_like(p[0]))
    out["Fa"].square().sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in m.parameters() if t.grad is not None)
    m.post_sequence[1].polarization = False
    nonpol = m(inputs)
    torch.testing.assert_close(out["E"] - nonpol["E"], out["E_pol_a"].sum().reshape(1))
    assert not nonpol["drude_offset"].count_nonzero()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_replay_movement_and_scf_retry(dtype):
    from enerzyme.models.penne.inference import MolecularReplay

    data = _inputs()
    m = _model().to("cuda", dtype).eval()
    m.post_sequence[1].scf_tol = 1.e-4
    batch = {key: data[key][:4].to(device="cuda", dtype=dtype if key != "Za" else torch.long)
             for key in ("Ra", "Za", "Q_init_a")}
    i, j = (~torch.eye(4, device="cuda", dtype=torch.bool)).nonzero().T
    batch.update(idx_i=i, idx_j=j, N=[4], Q=batch["Ra"].new_zeros(1))
    pos = batch["Ra"]
    for steps in (1, 8):
        replay = MolecularReplay(m, batch, scf_steps=steps)
        for shift in (0., .05, 3., 0.):
            r = pos.detach().clone()
            r[1, 1] += shift
            eager = m({**batch, "Ra": r.requires_grad_()})
            current = replay(r)
            assert replay.done.item() == (steps > 1)
            tol = 1.e-4 if dtype == torch.float32 else 1.e-9
            torch.testing.assert_close(current, (eager["E"], eager["Fa"]), atol=tol, rtol=tol)
