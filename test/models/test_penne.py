"""PENNe equations, force fitting, batch isolation, and deployable layer stacks."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from enerzyme.models.ff import build_model, get_ff_core
from enerzyme.models.layers.penne_radial import PENNeRadialLayer
from enerzyme.models.layers.virtual_sites import VirtualSiteEmbeddingLayer
from enerzyme.models.mp.core import ComposableCore
from enerzyme.models.presets import default_params


def _model(*, legacy=False, **options):
    torch.manual_seed(17)
    p, layers = default_params("penne")
    if legacy:
        layers = [layer for layer in layers if layer["name"] != "PENNeRadial"]
    p.update(dim_embedding=12, vector_channels=3, num_sites=2, num_rbf=5)
    named = {layer["name"]: layer for layer in layers}
    named["Core"]["params"].update(message_hidden=[20, 16], **options)
    named["VirtualSiteReadout"]["params"] = {"readout_hidden": [18, 14]}
    named["DrudeEnergy"]["params"]["scf_tol"] = 1.e-10
    return build_model("penne", layers, p, 0).double()


def _inputs():
    pos = torch.tensor([[0., 0., 0.], [1.2, 0., 0.], [-.4, 1., .2], [4.9, -.2, .3],
                        [-.1, 0., .1]], dtype=torch.double)
    seg = torch.tensor([0, 0, 0, 0, 1])
    i, j = ((seg[:, None] == seg) & ~torch.eye(5, dtype=torch.bool)).nonzero().T
    return dict(Ra=pos.requires_grad_(), Za=torch.tensor([1, 6, 8, 1, 6]), batch_seg=seg, N=[4, 1],
                idx_i=i, idx_j=j, Q=torch.tensor([0., 1.]), Q_init_a=pos.new_tensor([-1., 0., .5, .5, 1.]))


def test_registry_yaml_and_layer_boundaries():
    folder = Path(__file__).resolve().parents[2] / "enerzyme/config"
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


def test_static_modes_are_shared_and_direct_overrides_skip_the_provider(monkeypatch):
    from enerzyme.models.layers import penne_radial

    model = _model()
    legacy = _model(legacy=True)
    assert isinstance(model.pre_sequence[3], VirtualSiteEmbeddingLayer)
    assert isinstance(model.pre_sequence[4], PENNeRadialLayer)
    assert model.pre_sequence[4].cutoffs == (6., 4.)
    assert model.modes_per_cutoff == 5 and model.num_rbf == 10
    assert "pre_sequence.3.species.weight" in model.state_dict()
    assert not model.pre_sequence[4].state_dict()
    legacy.load_state_dict(model.state_dict(), strict=True)
    calls = []
    expand = penne_radial.fourier

    def record(distance, cutoff, modes):
        calls.append(cutoff)
        return expand(distance, cutoff, modes)

    monkeypatch.setattr(penne_radial, "fourier", record)
    data = model.pre_sequence(_inputs())
    assert data["rbf"].shape == (data["Dij_sr"].numel(), 10)
    assert calls == [6., 4.]
    expected = model.get_output(**data)
    zeros = torch.zeros_like(data["rbf"])
    changed = model.get_output(**dict(data, rbf=zeros))
    assert not torch.equal(changed["atom_feature"], expected["atom_feature"])
    with pytest.raises(ValueError, match="rbf"):
        model.get_output(**dict(data, rbf=zeros[:, :5]))
    assert calls == [6., 4.]
    data.pop("rbf")
    torch.testing.assert_close(legacy.get_output(**data), expected)
    assert calls == [6., 4., 6., 4.]


@pytest.mark.parametrize("route_experts", [False, True])
@pytest.mark.parametrize("chunk_size", [0, 3])
def test_fixed_site_edges_recompute_radials_on_the_buffered_graph(route_experts, chunk_size):
    model = _model(route_experts=route_experts, chunk_size=chunk_size)
    data = model.pre_sequence(_inputs())
    expected = model.get_output(**data)
    groups = {}
    for cutoff in (6., 4.):
        keep = (data["Dij_sr"] < cutoff + .5).nonzero().flatten()
        hydrogen = data["Za"][data["idx_i_sr"][keep]] == 1
        routes = (hydrogen.nonzero().flatten(), (~hydrogen).nonzero().flatten()) if route_experts else hydrogen
        groups[cutoff] = keep, routes
    data.pop("rbf")
    actual = model.get_output(**data, _site_edges=groups)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("md_limit", [0, 2])
def test_nuclear_fourier_respects_tile_budget(md_limit, monkeypatch):
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
    from enerzyme.models.penne import interaction

    model = _model(chunk_size=3 if not md_limit else 0)
    sizes = []
    expand = interaction.fourier

    def record(distance, cutoff, modes):
        if distance.ndim == 1:
            sizes.append(distance.numel())
        return expand(distance, cutoff, modes)

    monkeypatch.setattr(interaction, "fourier", record)
    with md_inference_kernels(edge_limit=md_limit):
        data = model.pre_sequence(_inputs())
        assert data["rbf"].shape == (data["idx_i_sr"].numel(), 0)
        out = model.get_output(**data)
        out["atom_feature"].square().sum().backward()
    assert max(sizes) == (md_limit or 3)
    assert torch.isfinite(data["Ra"].grad).all()


def test_penne_radial_output_layout():
    from enerzyme.models.presets.penne import penne

    layer = PENNeRadialLayer(6., layer_cutoffs=[4., 6., 4.], modes_per_cutoff=3).double()
    r = torch.tensor([.25, 5., 7.])
    radial = layer.get_rbf(r)
    assert radial.dtype == torch.double and radial.shape == (3, 6)
    assert not radial[1, :3].count_nonzero()
    assert radial[1, 3:].count_nonzero() and not radial[2].count_nonzero()
    with pytest.raises(ValueError, match="cutoff order"):
        penne(num_rbf=3, built_layers=[layer])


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


def test_compiled_site_forces_include_scf_and_mixed_gradients():
    model = _model()
    data = _inputs()
    graphs = []

    def capture(graph, inputs):
        graphs.append({node.target for node in graph.graph.nodes if node.op == "call_function"})
        return graph.forward

    def fit(run, owner=model):
        out = run(data)
        loss = out["Fa"].square().sum() + out["E"].square().sum()
        return out["E"], out["Fa"], out["drude_offset"], torch.autograd.grad(loss, tuple(owner.parameters()))

    expected = fit(model)
    compiled = torch.compile(model, backend=capture)
    torch.testing.assert_close(fit(compiled), expected, atol=1.e-10, rtol=1.e-9)
    from torch._functorch import config as autograd_config
    fallback = not hasattr(autograd_config, "force_non_lazy_backward_lowering")
    if fallback:
        # On older PyTorch, arbitrary backends may delegate to Inductor
        # without backward guards. Check the fallback and exercise the
        # joint VJP directly with a plain FX backend. Dynamo 2.5 cannot
        # trace nonzero inside VJP, so use the equivalent dense experts.
        from enerzyme.models.layers.compiled_grad import compiled_coordinate_vjp
        assert not graphs
        dense = _model(prune_edges=False, route_experts=False)
        dense.load_state_dict(model.state_dict())
        joint = fit(lambda inputs: compiled_coordinate_vjp(dense, inputs, backend=capture), dense)
        torch.testing.assert_close(joint, expected, atol=1.e-10, rtol=1.e-9)
    assert any(torch.ops.enerzyme.drude_equilibrium.default in ops and torch.nn.functional.linear in ops
               for ops in graphs)
    with pytest.raises(ValueError if fallback else RuntimeError, match="sum to Q"):
        compiled(dict(data, Q=data["Q"] + 1))
    model.post_sequence[1].scf_steps = 1
    with pytest.raises(RuntimeError, match="converge"):
        compiled(data)
    assert torch.is_grad_enabled()
    assert not torch._C._are_functorch_transforms_active()
    # An aborted VJP must leave checkpointing available on the same thread.
    with torch.autograd.graph.saved_tensors_hooks(lambda x: x, lambda x: x):
        data["Ra"].square().sum().backward()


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
    sites = next(layer for layer in model.pre_sequence if isinstance(layer, VirtualSiteEmbeddingLayer))
    sites(inputs)
    atoms.info["charge"] = 1.
    with pytest.raises(ValueError, match="sum to Q"):
        sites(calc._prepare_input(atoms))


def test_input_charges_and_ase_cache():
    from ase import Atoms
    from enerzyme.tasks.calculator import ASECalculator
    from enerzyme.tasks.md_pairs import molecular_pair_cutoff

    m = _model().eval()
    assert molecular_pair_cutoff(m) == 6.
    inputs = _inputs()
    inputs.pop("Q_init_a")
    torch.testing.assert_close(m(inputs)["initial_charge"], inputs["Ra"].new_tensor([0., 0., 0., 0., 1.]))
    next(layer for layer in m.pre_sequence if isinstance(layer, VirtualSiteEmbeddingLayer)).require_resonant = True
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


def _declarative(optimize=True):
    from enerzyme.diagnostics.harness import build, recipe_pipeline

    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_penne.yaml"
    layers, params = recipe_pipeline(path)
    params["optimize"] = optimize
    recipe = build("recipe", layers, params).double()
    recipe.post_sequence[1].scf_tol = 1.e-10
    return recipe


def _matched_sites(optimize):
    native = _model(layer_cutoffs=(6., 4.))
    recipe = _declarative(optimize)
    pairs = []

    def copy(a, b):
        b.load_state_dict(a.state_dict(), strict=True)
        pairs.extend((param, b.get_parameter(key)) for key, param in a.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for block, program in zip(native.blocks, recipe.blocks[1:], strict=True):
        fn = program.fn
        copy(block.nodes, fn.op_nodes)
        copy(block.geometry, fn.op_geometry)
        for expert, names in zip(block.experts, (("h1", "h2", "hydrogen"), ("z1", "z2", "heavy"))):
            for layer, name in zip(expert[::2], names, strict=True):
                copy(layer, getattr(fn, f"op_{name}"))
    assert {a for a, _ in pairs} == set(native.parameters())
    assert {b for _, b in pairs} == set(recipe.parameters())
    return native, recipe, pairs


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("kind", ["batch", "periodic", "isolated"])
def test_recipe_virtual_sites_match_native_response_and_force_loss(optimize, kind):
    from enerzyme.models.mp.fusion import compile_layers

    native, recipe, pairs = _matched_sites(optimize)
    assert recipe._joint_cpu_force_inference
    assert recipe._cpu_force_training_option == native._cpu_force_training_option
    compile_layers(recipe, enabled=optimize)

    def evaluate(model):
        data = _inputs()
        if kind == "periodic":
            model.post_sequence[2].tail = False
            cell = 20 * torch.eye(3, dtype=torch.double)
            data = dict(Za=torch.tensor([1, 8]), cell=cell, pbc=torch.ones(3),
                        Ra=cell.new_tensor([[19.1, 0., .2], [1., 0., 0.]], requires_grad=True),
                        idx_i=torch.tensor([0, 1]), idx_j=torch.tensor([1, 0]),
                        offsets=torch.stack([cell[0], -cell[0]]), Q_init_a=cell.new_tensor([.55, -.55]))
        if kind == "isolated":
            data.update(idx_i=data["idx_i"][:0], idx_j=data["idx_j"][:0])
        result = model(data)
        (result["E"].sum() + .01 * result["Fa"].square().sum()).backward()
        return {key: result[key] for key in ("E", "Fa", "Qa", "drude_offset", "site_offset",
                                             "E_pol_a", "atom_feature", "atom_vector_feature")}

    expected, actual = evaluate(native), evaluate(recipe)
    torch.testing.assert_close(actual, expected, atol=1.e-9, rtol=1.e-9)
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1.e-9, rtol=1.e-9)


def test_recipe_site_geometry_schema():
    import json
    from enerzyme.models.mp.recipe import check_recipe
    from enerzyme.diagnostics.harness import recipe_pipeline

    jsonschema = pytest.importorskip("jsonschema")
    folder = Path(__file__).resolve().parents[2] / "enerzyme/config"
    _, params = recipe_pipeline(folder / "recipe_penne.yaml")
    spec = dict(params["recipe"], channels=12, num_rbf=10, cutoff=6.)
    schema = json.loads((folder / "recipes/recipe.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(spec)
    for invalid in (dict(spec, vectors=False), dict(spec, vector_channels=0)):
        assert not validator.is_valid(invalid)
        with pytest.raises(ValueError, match="vector_channels"):
            check_recipe(invalid)
    ops = spec["blocks"]["move"]["ops"]
    for kind, key in (("windowed_sine", "modes"), ("power_window", "power"), ("species_select", "element")):
        group = ops[-1]["sequence"] if kind == "species_select" else ops
        options = next(line[-1] for line in group if isinstance(line, list) and line[1] == kind)
        value, options[key] = options[key], 0
        assert not validator.is_valid(spec)
        with pytest.raises(ValueError, match=kind):
            check_recipe(spec)
        options[key] = value
    next(op for op in ops if isinstance(op, list) and op[1] == "pair_distance")[2] = "bond_length"
    with pytest.raises(ValueError, match="pair_distance"):
        check_recipe(spec)
