"""Public reference runs must match inputs and differentiate the same objective."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from enerzyme.certification import load_model
from scripts.audits.contacts import audit_public_variants as variants
from scripts.audits.contacts import check_crystal_releases as release
from scripts.benchmarks.architectures import bench_periodic, bench_references


def crystal(**kwargs):
    return dict(dict(z=[6, 8], R=[[[5.5, .1, .5], [.2, .3, .1]],
                                  [[5.7, .1, .4], [.2, .3, .1]]],
                     cell=np.eye(3)*6.8, pbc=True), **kwargs)


@pytest.mark.parametrize("changes", [
    {"pbc": [1, 1, 0]}, {"cell": np.zeros((3, 3))}, {"z": [1]}, {"z": [1, 2.5]},
    {"R": np.empty((0, 2, 3))}, {"R": np.full((2, 2, 3), np.nan)},
])
def test_invalid_reference_trajectory(tmp_path, changes):
    path = tmp_path / "bad.npz"
    np.savez(path, **crystal(**changes))
    with pytest.raises(ValueError):
        list(release._frames([path]))
    with pytest.raises(ValueError):
        list(variants.periodic_frames(path, 5.))


def test_public_variant_audit_rejects_nonfinite_reference():
    # A NaN cannot count as zero error in a running maximum.
    def reference(frame):
        return frame["Ra"].new_tensor(0.), torch.full_like(frame["Ra"], float("nan"))

    name = "mattersim_v1_1m"
    with pytest.raises(ValueError, match="nonfinite max_force_error"):
        variants.audit(variants.build(name), name, reference)


def test_reference_replay_requires_same_release_trajectory_and_order(tmp_path, monkeypatch, capsys):
    path, ref = tmp_path / "input.npz", tmp_path / "ref.jsonl"
    np.savez(path, **crystal())
    key, _ = next(release._frames([path], [1]))
    name = "mattersim_v1_1m"
    fields = dict(E=1., Fa=np.zeros((2, 3)).tolist(), stress=np.eye(3).tolist())
    monkeypatch.setattr(release, "_release", lambda p: (name, "known"))
    monkeypatch.setattr(release, "_port", lambda *a: lambda atoms: fields)
    monkeypatch.setattr(sys, "argv", ["script", "model.pt", str(path), "--frames", "1", "--reference", str(ref)])
    for change in ({"release": "other"}, {"frame": 0}, {"sha256": "other"}, {"Fa": [1, 2, 3]}, {"E": np.nan}):
        ref.write_text(json.dumps(dict(dict(key, **fields, model=name, release="known"), **change)))
        with pytest.raises(ValueError):
            release.main()
    ref.write_text(json.dumps(dict(key, **fields, model=name, release="known")))
    release.main()
    assert json.loads(capsys.readouterr().out)["max_abs"] == dict(E=0., Fa=0., stress=0.)


def test_joint_benchmark_includes_stress_loss_and_keeps_image_vectors(tmp_path):
    path = tmp_path / "crystal.npz"
    np.savez(path, **crystal())
    key, atoms = next(release._frames([path]))
    graph = release._gg_graph(key, atoms, "cpu")
    assert key["pairs"] == len(graph["idx_i"]) and key["pairs"] > 0
    torch.testing.assert_close(graph["offsets"], graph["cell_offsets"] @ graph["cell"])
    assert graph["offsets"].abs().max() > 0
    graph = release.material_graph(atoms, "cpu")
    net = load_model("schnet", init_seed=105, dtype=torch.float32).train()
    args = SimpleNamespace(repeats=1, warmup=1, md_kernels=False, replay=False, ggnn_compiled=False, schedule="joint")
    runs = bench_periodic._pair(args, net, graph, {}, "schnet")
    assert len(runs["separate"]["times_ms"]) == 2
    args.grouped_linears = True
    with pytest.raises(ValueError, match="Incomplete multi-output"):
        bench_periodic._pair(args, net, graph, {}, "schnet")
    for delta in runs["joint"]["differences"]:
        assert set(delta) == {"E", "Fa", "stress", "grad"}
        for item in delta.values():
            assert item["reference_norm"] > 0
            assert item["max_scaled"] < 1e-5


@torch.random.fork_rng(devices=[])
def test_mptrj_named_routes_preserve_weights_rng_and_periodic_derivatives():
    from ase import Atoms
    from enerzyme.certification.inputs import model_digest
    from enerzyme.models.mp.recipe.receivers import MaskedReceivers
    from enerzyme.models.presets.so2 import equiformer_v3
    from scripts.audits.contacts.uno_crystal_models import MPTrj
    from scripts.benchmarks.architectures import bench_mptrj

    # Build a one-block source state with the release's aliases, energy scale
    # and a reference table shorter than its learned embedding.
    torch.random.default_generator.manual_seed(53)
    common = dict(
        num_layers=1, num_heads=2, attn_hidden_channels=8, attn_alpha_channels=4,
        attn_value_channels=4, ffn_hidden_channels=16, edge_channels=8, lmax=2, mmax=1,
        norm_type="merge_layer_norm", use_add_merge=False, use_rad_l_parametrization=True,
        use_grid_mlp=True, use_attn_renorm=True, attn_activation="sep-merge_gates2_swiglu_mem",
        ffn_activation="sep-merge_gates2_swiglu", softcap=None,
    )
    grid = [8, 8]
    cfg = dict(common, num_channels=8, num_radial_basis=8, max_num_elements=16, max_neighbors=300,
               max_radius=6., avg_num_nodes=1, attn_grid_resolution_list=grid, ffn_grid_resolution_list=grid)
    base = equiformer_v3(**common, dim_embedding=8, num_rbf=8, max_Za=15, sphere_channels=8,
                         attn_grid_resolution=grid, ffn_grid_resolution=grid, cutoff_sr=6.)
    state = {"sphere_embedding.weight": torch.randn(16, 8), "distance_expansion.offset": torch.linspace(0., 6., 8)}
    for root, module in [("so3_rotation", base.embed.rotation), ("edge_degree_embedding", base.embed.degree),
                         ("blocks.0", base.blocks[0].module), ("norm", base.head.norm),
                         ("energy_block.linear_1", torch.nn.Linear(8, 16)), ("energy_block.linear_2", torch.nn.Linear(16, 1))]:
        state.update({f"{root}.{key}": x for key, x in module.state_dict().items()})
    state.update({f"blocks.0.so3_rotation.{k}": v for k, v in base.embed.rotation.state_dict().items()})
    refs = torch.linspace(-2., 2., 14)
    ck = dict(config=dict(model=cfg), state_dict=state,
              normalizers=dict(energy=dict(mean=torch.tensor(0.), rmsd=torch.tensor(.8125))),
              elementrefs=dict(energy=dict(element_references=refs)))
    rng = torch.get_rng_state()
    atoms = Atoms("CO", positions=[[.2, .4, .1], [4.1, 3.3, 2.5]], cell=[5.3, 5.7, 5.6], pbc=True)
    for backend, dtype in (("native", torch.float64), ("recipe", torch.float64), ("recipe", torch.float32)):
        port = MPTrj(ck).to(dtype=dtype).eval().requires_grad_(False)
        named = port.named(block_backend=backend)
        port.references = refs.double()
        assert torch.equal(rng, torch.get_rng_state())
        assert named._certification_tensors_sha256 == model_digest(named)
        assert "release_sha256" not in named._certification_source
        assert named._certification_source["block_backend"] == backend
        torch.testing.assert_close(named.post_sequence[1].shifts["Ea"], refs.double())
        if backend == "recipe":
            assert MaskedReceivers(named).expected == ["blocks.0"]
        graph, _ = bench_mptrj._graph(atoms, "rotated", "cpu", dtype)
        assert port.core_params["attn_activation"] == common["attn_activation"]
        for stress in (False, True):
            expected = bench_mptrj._step(graph, stress)(port)
            actual = bench_mptrj._named_step(graph, stress)(named)
            assert actual["E"].dtype == torch.double
            torch.testing.assert_close(actual, expected, atol=1.e-10 if dtype == torch.double else 1.e-5, rtol=0.)


def test_mptrj_self_image_work_and_paired_failures():
    from ase import Atoms
    from scripts.benchmarks.architectures import bench_mptrj

    # Six nearest images, no coordinate forces. With E = sum |v|^2, the
    # right-strain derivative is 4 a^2 I, including the two axial images.
    atom = Atoms("Si", positions=[[0., 0., 0.]], cell=5. * np.eye(3), pbc=True)
    graph, info = bench_mptrj._graph(atom, "original", "cpu", torch.double)
    assert (info["pairs"], info["self_poles"], info["other_poles"]) == (6, 2, 0)
    order = []

    def net(name):
        def call(z, edges, vectors):
            order.append(name)
            return vectors.square().sum()
        return call

    nets = dict(upstream=net("A"), uno=net("B"))
    row = bench_mptrj._pair(nets, graph, True, 1, 2, True)
    assert order == list("ABBAAB")
    assert row["first"]["uno"] == row["first"]["upstream"]
    value = row["first"]["uno"]
    np.testing.assert_allclose(value["stress"], 4. / 5. * np.eye(3))
    assert value["Fa"] == [[0., 0., 0.]] and value["E"] == 150.
    assert row["checks"][-1]["direct"]["stress"]["max_abs"] == 0
    nets["upstream"] = lambda z, edges, v: v.sum() * float("nan")
    bad = bench_mptrj._pair(nets, graph, True, 1, 2, False)
    # Self-image coordinate forces stay zero when the energy slope is singular.
    assert bad["nonfinite"] == {"upstream.E": [0], "upstream.stress": list(range(9))}
    assert "times_ms" not in bad
    json.dumps(bad, allow_nan=False)


def test_mptrj_polar_probe_rotates_periodic_images():
    from ase import Atoms
    from scripts.benchmarks.architectures import bench_mptrj

    pair = Atoms("CO", positions=[[2., 1., 1.], [.7, .9, .4]], cell=np.eye(3) * 5.5, pbc=True)
    reference = None
    for pose in ("original", "polar", "rotated"):
        graph, info = bench_mptrj._graph(pair, pose, "cpu", torch.double)
        i, j = graph["edge"]
        xyz = graph["Ra"]
        d = (xyz[i] - xyz[j] + graph["offsets"]).norm(dim=-1)
        if reference is None:
            reference = d
        torch.testing.assert_close(d, reference, rtol=1.e-13, atol=1.e-13)
        if pose == "polar":
            assert info["other_poles"] >= 2
        if pose == "rotated":
            assert info["masked"] == 0


def test_periodic_benchmark_pairs_same_sweeps_with_publisher_references(monkeypatch, tmp_path):
    path = tmp_path / "crystal.npz"
    np.savez(path, **crystal())
    key, atoms = next(release._frames([path]))
    graph = release._gg_graph(key, atoms, "cpu")

    def prediction(offset):
        # Each arm has a first call and one last snapshot in each order.
        values = iter([0., offset + 10., offset + 20.])
        return lambda *args: dict(E=torch.tensor([next(values)]))

    def measure(step, *args, samples, memory_stats, **kwargs):
        samples.append(1.)
        memory_stats.update(incremental_peak_mib=0.)
        return 0., 0., step()

    def capture(steps, *args):
        assert args[-1] == ("rms", "sh", "layouts")
        targets = {"md_replay": 4., "md_rms_replay": 5., "md_rms_sh_replay": 7.,
                   "md_rms_sh_layouts_replay": 9., "compiled_replay": 8.}
        for k, offset in targets.items():
            steps[k] = prediction(offset)
            steps[k]()  # _capture calls each graph once before timing.
        return {k: {} for k in targets}

    monkeypatch.setattr(bench_periodic, "_step", lambda net, fields, joint, *a, **k: prediction(float(joint)))
    monkeypatch.setattr(bench_periodic, "measure_steps", measure)
    monkeypatch.setattr(bench_periodic, "_capture", capture)
    upstream = dict(publisher=prediction(2.), compiled=prediction(6.))
    args = SimpleNamespace(repeats=1, warmup=1, md_kernels=False, replay=True, ggnn_compiled=True,
                           ggnn_replay=True, schedule="joint", frozen_rms=True, frozen_sh=True, frozen_layouts=True)
    runs = bench_periodic._pair(args, SimpleNamespace(training=False), graph, upstream, release._FLASH)
    assert set(runs["joint"]["against"]) == set(upstream)
    assert set(runs["md_replay"]["against"]) == {"compiled_replay"}
    assert "against" not in runs["publisher"] and "against" not in runs["compiled_replay"]
    for name, control, errors in [
        ("separate", "publisher", [2 / 13, 2 / 23]),
        ("joint", "compiled", [5 / 17, 5 / 27]),
        ("md_replay", "compiled_replay", [4 / 19, 4 / 29]),
        ("md_rms_replay", "compiled_replay", [3 / 19, 3 / 29]),
    ]:
        rows = runs[name]["against"][control]
        assert [row["E"]["max_scaled"] for row in rows] == pytest.approx(errors)
    direct = runs["md_rms_replay"]["against_unfused_rms"]
    assert [row["E"]["max_scaled"] for row in direct] == pytest.approx([1 / 15, 1 / 25])
    direct = runs["md_rms_sh_replay"]["against_unfused_sh"]
    assert [row["E"]["max_scaled"] for row in direct] == pytest.approx([2 / 16, 2 / 26])
    last = runs["md_rms_sh_layouts_replay"]
    for field, expected in (("against_unfused_layouts", [2 / 18, 2 / 28]), ("against_unfused", [5 / 15, 5 / 25])):
        assert [row["E"]["max_scaled"] for row in last[field]] == pytest.approx(expected)


def test_frozen_benchmark_requires_forward_and_vjp_inside_capture():
    counts = dict(attempts=12, forward=12, vjp=8, higher=0, captured=3, captured_vjp=2)
    bench_periodic._require_frozen("rms", counts)
    for invalid in (dict(captured=0), dict(captured_vjp=0), dict(vjp=7), dict(attempts=13),
                    dict(unavailable=True), dict(higher=1)):
        with pytest.raises(ValueError, match="Incomplete frozen rms"):
            bench_periodic._require_frozen("rms", {**counts, **invalid})

    counts.update(bmm_attempts=12, bmm=12, captured_bmm=2, captured_bmm_vjp=1)
    bench_periodic._require_frozen("layouts", counts)
    for invalid in (dict(bmm=11), dict(bmm_attempts=13), dict(captured_bmm_vjp=0), dict(captured_bmm=1)):
        with pytest.raises(ValueError, match="Incomplete frozen layouts"):
            bench_periodic._require_frozen("layouts", {**counts, **invalid})


def test_cpu_product_benchmark_counts_dispatch_and_checks_stress_gradients(tmp_path):
    path = tmp_path / "crystal.npz"
    np.savez(path, **crystal())
    key, atoms = next(release._frames([path]))
    graph = release._gg_graph(key, atoms, "cpu")
    spec = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/weighted_paths.yaml"
    net = load_model(spec, init_seed=17, dtype=torch.float32).train()
    args = SimpleNamespace(repeats=1, warmup=1, md_kernels=False, replay=False, ggnn_compiled=False, schedule="bmm")
    runs = bench_periodic._pair(args, net, graph, {}, release._FLASH)
    counts = runs["bmm"]["forward_dispatch"]
    assert counts["attempts"] == counts["executed"] > 0
    for delta in runs["bmm"]["differences"]:
        assert delta.keys() == {"E", "Fa", "stress", "grad"}
        assert max(d["max_scaled"] for d in delta.values()) < 1.e-4
    other = load_model("schnet", init_seed=39, dtype=torch.float32)
    with pytest.raises(ValueError, match="Incomplete CPU bmm"):
        bench_periodic._pair(args, other, graph, {}, release._FLASH)
    args.schedule = "grouped"
    with pytest.raises(ValueError, match="Incomplete CPU grouped"):
        bench_periodic._pair(args, net, graph, {}, release._FLASH)  # receiver products only
    dynamic = load_model(spec.parents[1] / "recipe_equflashv2.yaml", init_seed=17, dtype=torch.float32).train()
    args.per_atom = True
    runs = bench_periodic._pair(args, dynamic, graph, {}, release._FLASH)
    assert runs["bmm"]["forward_dispatch"]["executed"] > 0
    trial = runs["grouped"]
    assert len(trial["against_bmm"]) == 2
    for comparison in trial["against_bmm"]:
        assert comparison["grad"]["components"] > 1
        assert all(v["outside_1e_4"] == 0 for v in comparison.values())
    assert 0 < trial["forward_dispatch"]["shared_right"] < trial["forward_dispatch"]["executed"]
    for delta in trial["differences"]:
        assert max(d["max_scaled"] for d in delta.values()) < 1.e-4


def _mixed_channels(device, definition):
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    spec = Path(__file__).resolve().parents[2] / definition
    net = load_model(spec, init_seed=17, dtype=torch.float32, device=device).train()
    return compile_layers(net, policy=FusionPolicy(algebra=True, max_variants=24, workspace_bytes=64 << 20))


_MIXED = ("enerzyme/config/recipe_equflashv2.yaml", "example/compiler/mixed_channels.yaml")


@pytest.mark.parametrize("definition", _MIXED)
def test_receiver_schedule_only_changes_gathered_products(definition):
    from dataclasses import replace

    from enerzyme.models.mp.equivariant.product_sum import channel_product, product_sum
    from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy
    from enerzyme.models.mp.nn.md_kernels import channel_product_kernels, channel_schedule
    from enerzyme.models.mp.recipe.execution import _channel_choice
    from .test_recipe_node_replay import event, measured

    base = _mixed_channels("cpu", definition).layer_plan.recipe_search.reference
    rows = _channel_choice(base, 1 << 20, "polynomial", cuda=True)
    with pytest.raises(ValueError, match="Overlapping"):
        rows.rewrite(rows.blocks, "change", [rows.key["sites"][0].split(":")[0] + ":change"])
    for schedule in ("channels_last", "segmented"):
        both = _channel_choice(rows, 1 << 20, schedule, cuda=True)
        assert both.key["operations"] == ["polynomial_channel_products", schedule + "_channel_products"]
        assert rows.node_local and both.edge_kernel and not both.node_local and both.atomic_products
        assert len(both.key["sites"]) == 2 * len(rows.key["sites"]) > 0

        def eligible(*points, **changes):
            records = [measured(event(e, **both.key)) for e in points]
            p = FusionPolicy(dict(format=FORMAT, algebra=True, records=records, interpolate_edges=True))
            middle = event(26, **both.key, **changes)
            return p.decide(middle["target"], middle["workload"], 0, node_local=both.node_local,
                            edge_kernel=both.edge_kernel)[0]

        assert eligible(24, 28)
        assert not eligible(24) and not eligible(24, 25)
        assert not eligible(24, 28, nodes=9)
        assert not eligible(24, 28, trainable=[False])
        exact = _channel_choice(replace(rows, node_local=False), 1 << 20, schedule, cuda=True)
        assert not exact.edge_kernel and not exact.node_local
        for block in both.blocks:
            for node in block.fn.graph.nodes:
                if node.target in (channel_product, product_sum):
                    assert node.kwargs["schedule"] == ("polynomial" if node.target is channel_product else schedule)
                    assert node.kwargs["atomic"]
        assert all("schedule" not in node.kwargs for b in base.blocks for node in b.fn.graph.nodes)
    with channel_product_kernels("polynomial_segmented"):
        assert channel_schedule() == "polynomial" and channel_schedule(receiver=True) == "segmented"
    counts = dict(attempts=3, executed=3, polynomial=1, polynomial_attempts=1, segmented=2)
    bench_periodic._check_polynomial("polynomial_segmented", counts)
    with pytest.raises(ValueError, match="segmented"):
        bench_periodic._check_polynomial("polynomial_segmented", dict(counts, segmented=1))


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")
@pytest.mark.parametrize("definition", _MIXED)
def test_mixed_gather_and_row_schedule_with_stress_loss(tmp_path, monkeypatch, definition):
    from importlib import import_module
    from enerzyme.models.mp.calibration import _step_fields
    from enerzyme.models.mp.fusion_cost import trace_fusions
    from enerzyme.models.mp.nn.md_kernels import channel_product_kernels

    pytest.importorskip("triton")
    net = _mixed_channels("cuda", definition)
    path = tmp_path / "crystal.npz"
    np.savez(path, **crystal())
    key, atoms = next(release._frames([path]))
    graph = release._gg_graph(key, atoms.repeat(2), "cuda")
    step = bench_periodic._step(net, _step_fields(release._port_fields(graph), True), True, True, per_atom=True)
    policy = net.layer_plan.policy

    def run(trial=None):
        policy._trial = trial
        with trace_fusions() as events:
            fields = {k: v.detach() for k, v in step().items()}
        return (fields, {k: p.grad for k, p in net.named_parameters()}), events

    expected, trials = run()
    for schedule in ("channels_last", "segmented"):
        operations = ["polynomial_channel_products", schedule + "_channel_products"]
        trial, = (e["workload"] for e in trials if e["workload"].get("operations") == operations)
        actual, events = run(trial)
        assert any(e["selected"] and e["workload"] == trial for e in events)
        torch.testing.assert_close(actual, expected, rtol=1.e-4, atol=1.e-4)
        with monkeypatch.context() as patch:
            patch.setattr(import_module("enerzyme.models.mp.equivariant.product_sum"), "_accelerated", lambda *a: None)
            retried, events = run(trial)
        assert any(e["reason"] == "backend declined" and e["workload"] == trial for e in events)
        torch.testing.assert_close(retried, expected)
    with channel_product_kernels("polynomial_segmented") as counts:
        manual, _ = run()
    bench_periodic._check_polynomial("polynomial_segmented", counts)
    torch.testing.assert_close(manual, expected, rtol=1.e-4, atol=1.e-4)


def test_multiple_linear_outputs_keep_periodic_gradients(tmp_path):
    path = tmp_path / "crystal.npz"
    np.savez(path, **crystal())
    key, atoms = next(release._frames([path]))
    graph = release._gg_graph(key, atoms, "cpu")
    net = load_model("equflash_v2", init_seed=13, dtype=torch.float32).train()
    args = SimpleNamespace(repeats=1, warmup=1, md_kernels=False, replay=False, ggnn_compiled=False,
                           schedule="joint", per_atom=True, grouped_linears=True)
    linears = bench_periodic._pair(args, net, graph, {}, release._FLASH)["joint_linears"]
    assert linears["control"] == "joint"
    dispatch = linears["projection_dispatch"]
    assert dispatch["attempts"] == dispatch["executed"] > 0
    assert all(not item["outside_1e_4"] for d in linears["differences"] for item in d.values())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tiled_periodic_benchmark_includes_joint_stress_and_training_gradients(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable.")
    path = tmp_path / "crystal.npz"
    np.savez(path, **crystal())
    key, atoms = next(release._frames([path]))
    graph = release._gg_graph(key, atoms.repeat(2), device)
    model = load_model("painn", block_backend="recipe", init_seed=105, dtype=torch.float32, device=device).train()
    args = SimpleNamespace(tile=[5, len(graph["idx_i"])], schedule="segmented", warmup=1, repeats=2)
    runs = bench_periodic._tiles(args, model, graph)
    assert set(runs) == {"plain", "5"}
    assert len(runs["5"]["times"]) == 2
    assert (runs["5"]["peak_mib"] is None) == (device == "cpu")
    for check in ("comparison", "repeat"):
        delta = runs["5"][check]
        assert delta["dL"]["elements"] > 0 and delta["dL"]["outside"] == 0
        for key in ("E", "Fa", "stress"):
            assert delta[key]["max_scaled"] < 1e-4
    json.dumps(runs, allow_nan=False)
    # A missing or invalid dL must not show up as zero outliers.
    parameter = next(p for p in model.parameters() if p.grad is not None)
    with parameter.register_hook(lambda grad: grad * float("nan")):
        with pytest.raises(ValueError, match="nonfinite"):
            bench_periodic._tiles(args, model, graph)


@pytest.mark.parametrize("per_atom", [False, True])
def test_loss_scaling_preserves_reported_total_energy(per_atom):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(2.))

        def forward(self, batch):
            return dict(E=self.w * len(batch["Ra"]), Fa=self.w * batch["Ra"])

    batch, model = {"Ra": torch.ones(4, 3)}, Model()
    run, _, _ = bench_references._runner("schnet", "recipe", None, {"recipe": (model, None)}, batch, per_atom)
    for _ in range(2):
        e, f = run()
        assert e == 8 and f.mean() == 2
        torch.testing.assert_close(model.w.grad, torch.tensor(8. if per_atom else 68.))


@pytest.mark.parametrize("n", range(2, 10))
def test_measurement_order_balances_runtime_slots_and_ordered_pairs(n):
    from collections import Counter
    from enerzyme._execution import measurement_order

    routes = tuple(range(n))
    cycles = 1 + n % 2
    rounds = [measurement_order(routes, i) for i in range(cycles * n)]
    assert all(sorted(order) == list(routes) for order in rounds)
    for slot in zip(*rounds):
        assert Counter(slot) == {i: cycles for i in routes}
    transitions = Counter((a, b) for order in rounds for a, b in zip(order, order[1:]))
    assert transitions == {(a, b): cycles for a in routes for b in routes if a != b}


def test_eager_timers_clear_gradients_once_before_each_call():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(1.))
            self.resets = self.calls = 0

        def zero_grad(self, **kwargs):
            self.resets += 1
            super().zero_grad(**kwargs)

        def forward(self, batch):
            self.calls += 1
            assert self.w.grad is None and self.resets == self.calls
            return dict(E=self.w.view(1), Fa=self.w * batch["Ra"])

    models = {k: (Model(), lambda g: g) for k in ("native", "recipe", "control")}
    rows = bench_references._measure("unused", list(models), (None, models), dict(Ra=torch.ones(2, 3)),
                                    warmup=1, repeats=6, offload_reference=False, check_repeats=True)
    for key, (net, _) in models.items():
        assert net.calls == net.resets == 7
        assert sorted(rows[key]["sample_positions"]) == [0, 0, 1, 1, 2, 2]
        assert all(check["vs_first"]["dL"]["outside"] == 0 for check in rows[key]["repeat_checks"])


def test_repeated_controls_keep_transient_force_and_parameter_outliers(monkeypatch):
    def runner(name, route, *args, **options):
        net = torch.nn.Linear(1, 1, bias=False)
        # Warmup, first sample, one transient excursion, recovery.
        samples = iter([9., 0., float(route == "upstream"), 0.])

        def run():
            v = next(samples)
            net.weight.grad = torch.full_like(net.weight, v)
            return torch.zeros(1), torch.full((2, 3), v)

        return run, net, lambda g: g

    monkeypatch.setattr(bench_references, "_runner", runner)
    rows = bench_references._measure("unused", ["recipe", "upstream"], (None, None), dict(Ra=torch.zeros(2, 3)),
                                    warmup=1, repeats=3, offload_reference=False, check_repeats=True)
    assert rows["recipe"]["vs_upstream"]["Fa"]["outside"] == 0
    second, third = rows["upstream"]["repeat_checks"]
    assert (second["sample"], third["sample"]) == (2, 3)
    assert second["vs_first"]["Fa"]["outside"] == 6
    assert second["vs_first"]["dL"]["worst"]["name"] == "weight"
    assert third["vs_first"]["dL"]["outside"] == 0
    for check in rows["recipe"]["repeat_checks"]:
        assert check["vs_first"]["dL"]["outside"] == check["vs_upstream_first"]["Fa"]["outside"] == 0
    json.dumps(rows, allow_nan=False)


def test_publisher_oom_recovery_supplies_only_correctness():
    def exhausted():
        raise torch.cuda.OutOfMemoryError("still too large")

    def ok():
        return torch.ones(1), torch.zeros(2, 3)

    net = torch.nn.Linear(1, 1).eval()
    steps = dict(upstream=(exhausted, net, None), oeq=(ok, net, None))
    rows = {k: dict(error="CUDA OOM") for k in steps}
    results = {}
    bench_references._recover_reference(steps, rows, results)
    assert list(results) == ["oeq"]
    assert rows["upstream"]["offload_error"] == "CUDA OOM"
    assert rows["oeq"]["correctness_only"] and rows["oeq"]["error"] == "CUDA OOM"
    assert all("median_ms" not in r for r in rows.values())

    def wrong():
        raise RuntimeError("another failure")

    steps["upstream"] = wrong, net, None
    with pytest.raises(RuntimeError, match="another failure"):
        bench_references._recover_reference(steps, rows, {})


def test_benchmark_requires_the_requested_contraction_to_execute():
    from scripts.benchmarks.architectures.bench_references import _require_dispatch

    counts = dict(attempts=3, executed=3, launches=3, reordered=2, segmented=0)
    _require_dispatch("direct", counts)
    _require_dispatch("channels_last", counts)
    with pytest.raises(ValueError, match="Incomplete"):
        _require_dispatch("direct", dict(counts, executed=2))
    with pytest.raises(ValueError, match="segmented"):
        _require_dispatch("segmented", counts)
