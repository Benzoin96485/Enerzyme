"""Movable cloud geometry, recipes and conservative training end to end."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.fusion import FusionPolicy, compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites, load_recipe


CONFIG = Path(__file__).parents[2] / "enerzyme/config"
SMALL = dict(
    hidden_dim=16,
    num_vec_channels=6,
    num_quad_channels=4,
    d_edge_vec=6,
    d_edge_quad=4,
    d_bond_vec=2,
    d_edge=8,
    num_heads=2,
    d_ffn=13,
    num_fourier_shells=3,
    num_torsion=3,
    num_lr_channels=3,
    num_radial=8,
    num_layers=2,
    r_max=3.0,
)


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        yield


def spec():
    doc = load_recipe(CONFIG / "recipe_tucip.yaml")
    return dict(
        doc["Modelhub"]["internal_FFs"]["FF01"]["build_params"]["recipe"],
        channels=196,
        num_rbf=32,
        cutoff=5.5,
    )


def tiny(backend="recipe", **options):
    layers = [
        dict(name="Core", params={**SMALL, **options}),
        dict(name="EnergyReduce"),
        dict(name="Force"),
    ]
    return build_model("TUCIP", layers, dict(block_backend=backend), verbose=0).double()


def batch():
    # Two close nuclei exercise repulsion. A separate pair lies in the skin.
    return dict(
        Ra=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.2, 0.1],
                [1.2, -0.2, 0.7],
                [3.65, 0.2, 0.8],
                [5.0, 2.0, 0.6],
            ],
            dtype=torch.float64,
        ),
        Za=torch.tensor([6, 8, 7, 1, 6]),
        batch_seg=torch.zeros(5, dtype=torch.long),
        N=[5],
    )


def run(model, data):
    return model({**data, "Ra": data["Ra"].clone().requires_grad_()})


def step(model, data):
    model.zero_grad(set_to_none=True)
    out = run(model, data)
    (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return (
        out["E"].detach(),
        out["Fa"].detach(),
        {k: p.grad for k, p in model.named_parameters()},
    )


def test_named_and_shipped_yaml_share_the_native_checkpoint():
    native = build_model("tucip", verbose=0).double()
    assert sum(p.numel() for p in native.parameters()) == 5053668
    expected = step(native, batch())
    for filename in ("tucip_layers_example.yaml", "recipe_tucip.yaml"):
        ff = load_recipe(CONFIG / filename)["Modelhub"]["internal_FFs"]["FF01"]
        model = build_model(
            ff["architecture"], ff.get("layers"), ff["build_params"], verbose=0
        ).double()
        assert model.schedule == list(range(6))
        assert list(dict(model.named_parameters())) == list(
            dict(native.named_parameters())
        )
        model.load_state_dict(native.state_dict(), strict=True)
        native.load_state_dict(model.state_dict(), strict=True)
        assert all(
            isinstance(block.fn, torch.fx.GraphModule)
            and not list(block.fn.parameters())
            for block in model.blocks
        )
        torch.testing.assert_close(step(model, batch()), expected, atol=1e-9, rtol=1e-9)


def test_cloud_schema_and_typed_state_ports():
    document = spec()
    schema = json.loads((CONFIG / "recipes/recipe.schema.json").read_text())
    pytest.importorskip("jsonschema").validate(document, schema)
    state, programs = check_recipe(document)
    assert state["w"].domain == "cloud_edge" and state["mu"].domain == "cloud"
    assert programs["first"].ports["we"].domain == "cloud_pair"


def test_tied_blocks_and_custom_residual_execute():
    document = spec()
    block = document["blocks"]["first"]
    document.update(blocks={"shared": block}, schedule=["shared", "shared"])

    def build():
        return build_model(
            "recipe",
            build_params=dict(
                dim_embedding=196, num_rbf=32, cutoff_sr=5.5, recipe=document
            ),
            verbose=0,
        ).double()

    original = build()
    assert original.schedule == [0, 0] and len(original.blocks) == 1
    block["ops"].append(["weak", "scale", "x_next", 0.7])
    block["returns"].update(x="weak", mu="mu0")
    edited = build()
    edited.load_state_dict(original.state_dict())
    assert not torch.allclose(run(original, batch())["E"], run(edited, batch())["E"])
    assert torch.isfinite(step(edited, batch())[1]).all()


@pytest.mark.parametrize(
    "change", ["motion", "edge", "shape", "options", "unsafe", "version", "arity"]
)
def test_invalid_cloud_program_fails_before_allocation(change):
    document = spec()
    block = document["blocks"]["first"]
    if change == "motion":
        block["ops"][-2][2] = "mu"
    elif change == "edge":
        block["returns"]["b"] = "bs"
    elif change == "shape":
        block["returns"]["sigma"] = "q_next"
    elif change == "options":
        document["clouds"]["d_edge_vec"] = 44
    elif change == "unsafe":
        block["ops"][0][1] = "__getattr__"
    elif change == "version":
        document["schema"] = 1
    else:
        block["ops"][1][0].pop()
    with pytest.raises(ValueError):
        check_recipe(document)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_ragged_batches_and_coincident_centers(k):
    model = tiny(
        k_bond_splats=k, per_element_ref={1: -2.0}, energy_std=2.3, energy_mean=-1.2
    )
    data = batch()
    data["Ra"][2] = data["Ra"][1]
    data.update(batch_seg=torch.tensor([1, 0, 0, 1, 2]), N=[2, 2, 1])
    out = run(model, data)
    for i, n in enumerate(data["N"]):
        select = data["batch_seg"] == i
        single = run(model, dict(Ra=data["Ra"][select], Za=data["Za"][select], N=[n]))
        torch.testing.assert_close(out["E"][i], single["E"][0])
        torch.testing.assert_close(out["Fa"][select], single["Fa"])
        torch.testing.assert_close(out["Ea"][select].sum(), single["E"][0])
    assert torch.equal(out["Fa"][-1], torch.zeros_like(out["Fa"][-1]))
    for grad in step(model, data)[2].values():
        assert grad is None or torch.isfinite(grad).all()
    with pytest.raises(ValueError, match="nonperiodic"):
        run(model, dict(data, cell=torch.eye(3)))


def test_long_range_is_independent_of_local_edges():
    model = tiny()
    data = dict(
        Ra=torch.tensor([[0.0, 0.0, 0.0], [7.0, 0.0, 0.0]], dtype=torch.double),
        Za=torch.tensor([6, 8]),
    )
    out = run(
        model,
        dict(
            data,
            idx_i=torch.tensor([], dtype=torch.long),
            idx_j=torch.tensor([], dtype=torch.long),
        ),
    )
    assert out["Fa"].norm() > 0
    torch.testing.assert_close(
        out["Fa"].sum(0), torch.zeros(3, dtype=torch.double), atol=1e-10, rtol=0
    )
    model.head.long_range = False
    torch.testing.assert_close(run(model, data)["Fa"], torch.zeros_like(out["Fa"]))


def test_migration_bound_shape_and_skin_membership():
    model = tiny(k_bond_splats=2)
    data = batch()
    ctx = model.context(data)
    g, mu0, movable, _ = ctx.cache["cloud_fixed"]
    state = model.embed(data, ctx)
    assert len(mu0) == 15
    coverage = torch.zeros(len(mu0), len(mu0), dtype=torch.bool)
    coverage[g.i, g.j] = True
    assert not coverage.diagonal().any()
    for block in model.blocks:
        state = block(state, ctx)
        _, q, mu, shape = state.equi
        shift = (mu - mu0).norm(dim=-1)
        assert (shift <= movable * model.options.max_shift).all()
        assert shift.max() > 0
        torch.testing.assert_close(mu[::3], data["Ra"])
        assert (torch.linalg.eigvalsh(shape) > 0).all()
        torch.testing.assert_close(
            q.diagonal(dim1=1, dim2=2).sum(-1), torch.zeros_like(q[:, 0, 0])
        )
        close = (torch.cdist(mu, mu) < model.options.r_max).fill_diagonal_(False)
        assert coverage[close].all()


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_frozen_projections_follow_moving_cloud_rows(compact, device):
    from unittest.mock import patch
    from enerzyme.models.mp.recipe import freeze_recipe
    from enerzyme.models.mp.recipe.fixed import _Sparse

    triton = device == "cuda"
    dtype = torch.float32 if triton else torch.float64
    model = tiny(k_bond_splats=1).to(device=device, dtype=dtype).eval()
    with torch.inference_mode():
        snapshot = freeze_recipe(model, triton=triton, compact=compact)
    assert list(model.state_dict()) == list(snapshot.state_dict())
    assert not hasattr(model.blocks[0], "_live_rows")
    ops = {op for op, _ in snapshot.blocks[0]._live_rows.fn.fixed_ops}
    assert {"head_dot", "moments", "reduce_cartesian"} <= ops
    sizes = []
    for n in (5, 3, 5):
        data = batch()
        data.update(Ra=data["Ra"][:n].to(device=device, dtype=dtype), Za=data["Za"][:n].to(device),
                    N=[n], batch_seg=data["batch_seg"][:n].to(device))
        expected = run(model, data)
        with patch.object(_Sparse, "from_indices", wraps=_Sparse.from_indices) as build:
            actual = run(snapshot, data)
        assert build.call_count == (len(model.schedule) if compact else 1)
        sizes.append(len(build.call_args_list[0].args[0]))
        for k in ("E", "Fa"):
            tol = 1e-4 if triton else 1e-10
            torch.testing.assert_close(actual[k], expected[k], atol=tol, rtol=tol)
    assert sizes[0] == sizes[2] > sizes[1]
    snapshot.blocks[0].rbf.d_eff_max *= 1.5
    with pytest.raises(ValueError, match="cloud support"):
        run(snapshot, data)


def test_frozen_cloud_projections_require_linear_maps_and_matching_heads():
    from enerzyme.models.mp.recipe import freeze_recipe

    class Gated(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x).sigmoid()

    net = tiny(num_layers=1).eval()
    block = net.blocks[0]
    old = block.msg_head
    block.msg_head = Gated(old.in_features, old.out_features).double()
    with pytest.raises(ValueError, match="nn.Linear"):
        freeze_recipe(net)
    block.msg_head = old
    original = freeze_recipe(net)
    with pytest.raises(ValueError, match="rebuild the snapshot"):
        original.load_state_dict(net.state_dict())
    block.head_columns.copy_(1 - block.head_columns)
    with pytest.raises(ValueError, match="head layout"):
        freeze_recipe(net)


def test_cloud_support_is_checked_again_after_planning():
    from enerzyme.models.mp.recipe.clouds import support_mismatch
    from enerzyme.models.tucip.inference import MolecularReplay

    model = tiny().eval()
    compile_layers(model, policy=FusionPolicy(algebra=True))
    block = model.blocks[0]

    def candidates():
        with trace_fusions() as events:
            run(model, batch())
        return [e["workload"]["operations"] for e in events]

    assert any("compact_cloud_pairs" in ops for ops in candidates())
    block.htr_b_out.bias = torch.nn.Parameter(block.htr_b_out.weight.new_zeros(block.d_bv))
    assert support_mismatch(model, model.recipe_spec) == ("layer0", "vector_memory")
    assert support_mismatch(model, model.recipe_spec, compact=False) is None
    report = explain_rewrites(model, algebra=True, verify=True)
    assert report["candidates"] and all(
        "compact_cloud_pairs" not in c["operations"] for c in report["candidates"]
    )
    remaining = candidates()
    assert remaining and all("compact_cloud_pairs" not in ops for ops in remaining)
    with pytest.raises(ValueError, match="vector_memory"):
        MolecularReplay(model, batch(), pair_skin=.05)

    block.htr_b_out.bias = None
    block.edge_norm = torch.nn.BatchNorm1d(block.d_edge, track_running_stats=False).double().eval()
    with pytest.raises(ValueError, match="edge_norm"):
        MolecularReplay(model, batch())


def test_compact_cloud_pair_reenters_with_both_memory_tapes():
    from dataclasses import replace
    from enerzyme.models.mp.recipe.clouds import lower_clouds

    model = tiny(num_layers=6, r_max=5.5)
    data = dict(
        Ra=torch.tensor([[0., 0., 0.], [1.15, .16, .08], [5.2, .02, 0.], [6.54, .25, .22]], dtype=torch.double),
        Za=torch.tensor([6, 7, 8, 1]), N=[4], batch_seg=torch.zeros(4, dtype=torch.long),
    )
    with torch.no_grad():
        ctx = model.context(data)
        graph = ctx.cache["cloud_fixed"][0]
        state = model.embed(data, ctx)
        edge, = torch.where((graph.i == 0) & (graph.j == 5))
        active = []
        for block in model.blocks:
            d = graph.displacement(state.equi[2])[edge].norm()
            active.append(bool(d < block.r_max + 1e-4))
            assert all(bank[edge].norm() > 0 for bank in state.edge)
            state = block(state, ctx)
        assert active[:4] == [True, False, False, True]

    reference = step(model, data)
    _, programs = check_recipe(model.recipe_spec)
    for block, p in zip(model.blocks, programs.values(), strict=True):
        ops = [replace(op, kind="compact_cloud_pairs") if op.kind == "cloud_pairs" else op for op in p.ops]
        block.fn = lower_clouds(replace(p, ops=ops))
    torch.testing.assert_close(step(model, data), reference, atol=1e-10, rtol=1e-10)


def test_calibrated_graphs_replay_force_loss_and_preserve_inactive_memories():
    model = tiny()
    data = batch()
    ctx = model.context(data)
    assert (ctx.cutoff_values == 0).any()
    compile_layers(model, policy=FusionPolicy(algebra=True))
    with trace_fusions() as events:
        reference = step(model, data)
    from itertools import combinations

    choices = ("compact_cloud_pairs", "parallel_linear", "share_outer")
    assert len(events) == 7
    assert {frozenset(e["workload"]["operations"]) for e in events} == {
        frozenset(subset)
        for size in (1, 2, 3)
        for subset in combinations(choices, size)
    }
    for event in events:
        row = dict(
            event,
            verified=True,
            plain_ms=[2.0] * 10,
            candidate_ms=[1.0] * 10,
            first_ms=1.0,
        )
        policy = FusionPolicy(dict(format=FORMAT, records=[row], algebra=True))
        compile_layers(model, policy=policy)
        with trace_fusions() as replay:
            actual = step(model, data)
        assert [r["workload"] for r in replay if r["selected"]] == [event["workload"]]
        torch.testing.assert_close(actual, reference, atol=1e-9, rtol=1e-9)
    for options in (dict(max_shift=0.0), dict(k_bond_splats=0), dict(dropout=0.2)):
        report = explain_rewrites(tiny(**options), algebra=True)
        assert all(
            "compact_cloud_pairs" not in a["operations"] for a in report["candidates"]
        )


@pytest.mark.parametrize(
    "options",
    [
        {},
        dict(k_bond_splats=0),
        dict(k_bond_splats=2, anisotropic=False),
        dict(
            use_edge_8shell=False,
            use_4body_triple=False,
            overlap_features=False,
            long_range=False,
        ),
        dict(direct_forces=True, exclude_intra_atom_lr=False),
    ],
)
def test_optional_upstream_weights_energy_forces_and_parameter_gradients(options):
    """Run with KurbanIntelligenceLab/TUCIP at 2a088b80 on PYTHONPATH."""
    upstream = pytest.importorskip("tucip")
    params = dict(energy_mean=0.7, energy_std=1.8, per_element_ref={1: -0.5}, **options)
    ref = upstream.TUCIP(**SMALL, **params).double()
    data = batch()
    e, f = ref(data["Ra"][None], data["Za"][None])
    (e.square().mean() + f.square().mean()).backward()
    for backend in ("native", "recipe"):
        model = tiny(backend, **params)
        model.load_tucip_state_dict(ref.state_dict())
        energy, force, grads = step(model, data)
        torch.testing.assert_close(energy, e, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(force, f[0], rtol=1e-10, atol=1e-10)
        for name, g in grads.items():
            key = (
                name.removeprefix("pre_sequence.0.")
                .removeprefix("embed.")
                .removeprefix("head.")
            )
            torch.testing.assert_close(
                g, ref.get_parameter(key).grad, atol=1e-8, rtol=1e-8, msg=key
            )


def test_cpu_force_backend_covers_training_and_repeated_inference_gradients():
    from enerzyme.models.layers.compiled_grad import force_backend

    model = tiny()
    for training in (True, False):
        model.train(training)
        for dtype in (torch.float32, torch.float64):
            data = batch()
            data["Ra"] = data["Ra"].to(dtype)
            assert force_backend(model, data) == "aot_eager"


def test_prepared_indices_rebuild_differentiable_coordinates():
    model = tiny()
    data = batch()
    with torch.no_grad():
        topology = model.prepare_internal_topology(data)
    lifted = model.pre_sequence(data)
    assert lifted["rbf"].shape[1] == SMALL["num_radial"]
    assert "cloud_lift" not in run(model, data)
    expected = step(model, data)
    model.zero_grad(set_to_none=True)
    actual = model._run_layers(
        dict(data, Ra=data["Ra"].clone().requires_grad_()), prepared_topology=topology
    )
    (actual["E"].square().mean() + actual["Fa"].square().mean()).backward()
    torch.testing.assert_close(
        (actual["E"], actual["Fa"], {k: p.grad for k, p in model.named_parameters()}),
        expected,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
@pytest.mark.parametrize("k", [0, 1])
def test_cuda_replay_live_positions_and_expired_skin(k):
    from enerzyme.models.tucip.inference import MolecularReplay

    model = tiny(k_bond_splats=k).cuda().eval()
    data = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch().items()}
    replay = MolecularReplay(model, data, skin=0.4)
    for d in (0.0, 0.03, 0.24, 0.02):
        pos = data["Ra"].clone()
        pos[0, 0] += d
        e, f = replay(pos)
        eager = run(model, dict(data, Ra=pos))
        torch.testing.assert_close(
            (e, f), (eager["E"], eager["Fa"]), rtol=1e-8, atol=1e-8
        )
        assert bool(replay.expired) == (d > 0.2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
def test_replay_rejects_ambiguous_molecule_boundaries_and_unsupported_kernels():
    from enerzyme.models.tucip.inference import MolecularReplay

    model = tiny().cuda().eval()
    data = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch().items()}
    with pytest.raises(ValueError, match="one nonempty molecule"):
        MolecularReplay(model, dict(data, N=[3, 2], batch_seg=None))
    with pytest.raises(ValueError, match="FP32 CUDA"):
        MolecularReplay(model, data, kernels=True)


def _edited_block(body):
    """Keep the state interface while changing the interior dataflow."""
    ops = body["ops"]
    motion = ops[-2]
    motion[1] = "site_step"
    motion.append(dict(memory=0.2))
    bias = next(o for o in ops if o[1] == "attention_projection")
    bias[0] = "score_bias"
    attention = next(o for o in ops if o[1] == "anchor_attention")
    attention[3:5] = ["x", "score_bias"]
    # Independent projections need not be in a prescribed order or adjacent.
    message = next(o for o in ops if o[1] == "message_projection")
    ops.remove(message)
    ops.insert(ops.index(attention) + 1, message)
    # A second, live use of an internal feature with its own residual.
    pos = next(i for i, o in enumerate(ops) if o[1] == "intra_cloud")
    ops[pos:pos] = [["extra", "scale", "h", 0.2], ["branch", "add", "xs", "extra"]]
    ops[pos + 2][2] = "branch"


@pytest.mark.parametrize(
    "change",
    ["rewire", "endpoints", "direction", "extra_attention", "two_scores", "indexed"],
)
def test_local_lowering_preserves_actual_operands_and_consumers(change):
    from enerzyme.models.mp.recipe.clouds import lower_clouds
    from enerzyme.models.tucip.kernels import CloudLowering

    document = spec()
    body = document["blocks"]["first"]
    _edited_block(body)
    ops = body["ops"]

    def instruction(kind):
        return next(o for o in ops if o[1] == kind)

    if change == "indexed":
        # Use the learned covariance as a metric for a polar gate. A
        # translated center cannot be substituted for the polar feature.
        instruction("cloud_norm")[3] = "polar"
        ops[:0] = [
            ["size", "contract", "sigma", {"equation": "iic->c"}],
            ["power", "contract", "sigma", "v", "v", {"equation": "ijc,ic,jc->c"}],
            ["gain", "contract", "size", "power", {"equation": "c,c->c"}],
            ["polar", "contract", "gain", "v", {"equation": "c,ic->ic"}],
        ]
    elif change == "endpoints":
        update = instruction("vector_memory")
        update[6], update[7] = update[7], update[6]
    elif change == "direction":
        # Same vector type but t2 is no longer the harmonic of this operand.
        instruction("cloud_moments")[5] = "delta"
    elif change in ("extra_attention", "two_scores"):
        # Preserve both branches. The filter uses scores and values from
        # different producers, only one of which uses raw scalars.
        pos = ops.index(instruction("cloud_filters"))
        ops.insert(
            pos,
            [
                ["a2", "k2", "v2"],
                "anchor_attention",
                "pairs",
                "h",
                "score_bias",
                "env",
                "dist",
            ],
        )
        instruction("cloud_filters")[3] = "k2"
        if change == "two_scores":
            pos = ops.index(instruction("cloud_sum"))
            ops.insert(
                pos,
                [["s2", "v3", "q3"], "cloud_filters", "a2", "qk", "v2", "message_gate"],
            )
            instruction("cloud_sum")[3] = "s2"
    document.update(blocks={"one": body}, schedule=["one", "one"])
    _, programs = check_recipe(document)
    model = (
        build_model(
            "recipe",
            build_params=dict(
                dim_embedding=196, num_rbf=32, cutoff_sr=5.5, recipe=document
            ),
            verbose=0,
        )
        .double()
        .eval()
        .requires_grad_(False)
    )
    block = model.blocks[0]
    inputs = batch()
    reference = run(model, inputs)
    pairs = model.context(inputs).cache["cloud_fixed"][0]
    block.fn = lower_clouds(programs["one"], fixed=CloudLowering(block, pairs))
    tags = [name for name, _ in block.fn.fixed_ops]
    assert {
        "radial_pairs",
        "overlap",
        "parallel_linear",
        "scalar_update",
        "filters",
        "head_dot",
    } <= set(tags)
    assert tags.count("head_dot") == (2 if change == "two_scores" else 1)
    assert ("moments" in tags) == (change != "direction")
    assert ("polar_update" in tags) == (change not in ("direction", "endpoints"))
    assert ("reduce_cartesian" in tags) == (change != "direction")
    assert any(
        n.target == "move_cloud" and n.args[-1] == 0.2 for n in block.fn.graph.nodes
    )
    actual = run(model, inputs)
    for key in ("E", "Fa"):
        torch.testing.assert_close(actual[key], reference[key], rtol=1e-9, atol=1e-9)

    instruction("site_step")[-1]["memory"] = -1
    with pytest.raises(ValueError, match="memory"):
        check_recipe(document)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
@pytest.mark.parametrize("backend", ["recipe", "native"])
def test_support_miss_inside_atomic_skin_and_recovery(backend):
    from enerzyme.models.tucip.inference import MolecularReplay

    model = tiny(backend=backend, k_bond_splats=0).cuda().eval()
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.04, 0.0, 0.0]],
        device="cuda",
        dtype=torch.double,
    )
    data = dict(Ra=pos, Za=torch.tensor([1, 8, 6], device="cuda"), N=[3])
    replay = MolecularReplay(model, data, skin=0.4, pair_skin=0.01)
    assert len(replay.plans[0].graph.i) < len(replay.topology[1].i)
    for shift, miss in [(0.0, False), (-0.15, True), (0.01, False)]:
        changed = pos.clone()
        changed[-1, 0] += shift
        out = replay(changed)
        assert bool(replay.expired) == miss
        expected = run(model, dict(data, Ra=changed))
        torch.testing.assert_close(
            out, (expected["E"], expected["Fa"]), atol=1e-9, rtol=1e-9
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TUCIP Triton kernels")
def test_frozen_message_kernels_keep_custom_site_motion_and_weights(monkeypatch):
    import sys

    # Exercise the real kernels even in a test environment with upstream installed.
    monkeypatch.setitem(sys.modules, "tucip", None)
    monkeypatch.setitem(sys.modules, "tucip.kernels", None)
    from enerzyme.models.tucip.inference import MolecularReplay

    pytest.importorskip("triton")
    document = spec()
    body = document["blocks"]["first"]
    _edited_block(body)
    document.update(blocks={"shared": body}, schedule=["shared"] * 3)
    params = dict(dim_embedding=196, num_rbf=32, cutoff_sr=5.5, recipe=document)
    model = build_model("recipe", build_params=params, verbose=0).cuda().eval()
    data = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch().items()}
    data["Ra"] = data["Ra"].float()
    keys = list(model.state_dict())
    replay = MolecularReplay(model, data, pair_skin=0.05, kernels=True)
    assert len(replay.plans) == 1 and "head_dot" in dict(replay.plans[0].fn.fixed_ops)
    assert list(model.state_dict()) == keys and list(replay.model.state_dict()) == keys
    for shift in (0.0, 0.02, 0.25, 0.0):
        pos = data["Ra"].clone()
        pos[0, 1] += shift
        actual = replay(pos)
        assert bool(replay.expired) == (shift > 0.2)
        out = run(model, dict(data, Ra=pos))
        torch.testing.assert_close(actual, (out["E"], out["Fa"]), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("exclude", [False, True])
def test_buffered_physics_matches_pairwise_energies_and_mixed_derivatives(exclude):
    model = tiny(k_bond_splats=2, exclude_intra_atom_lr=exclude)
    data = batch()
    data.update(batch_seg=torch.tensor([0, 0, 0, 1, 1]), N=[3, 2])
    # Exercise both a coincident pair and a pair in the repulsive core.
    data["Ra"][1] = data["Ra"][0]
    data["Ra"][4, 0] = 3.95
    with torch.no_grad():
        topo, _ = model.prepare_internal_topology(data, skin=0.4)
    assert topo[2] is None
    assert sum(i.numel() for i, j in topo[3]) < 4

    def evaluate(prepared):
        model.zero_grad(set_to_none=True)
        inputs = dict(data, Ra=data["Ra"].clone().requires_grad_())
        out = model._run_layers(inputs, prepared_topology=prepared)
        (out["Ea"].square().mean() + out["Fa"].square().mean()).backward()
        return out["Ea"], out["Fa"], {k: p.grad for k, p in model.named_parameters()}

    torch.testing.assert_close(evaluate(topo), evaluate(None), rtol=2.0e-9, atol=1.0e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
@pytest.mark.parametrize("backend,features", [("native", True), ("recipe", False)])
def test_frozen_kernels_accept_variable_width_and_native_model(backend, features):
    pytest.importorskip("triton")
    from enerzyme.models.tucip.inference import MolecularReplay

    model = (
        tiny(
            backend=backend,
            anisotropic=features,
            overlap_features=features,
            use_edge_8shell=features,
            use_4body_triple=features,
        )
        .float()
        .cuda()
        .eval()
    )
    data = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch().items()}
    data["Ra"] = data["Ra"].float()
    replay = MolecularReplay(model, data, pair_skin=0.12, kernels=True)
    assert all("reduce_cartesian" in dict(plan.fn.fixed_ops) for plan in replay.plans)
    assert hasattr(model, "block_recipe") == (backend == "recipe")
    for dx in [0.0, 0.02, 0.25]:
        positions = data["Ra"].clone()
        positions[0, 0] += dx
        actual = replay(positions)
        ref = run(model, dict(data, Ra=positions))
        torch.testing.assert_close(
            actual, (ref["E"], ref["Fa"]), atol=1.0e-4, rtol=1.0e-4
        )


def test_projection_search_tracks_reordered_branches_and_their_weight_paths():
    from enerzyme.models.mp.recipe.clouds import lower_clouds
    from enerzyme.models.mp.recipe.rules import matches

    doc = spec()
    body = doc["blocks"]["first"]
    _edited_block(body)
    ops = body["ops"]
    src = next(i for i, o in enumerate(ops) if o[1] == "attention_projection")
    # A second input has the same edge type. It must not share the original GEMM.
    ops[src:src] = [
        [
            ["other_w", "other_edge"],
            "scalar_memory",
            "pairs",
            "x",
            "we",
            "geometry",
            "env",
        ],
        ["different", "attention_projection", "other_edge"],
    ]
    next(o for o in ops if o[1] == "anchor_attention")[4] = "different"
    doc.update(blocks={"shared": body}, schedule=["shared"])
    _, programs = check_recipe(doc)
    program = programs["shared"]
    edits = [
        edit
        for rule, edit in matches(program, True, algebra=True)
        if rule.name == "parallel_linear"
    ]
    assert len(edits) == 1
    (edit,) = edits
    assert edit.replacement.inputs == ("edge",)
    assert edit.replacement.outputs == ("bond_gate", "score_bias", "message_gate")
    assert edit.replacement.literal == ("htr_b_gate", "attn_edge_proj", "edge_gv")
    model = build_model(
        "recipe",
        build_params=dict(dim_embedding=196, num_rbf=32, cutoff_sr=5.5, recipe=doc),
        verbose=0,
    ).double()
    reference = step(model, batch())
    model.blocks[0].fn = lower_clouds(edit.apply(program))
    torch.testing.assert_close(step(model, batch()), reference, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("backend", ["native", "recipe"])
@pytest.mark.parametrize("radial", [False, True])
def test_cloud_geometry_precision_preserves_membership_and_public_layout(
    backend, radial
):
    from enerzyme.models.mp.fusion_cost import program_signature

    ops = ["pre_sequence.0.centers", "pre_sequence.0.displacement"]
    if radial:
        ops.append("pre_sequence.0.radial")
    model = tiny(backend=backend).float()
    wide = tiny(backend=backend, precision_spans=[ops]).float()
    wide.load_state_dict(model.state_dict(), strict=True)
    assert program_signature(wide) != program_signature(model)
    data = batch()
    # Make the offset small relative to the absolute position.
    data["Ra"] = data["Ra"].float() + 512
    with torch.no_grad():
        initial = model.pre_sequence(data)
        enhanced = wide.pre_sequence(data)
        ref = initial["cloud_lift"]
        got = enhanced["cloud_lift"]
        # Only the displacement, distance and their radial functions change.
        torch.testing.assert_close(got[:5], ref[:5], atol=0, rtol=0)
        torch.testing.assert_close(got[7:], ref[7:], atol=0, rtol=0)
        assert not torch.equal(got[5], ref[5])
        assert enhanced["rbf"].dtype == enhanced["cloud_window"].dtype == torch.float32
        assert got[3].dtype == got[5].dtype == got[6].dtype == torch.float32
        topology = model.prepare_internal_topology(data)
        torch.testing.assert_close(
            wide.prepare_internal_topology(data), topology, atol=0, rtol=0
        )
    expected = step(wide, data)
    wide.zero_grad(set_to_none=True)
    out = wide._run_layers(
        dict(data, Ra=data["Ra"].clone().requires_grad_()), prepared_topology=topology
    )
    (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    grads = {k: p.grad for k, p in wide.named_parameters()}
    torch.testing.assert_close((out["E"], out["Fa"], grads), expected, atol=0, rtol=0)
    assert all(
        g is None or (g.dtype == torch.float32 and g.isfinite().all())
        for g in grads.values()
    )
    torch.testing.assert_close(
        step(wide.double(), batch()), step(model.double(), batch()), atol=0, rtol=0
    )


def test_cloud_geometry_precision_requires_a_moving_site_and_connected_path():
    with pytest.raises(ValueError, match="precision_spans"):
        tiny(precision_spans=[["pre_sequence.0.radial"]])
    with pytest.raises(ValueError, match="precision_spans"):
        tiny(
            k_bond_splats=0,
            precision_spans=[["pre_sequence.0.centers", "pre_sequence.0.displacement"]],
        )


def test_cloud_geometry_and_embedding_spans_with_fullgraph_derivatives():
    from enerzyme.models.layers.compiled_grad import (
        _prepare_radius_graph,
        forward_with_coordinate_gradients,
    )

    prefix = [
        "pre_sequence.0.centers",
        "pre_sequence.0.displacement",
        "pre_sequence.0.radial",
    ]
    model = tiny(precision_spans=[prefix, ["embed"]]).float()
    data = batch()
    data["Ra"] = data["Ra"].float().requires_grad_()
    expected = step(model, data)
    model.zero_grad(set_to_none=True)
    edges, topology = _prepare_radius_graph(model, data)
    fn = torch.compile(
        forward_with_coordinate_gradients, backend="eager", fullgraph=True
    )
    out = fn(model, data, edges, topology, {})
    (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    grads = {k: p.grad for k, p in model.named_parameters()}
    torch.testing.assert_close(
        (out["E"], out["Fa"], grads), expected, atol=5e-6, rtol=5e-5
    )
    with pytest.raises(ValueError, match="precision_spans"):
        tiny(precision_spans=[prefix, ["steps.0"]])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
def test_frozen_projection_packing_stops_at_wide_interactions():
    pytest.importorskip("triton")
    from enerzyme.models.tucip.inference import MolecularReplay

    model = tiny(precision_spans=[["embed", "steps.0"]]).float().cuda().eval()
    data = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch().items()}
    data["Ra"] = data["Ra"].float()
    replay = MolecularReplay(model, data, kernels=True)
    assert not hasattr(replay.plans[0].fn, "fixed_ops")
    assert "reduce_cartesian" in dict(replay.plans[1].fn.fixed_ops)
    for dx in (0.0, 0.02, 0.25):
        pos = data["Ra"].clone()
        pos[0, 0] += dx
        out = run(model, dict(data, Ra=pos))
        torch.testing.assert_close(
            replay(pos), (out["E"], out["Fa"]), atol=1e-4, rtol=1e-4
        )
