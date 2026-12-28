"""A change of reporting units cannot count as a gain for the same fixed model."""

from pathlib import Path

import numpy as np
import pytest
import torch

from enerzyme import apply_rotation_precision, assess, certify, compile_rotation_precision
from enerzyme.certification import load_model
from enerzyme.diagnostics import compare_assessments
from enerzyme.diagnostics.assessment import _summary


EXAMPLES = Path(__file__).resolve().parents[2] / "example/compiler"
MODEL = EXAMPLES / "exchange_windowed.yaml"
WATER = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [.7, .6, 0.], [-.8, .3, .1]], Fa=[[0.] * 3] * 3)


def test_checkpoint_units_are_visible_and_cannot_flip_a_paired_verdict(tmp_path):
    path = tmp_path / "fit.pt"
    state = load_model(MODEL, init_seed=7).state_dict()
    torch.save(dict(model=state, std=3., mean=12.), path)
    opts = dict(checkpoint=path, dataset=dict(WATER, E=0.))
    raw = assess(MODEL, **opts)
    text = _summary(raw)
    assert "energy_scale=1" in text and "--energy-scale std" in text and "--energy-shift mean" in text
    opts["limits"] = {"force_mae": 2 * raw["metrics"]["force_mae"]}
    raw = assess(MODEL, **opts)
    full = assess(MODEL, energy_scale="std", energy_shift="mean", **opts)
    assert raw["status"] == "pass" and full["status"] == "fail"
    text = _summary(full)
    assert "energy_scale=3" in text and "energy_shift=12" in text and "Unused" not in text
    partial = assess(MODEL, energy_scale="std", **opts)
    assert "--energy-shift mean" in _summary(partial) and "--energy-scale std" not in _summary(partial)
    legacy = dict(raw, model={k: v for k, v in raw["model"].items() if k not in ("program_sha256", "options_sha256")})
    # Older reports can retain the spelling of the supplied preset.
    alias = dict(raw, model=dict(raw["model"], architecture="Recipe"))
    for other in (raw, partial, legacy, alias):
        with pytest.raises(ValueError, match="energy-scale"):
            compare_assessments(full, other)
    explicit = assess(MODEL, energy_scale=3., energy_shift=12., **opts)
    assert compare_assessments(full, explicit)["candidate_minus_baseline"]["force_mae"] == pytest.approx(0.)
    # Exporting just the weights drops the statistics but preserves the predictor.
    torch.save(state, path)
    bare = assess(MODEL, **opts)
    assert "normalization" not in bare["model"] and bare["status"] == "pass"
    assert compare_assessments(raw, bare)["candidate_minus_baseline"]["force_mae"] == 0.
    with pytest.raises(ValueError, match="energy-scale"):
        compare_assessments(full, bare)
    # This Gaussian uses coeff and center. The stored width can drift
    # without changing any predictions or any fitted parameter.
    next(value for name, value in state.items() if name.endswith(".width")).mul_(1.01)
    torch.save(state, path)
    drift = assess(MODEL, **opts)
    assert drift["metrics"] == bare["metrics"]
    assert compare_assessments(drift, bare)["same_tensors"] == dict(parameters=True, buffers=False)
    with pytest.raises(ValueError, match="energy-scale"):
        compare_assessments(full, drift)


def test_same_initialization_keeps_force_units_across_schedules():
    from enerzyme.models.presets.recipe import resolve_pipeline

    source = EXAMPLES.parents[1] / "enerzyme/config/recipes/vector.yaml"
    name, _, params = resolve_pipeline(source)
    plain = dict(architecture=name, build_params=dict(params, optimize=False, fuse_edges=False))
    opts = dict(dataset=WATER, dtype=torch.float32)
    base = assess(plain, **opts)
    fast = assess(source, **opts)
    scaled = assess(source, energy_scale=.1, **opts)
    assert base["model"]["definition_sha256"] == fast["model"]["definition_sha256"]
    assert base["model"]["program_sha256"] != fast["model"]["program_sha256"]
    assert compare_assessments(base, fast)["same_tensors"] == dict(parameters=True, buffers=True)
    assert scaled["metrics"]["symmetry_Fa"] == pytest.approx(.1 * fast["metrics"]["symmetry_Fa"])
    for left, right in ((base, scaled), (scaled, base)):
        with pytest.raises(ValueError, match="energy-scale"):
            compare_assessments(left, right)
    other = assess(source, init_seed=106, energy_scale=.1, **opts)
    assert not compare_assessments(base, other)["same_tensors"]["parameters"]


@pytest.mark.parametrize("placement", ["build_params", "Core"])
def test_optimizer_switch_cannot_relabel_the_same_fit(tmp_path, placement):
    import yaml
    from example.compiler.paired import summarize
    from enerzyme.models.presets.recipe import _standalone_params, default_layers

    source = EXAMPLES / "first_network.yaml"
    spec = yaml.safe_load(source.read_text())
    path = tmp_path / "fit.pt"
    torch.save(load_model(source, init_seed=7).state_dict(), path)

    def trial(optimize, shift=0.):
        params = _standalone_params(spec)
        entry = dict(architecture="recipe", build_params=params)
        settings = params
        if placement == "Core":
            entry["layers"] = default_layers(spec)
            core, = (layer for layer in entry["layers"] if layer["name"] == "Core")
            settings = core.setdefault("params", {})
        settings.update(optimize=optimize, fuse_edges=optimize)
        return assess(dict(Modelhub=dict(internal_FFs=dict(FF01=entry))), checkpoint=path,
                      dataset=dict(WATER, E=1000.), energy_shift=shift)

    plain, fast, relabeled = trial(False), trial(True), trial(True, 1000.)
    assert plain["model"]["program_sha256"] != fast["model"]["program_sha256"]
    assert plain["model"]["definition_sha256"] == fast["model"]["definition_sha256"]
    metric = "energy_mae_per_atom"
    assert compare_assessments(plain, fast)["candidate_minus_baseline"][metric] == pytest.approx(0.)
    with pytest.raises(ValueError, match="energy-shift"):
        compare_assessments(plain, relabeled)
    assert not summarize([("seed", plain, relabeled)], [metric])["summary"]
    standalone = assess(source, checkpoint=path, dataset=dict(WATER, E=1000.))
    assert standalone["model"]["definition_sha256"] == fast["model"]["definition_sha256"]
    with pytest.raises(ValueError, match="energy-shift"):
        compare_assessments(standalone, relabeled)


@pytest.mark.parametrize("external", [False, True])
def test_geometry_order_does_not_relabel_a_checkpoint(tmp_path, external):
    from copy import deepcopy
    from enerzyme.models.mp.recipe import load_recipe
    from enerzyme.models.presets import default_params

    params, layers = default_params("recipe")
    spec = load_recipe(EXAMPLES.parents[1] / "enerzyme/config/recipes/scalar.yaml")
    spec.update(schema=2, channels=8, num_rbf=5)
    if external:
        spec["window_input"] = "edge_envelope_weight"
        layers.insert(2, dict(name="EdgeEnvelope"))
    params.update(recipe=spec, dim_embedding=8, num_rbf=5)
    first = dict(architecture="recipe", build_params=params, layers=layers)
    second = deepcopy(first)
    if external:
        second["layers"][2] = dict(name="EdgeEnvelopeLayer", params=dict(kind="cosine_multiply_first"))
    else:
        second["build_params"]["recipe"]["window_kind"] = "cosine_multiply_first"
    second["layers"].insert(0, dict(name="DistanceLayer", params=dict(distance_reduction="vector_norm")))
    path = tmp_path / "fit.pt"
    torch.save(dict(model=load_model(first, init_seed=7).state_dict(), std=3.), path)
    a, b = (assess(cfg, checkpoint=path, dataset=WATER, energy_scale=s) for cfg, s in
            ((first, "std"), (second, 1.)))
    assert a["model"]["program_sha256"] != b["model"]["program_sha256"]
    assert a["model"]["definition_sha256"] == b["model"]["definition_sha256"]
    with pytest.raises(ValueError, match="energy-scale"):
        compare_assessments(a, b)


def test_pairing_requires_consistent_dispatch_on_each_side(tmp_path):
    import yaml
    from example.compiler.paired import summarize
    from enerzyme.models.presets.recipe import _standalone_params

    source = EXAMPLES / "first_network.yaml"
    spec = yaml.safe_load(source.read_text())

    def trial(seed, calls):
        path = tmp_path / f"{seed}.pt"
        torch.save(dict(model=load_model(source, init_seed=seed).state_dict(), seed=seed), path)
        params = _standalone_params(spec, fuse_layers=dict(algebra=True, expected_calls=calls))
        entry = dict(architecture="recipe", build_params=params)
        return assess(dict(Modelhub=dict(internal_FFs=dict(FF01=entry))), checkpoint=path,
                      dataset=dict(WATER, E=0.))

    a, b, c, d = (trial(seed, calls) for seed in (7, 8) for calls in (1, 2))
    assert a["model"]["definition_sha256"] == b["model"]["definition_sha256"]
    assert a["model"]["dispatch_sha256"] != b["model"]["dispatch_sha256"]
    metrics = ["energy_mae_per_atom"]
    assert summarize([("a", a, b), ("b", c, d)], metrics)["summary"]
    mixed = summarize([("a", a, b), ("b", c, c)], metrics)
    assert not mixed["summary"] and "b.candidate" in mixed["incomplete"]


def test_same_checkpoint_keeps_units_across_block_backends(tmp_path):
    from enerzyme.models.presets import default_params

    params, layers = default_params("schnet")
    core = next(layer for layer in layers if layer["name"] == "Core")
    core["params"].update(hidden_channels=8, num_interactions=1)
    cfg = dict(architecture="schnet", layers=layers, build_params=dict(params, dim_embedding=8, num_rbf=4))
    path = tmp_path / "fit.pt"
    torch.save(dict(model=load_model(cfg, init_seed=7).state_dict(), std=3.), path)
    opts = dict(checkpoint=path, dataset=WATER)
    native = assess(cfg, block_backend="native", energy_scale="std", **opts)
    recipe = assess(cfg, block_backend="recipe", energy_scale=3., **opts)
    assert compare_assessments(native, recipe)["candidate_minus_baseline"]["force_mae"] == pytest.approx(0.)
    with pytest.raises(ValueError, match="energy-scale"):
        compare_assessments(native, assess(cfg, block_backend="recipe", **opts))
    # Moving the setting into YAML changes the document hash, not the potential.
    declared = dict(cfg, build_params=dict(cfg["build_params"], block_backend="recipe"))
    changed = assess(declared, energy_scale=1., **opts)
    assert native["model"]["config_sha256"] != changed["model"]["config_sha256"]
    assert native["model"]["definition_sha256"] == changed["model"]["definition_sha256"]
    assert changed["model"]["block_backend"] == "recipe"
    for other in (changed, assess(cfg, test_mode=True, energy_scale=1., **opts)):
        with pytest.raises(ValueError, match="energy-scale"):
            compare_assessments(native, other)


def test_bare_preset_and_modelhub_keep_the_same_units_across_backends(tmp_path):
    from example.compiler.paired import summarize

    path = tmp_path / "fit.pt"
    torch.save(load_model("painn", init_seed=7).state_dict(), path)
    opts = dict(checkpoint=path, dataset=dict(WATER, E=1.))
    native = assess("painn", block_backend="native", **opts)
    hub = EXAMPLES.parents[1] / "enerzyme/config/train.yaml"
    recipe = assess(hub, ff_id="FF15", block_backend="recipe", **opts)
    metric = "energy_mae_per_atom"
    assert compare_assessments(native, recipe)["candidate_minus_baseline"][metric] == pytest.approx(0.)
    assert "config_sha256" not in native["model"] and recipe["model"]["ff_id"] == "FF15"
    shifted = assess(hub, ff_id="FF15", block_backend="recipe", energy_shift=5., **opts)
    with pytest.raises(ValueError, match="energy-shift"):
        compare_assessments(native, shifted)
    assert not summarize([("pair", native, shifted)], [metric])["summary"]
    old = dict(shifted, model={k: v for k, v in shifted["model"].items() if k != "uses_preset_defaults"})
    compare_assessments(old, assess("painn", energy_shift=5., **opts))
    with pytest.raises(ValueError, match="Reassess"):
        compare_assessments(old, native)

    # An execution-only override inherits the preset. Changing the physical
    # cutoff preserves all parameter shapes but changes the potential.
    from enerzyme.models.presets import default_params

    params, _ = default_params("painn")
    document = dict(Modelhub=dict(internal_FFs={
        "FF01": dict(architecture="painn", build_params=dict(block_backend="recipe")),
        "FF02": dict(architecture="painn", build_params=dict(params, cutoff_sr=4., block_backend="recipe")),
    }))
    with pytest.raises(ValueError, match="energy-shift"):
        compare_assessments(native, assess(document, energy_shift=5., **opts))
    changed = assess(document, ff_id="FF02", energy_shift=5., **opts)
    assert not changed["model"]["uses_preset_defaults"] and recipe["model"]["uses_preset_defaults"]
    compare_assessments(native, changed)

    # Moving an explicit shift into the readout changes buffers only.
    _, layers = default_params("painn")
    reduce, = (layer for layer in layers if layer["name"] == "EnergyReduce")
    reduce["params"] = dict(molecular_shift=5.)
    scaled = dict(architecture="painn", layers=layers, build_params=params)
    net = load_model(scaled, init_seed=7)
    shifted_native = assess("painn", block_backend="native", energy_shift=5., **opts)
    torch.save(net.state_dict(), path)
    converted = assess(scaled, block_backend="native", **opts)
    for reference in (shifted, shifted_native):
        check = compare_assessments(reference, converted)
        assert check["same_tensors"] == dict(parameters=True, buffers=False)
        assert check["candidate_minus_baseline"][metric] == pytest.approx(0., abs=1e-6)


def test_distinct_definitions_and_fits_can_use_their_own_conversion(tmp_path):
    path = tmp_path / "fit.pt"
    state = load_model(MODEL, init_seed=7).state_dict()
    torch.save(dict(model=state, std=3., mean=12.), path)
    opts = dict(checkpoint=path, dataset=WATER)
    raw = assess(MODEL, **opts)
    assert "--energy-shift" not in _summary(raw)  # No energy labels.
    shifted = assess(MODEL, energy_shift="mean", **opts)
    assert compare_assessments(raw, shifted)["candidate_minus_baseline"]["force_mae"] == 0.
    training = dict(opts, mode="train", loss_weights={"Fa": 1.})
    raw_train = assess(MODEL, **training)
    shifted_train = assess(MODEL, energy_shift="mean", **training)
    assert raw_train["sample"]["training_gradients"] == shifted_train["sample"]["training_gradients"]
    assert not any(compare_assessments(raw_train, shifted_train)["candidate_minus_baseline"].values())
    changed = assess(EXAMPLES / "exchange_unwindowed.yaml", energy_scale="std", **opts)
    assert raw["model"]["tensors_sha256"] == changed["model"]["tensors_sha256"]
    assert "force_mae" in compare_assessments(raw, changed)["candidate_minus_baseline"]
    torch.save(dict(model=load_model(MODEL, init_seed=8).state_dict(), std=2.), path)
    fitted = assess(MODEL, energy_scale="std", **opts)
    assert "force_mae" in compare_assessments(raw, fitted)["candidate_minus_baseline"]


def test_pairs_surface_unused_checkpoint_units_only_for_affected_metrics(tmp_path):
    from example.compiler.paired import summarize

    def run(seed, **units):
        state = load_model(MODEL, init_seed=seed).state_dict()
        torch.save(dict(model=state, std=float(seed), mean=12.), tmp_path / "p.pt")
        return assess(MODEL, checkpoint=tmp_path / "p.pt", dataset=dict(WATER, E=0.), repeats=1, **units)

    left = run(3, energy_scale="std", energy_shift="mean")

    def compare(right, metric):
        return summarize([("fit", left, right)], [metric])

    raw = run(7)
    assert raw["unused_normalization"] == {"std": 7., "mean": 12.}
    diff = compare_assessments(raw, left)
    assert diff["unused_normalization"] == {"baseline": raw["unused_normalization"]}
    assert "Check baseline units" in _summary(dict(left, comparison=diff))
    assert "--energy-scale" in compare(raw, "force_mae")["incomplete"]["fit.candidate"]
    assert compare(raw, "median_ms")["summary"]
    partial = run(7, energy_scale="std")
    assert compare(partial, "force_mae")["summary"]
    assert "--energy-shift" in compare(partial, "energy_mae_per_atom")["incomplete"]["fit.candidate"]
    converted = run(7, energy_scale=1., energy_shift=0.)
    assert not converted["unused_normalization"] and converted["metrics"]["force_mae"] == raw["metrics"]["force_mae"]
    assert compare(converted, "energy_mae_per_atom")["summary"]
    del raw["unused_normalization"]  # Older reports cannot distinguish explicit identity from omitted.
    assert not compare(raw, "symmetry_Fa")["summary"]


def test_paired_units_follow_the_selected_mae_and_cost_across_fits(tmp_path):
    from example.compiler.paired import summarize

    def pair(seed, shift=0., scale=1.):
        path = tmp_path / f"{seed}.pt"
        torch.save(dict(model=load_model(MODEL, init_seed=seed).state_dict(), seed=seed), path)
        reports = [assess(p, checkpoint=path, dataset=dict(WATER, E=1.), repeats=1,
                          energy_scale=scale, energy_shift=shift)
                   for p in (MODEL, EXAMPLES / "exchange_unwindowed.yaml")]
        return str(seed), *reports

    first = pair(3)
    shifted = [first, pair(7, shift=17.)]
    assert summarize(shifted, ["force_mae", "median_ms"])["summary"]
    assert not summarize(shifted, ["energy_mae_per_atom"])["summary"]
    scaled = [first, pair(8, scale=2.)]
    assert summarize(scaled, ["median_ms"])["summary"]
    assert not summarize(scaled, ["force_mae"])["summary"]


def test_paired_units_must_have_one_rule_across_all_seeds(tmp_path):
    from itertools import permutations
    from example.compiler.paired import summarize

    def pair(seed, std, mean, scale, shift):
        path = tmp_path / f"{seed}.pt"
        torch.save(dict(model=load_model(MODEL, init_seed=seed).state_dict(), seed=seed, std=std, mean=mean), path)
        opts = dict(checkpoint=path, dataset=dict(WATER, E=0.))
        base = assess(MODEL, energy_scale=1., energy_shift=0., **opts)
        changed = assess(EXAMPLES / "exchange_unwindowed.yaml", energy_scale=scale, energy_shift=shift, **opts)
        return str(seed), base, changed

    # For this seed the resolved values also equal both training statistics.
    first = pair(3, 1., 0., 1., 0.)
    fixed = pair(7, 2., 10., 1., 0.)
    by_fit = pair(8, 3., 20., "std", "mean")
    metrics = ["force_mae", "energy_mae_per_atom"]
    for other in (fixed, by_fit):
        assert summarize([first, other], metrics)["summary"]
    for order in permutations((first, fixed, by_fit)):
        result = summarize(order, metrics)
        assert not result["summary"]
        assert set(result["incomplete"]) in ({"7.candidate"}, {"8.candidate"})

    shifted = pair(9, 4., 30., 1., "mean")
    assert summarize([first, fixed, shifted], ["force_mae"])["summary"]
    assert not summarize([first, fixed, shifted], ["energy_mae_per_atom"])["summary"]


def test_live_weights_cannot_claim_a_previous_fit(tmp_path):
    from example.compiler.paired import summarize

    recipe = EXAMPLES / "angle_sum.yaml"
    sample = tmp_path / "sample.npz"
    np.savez(sample, R=[WATER["Ra"]], z=WATER["Za"], F=[WATER["Fa"]], index=[100])
    for seed, train in ((21, 25), (31, 100)):
        state = load_model(recipe, init_seed=seed).state_dict()
        torch.save(dict(model=state, mean=10., std=2., seed=seed, train=torch.tensor([train]),
                        valid=torch.tensor([26])), tmp_path / f"{seed}.pt")
    model = load_model(recipe, checkpoint=tmp_path / "21.pt")
    other = load_model(recipe, checkpoint=tmp_path / "31.pt")
    opts = dict(dataset=sample, limits={"force_mae": 10.})
    base, actual = (assess(m, **opts) for m in (model, other))
    assert base["status"] == "pass" and actual["review"] == ["checkpoint_frame_overlap"]
    model.load_state_dict(other.state_dict())
    replaced = assess(model, **opts)
    assert replaced["metrics"]["force_mae"] == actual["metrics"]["force_mae"]
    assert replaced["model"]["tensors_sha256"] == actual["model"]["tensors_sha256"]
    assert replaced["review"] == ["weights_changed"]
    assert "fit_id_matches" not in replaced["sample"]
    assert not {"fit", "normalization"} & certify(model).metadata.keys()
    with pytest.raises(ValueError, match="Weights changed"):
        assess(model, dataset=sample, energy_scale="std")
    result = summarize([("a", base, replaced)], ["force_mae"])
    assert not result["summary"] and "Weights changed" in result["incomplete"]["a.candidate"]
    assert "held_out_ids" in result["pairs"]["a"]["unverified"]

    # A user can still inspect a fine-tuned initialization, including labels.
    fresh = load_model(recipe, init_seed=21)
    fresh.load_state_dict(other.state_dict())
    assert assess(fresh, dataset=sample)["metrics"] == actual["metrics"]
    trajectory = tmp_path / "trajectory.npz"
    np.savez(trajectory, R=[[[0., 0., 0.], [x, 0., 0.], [0., 1.8, 0.]] for x in (4.99, 5.01)],
             z=WATER["Za"], index=[25, 26])
    assert "fit_id_matches" not in assess(model, trajectory=trajectory)["contacts"]
    model.load_state_dict(load_model(recipe, checkpoint=tmp_path / "21.pt").state_dict())
    assert certify(model).metadata["fit"] == base["model"]["fit"]
    with torch.no_grad():
        next(model.parameters()).add_(0.001)
    assert "fit" not in certify(model).metadata


def test_only_verified_precision_changes_preserve_fit_metadata(tmp_path, monkeypatch):
    path = tmp_path / "fit.pt"
    torch.save(dict(model=load_model(MODEL, init_seed=13, dtype=torch.float32).state_dict(), seed=13), path)
    source = load_model(MODEL, checkpoint=path)
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [1. if next(net.parameters()).dtype == torch.float64 else 2.])
    selected, policy = compile_rotation_precision(
        source, dict(Za=WATER["Za"], Ra=WATER["Ra"]), tolerance={"Fa": .01}, max_local=0,
        screen_pairs=1, max_probability=.5, confidence=.8, repeats=1,
    )
    assert policy["selected"] == "fp64"
    for net in (selected, apply_rotation_precision(source, policy),
                load_model(MODEL, checkpoint=path, dtype=torch.float64)):
        assert certify(net).metadata["fit"]["seed"] == 13
    stale = load_model(MODEL, init_seed=14, dtype=torch.float32)
    stale.load_state_dict(source.state_dict())
    assert certify(apply_rotation_precision(stale, policy)).metadata["weights_changed"]
    assert certify(source.double()).metadata["weights_changed"]
