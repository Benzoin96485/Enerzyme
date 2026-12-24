"""Check both Newtonian updates against the native vector pipeline."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.loss import LOSS_REGISTER
from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe
from enerzyme.models.newtonnet import DEFAULT_LAYER_PARAMS
from enerzyme.models.newtonnet.loss import LatentForceCosineLoss
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


def _match(native, recipe):
    pairs = []

    def match(source, target):
        # No weight transfer. This also checks the smaller Xavier gain for phi_r.
        torch.testing.assert_close(target.state_dict(), source.state_dict(), rtol=0, atol=0)
        pairs.extend((p, target.get_parameter(name)) for name, p in source.named_parameters())

    def mlp(source, hidden, output):
        match(source[0], hidden)
        match(source[2], output)

    match(native.pre_sequence, recipe.pre_sequence)
    match(native.post_sequence, recipe.post_sequence)
    for block, other in zip(native.blocks, recipe.blocks, strict=True):
        src, fn = block.module, other.fn
        match(src.phi_rbf, fn.op_radial)
        mlp(src.phi_a, fn.op_a_hidden, fn.op_a)
        if native.variant == "paper":
            match(src.phi_force, fn.op_magnitude)
            mlp(src.phi_f, fn.op_f_hidden, fn.op_f)
            mlp(src.phi_r, fn.op_r_hidden, fn.op_r)
            mlp(src.phi_r_ext, fn.op_ext_hidden, fn.op_ext)
            mlp(src.phi_u, fn.op_u_hidden, fn.op_u)
        else:
            mlp(src.equiv_direction, fn.op_dir_hidden, fn.op_dir_gate)
            mlp(src.equiv_neighbor, fn.op_gate_hidden, fn.op_gate)
            match(src.equiv_update, fn.op_mixed)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=[("cpu", "paper"), ("cpu", "repo"), ("cuda", "paper"), ("cuda", "repo")])
def models(request):
    device, variant = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    if variant == "repo":
        layers[3]["params"]["variant"] = "repo"
        del layers[4]["params"]["hidden_dims"]
        layers[4]["params"]["num_hidden_layers"] = 2
    path = CONFIG / ("recipe_newtonnet.yaml" if variant == "paper" else "recipe_newtonnet_repo.yaml")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(25)
        native = build("newtonnet", layers).double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(path).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            torch.random.default_generator.manual_seed(25)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert LOSS_REGISTER["latent_force_cosine"] is LatentForceCosineLoss
            assert "nh_penalty" in LOSS_REGISTER
            assert [len(g) for g in explain_layers(recipe)["projections"]] == ([3] if optimize else [])
            rewrite = "gather_weighted_sum incoming_dr" if variant == "paper" else "transport_sum force_update"
            for block in recipe.recipe_plan["blocks"].values():
                assert (rewrite in block["rewrites"]) == optimize
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    molecules = random_molecules(35, [1] if case == "isolated" else [5, 4, 1], density=0.14)
    for mol in molecules:
        if case == "mirror":
            mol["Ra"][:, 0] *= -1
        if case == "sparse":
            mol["Ra"] *= 2.5
    batch = make_batch(molecules)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    target = batch["Ra"].cos()
    direction = LatentForceCosineLoss(weight=0.1)(out, {"Fa": target})
    (out["E"].square().mean() + (out["Fa"] - target).square().mean() + direction).backward()
    keys = ("atom_feature", "atom_vector_feature", "latent_force", "rbf", "Ea", "E", "Fa")
    return {k: out[k].detach() for k in keys}


@pytest.mark.parametrize("case", ["batch", "mirror", "sparse", "isolated"])
def test_newtonnet_recipe(models, case):
    native, variants = models
    device = next(native.parameters()).device
    batch = _batch(case, device)
    expected = _evaluate(native, batch)
    if case == "isolated":
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
        assert not expected["latent_force"].count_nonzero()
        assert native.blocks[0].module.phi_rbf.weight.grad is None
    else:
        assert expected["Fa"].norm() > 0 and expected["latent_force"].norm() > 0
    if case == "batch":
        # All first-step neighbor displacements / force features start at zero.
        first = native.blocks[0].module
        dormant = first.phi_r_ext if native.variant == "paper" else first.equiv_neighbor
        grads = {p for p in native.parameters() if p.requires_grad and (p.grad is None or not p.grad.norm())}
        assert grads == set(dormant.parameters())
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


def test_newtonnet_latent_trajectory(models):
    native, variants = models
    recipe = variants[-1][0]
    batch = _batch("batch", next(native.parameters()).device)

    def trajectory(model):
        outputs = []

        def save(_, args, state):
            values = [state.scalar, state.equi]
            if native.variant == "paper":
                values.extend([state.aux["displacement"], state.aux["latent"].reshape(-1, 3)])
            outputs.append(tuple(v.detach() for v in values))

        with ExitStack() as stack:
            for block in model.blocks:
                stack.enter_context(block.register_forward_hook(save))
            result = forward(model, batch, torch.double)
        return outputs, result["latent_force"]

    expected, _ = trajectory(native)
    states, latent = trajectory(recipe)
    torch.testing.assert_close(states, expected, atol=1e-10, rtol=1e-10)
    if native.variant == "paper":
        assert states[-1][2].norm() > 0
        torch.testing.assert_close(latent, states[-1][3])
        # Opposite edges cancel within each molecule after each interaction.
        for _, _, _, forces in states:
            for molecule in batch["batch_seg"].unique():
                net = forces[batch["batch_seg"] == molecule].sum(0)
                torch.testing.assert_close(net, torch.zeros_like(net), atol=1e-10, rtol=0)
    else:
        torch.testing.assert_close(latent, states[-1][1].sum(-1))


def _spec():
    ff = load_recipe(CONFIG / "recipe_newtonnet.yaml")["Modelhub"]["internal_FFs"]["FF01"]
    return dict(ff["build_params"]["recipe"], channels=8, num_rbf=5, cutoff=5.0)


def test_shared_steps_window_a_trained_radial_bias():
    spec = _spec()
    spec["blocks"] = {"step": spec["blocks"]["layer0"]}
    spec["schedule"] = ["step"] * 3
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(103)
        core = build_recipe(spec).double()
        atoms = torch.randn(6, 8, dtype=torch.double)
    assert core.recipe_plan["blocks"]["step"]["cache_radial"]
    with torch.no_grad():
        core.blocks[0].radial.op_radial.bias.fill_(0.125)
    # Only the bias can send a message. The pairs are inside, on, and
    # outside the cutoff, even if a caller passes an unpruned graph.
    distance = atoms.new_tensor([3.0, 5.0, 5.1], requires_grad=True)
    index = torch.arange(6)
    d = distance.repeat_interleave(2)
    axis = atoms.new_tensor([[1.0, 0, 0], [-1.0, 0, 0]]).repeat(3, 1)
    out = core.get_output(
        atom_embedding=atoms,
        rbf=atoms.new_zeros(6, 5),
        idx_i_sr=index,
        idx_j_sr=index ^ 1,
        vij_sr=axis * d[:, None],
        Dij_sr=d,
    )
    torch.testing.assert_close(out["atom_feature"][2:], atoms[2:])
    latent = out["latent_force"]
    assert latent[:2].norm() > 0 and not latent[2:].count_nonzero()
    grad = torch.autograd.grad(latent.square().sum(), distance)[0]
    assert grad[0] != 0 and not grad[1:].count_nonzero()


@pytest.mark.parametrize("gain", [-1.0, 0, True, float("inf"), "C"])
def test_invalid_xavier_gain(gain):
    spec = _spec()
    op = next(line for line in spec["blocks"]["layer0"]["ops"] if line[0] == "r_hidden")
    op[-1]["gain"] = gain
    with pytest.raises(ValueError, match="gain"):
        check_recipe(spec)


@pytest.mark.parametrize(
    "outputs",
    [
        {"latent_force": "latent"},
        {"latent_force": {"state": "x", "reduce": "sum"}},
        {"latent_force": {"state": "latent", "reduce": "mean"}},
        {"atom_vector_feature": {"state": "v", "reduce": "sum"}},
        {"Fa": {"state": "v", "reduce": "sum"}},
    ],
)
def test_invalid_vector_reduction(outputs):
    with pytest.raises(ValueError, match="output_features"):
        check_recipe({**_spec(), "output_features": outputs})
