"""Source contracts of fixed external scalar embeddings."""
import pytest
import torch

from enerzyme.certification import load_model
from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry
from .test_scalar_inputs import data, network


@pytest.mark.parametrize("residual", [False, True])
def test_fixed_scalar_source(residual):
    config = network()
    if residual:
        site = next(r for r in config["layers"] if r["name"] == "ScalarDenseEmbedding")
        site["name"] = "ScalarResidualMLPEmbedding"
        site["params"].update(num_residual=1, dropout_rate=.2)
    model = load_model(config, init_seed=147, dtype=torch.double)
    source = analyze_symmetry(model)
    require_symmetry(source, "E(3)", "permutation")
    require_gradient_consistency(source)
    assert source["embedding_inputs"] == {"site": "atom", "condition": "graph"}
    activity = source["derivatives"]["coordinate_activity"]
    assert activity["input.site"] == activity["input.condition"] == "fixed"
    assert any("Partial derivatives at fixed condition, site" in t for t in source["derivatives"]["assumptions"])
    if residual:
        assert analyze_symmetry(model.train())["derivatives"]["gradient_consistency"] == "unknown"


@pytest.mark.parametrize("problem", ["hook", "map", "activation", "width", "energy", "collision", "slots"])
def test_scalar_contract_rejects_unsafe_inputs(problem):
    config = network()
    params = next(r["params"] for r in config["layers"] if r["name"] == "ScalarDenseEmbedding")
    params["embed_field"] = {"energy": "E_prior_a", "collision": "atom", "slots": "rbf"}.get(problem, "site")
    model = load_model(config, init_seed=147, dtype=torch.double)
    site, graph = model.pre_sequence[-3:-1]
    if problem == "hook":
        site.embedding.register_forward_hook(lambda m, x, y: y.flip(0))
    elif problem == "map":
        graph._name_mapping["batch_seg"] = "Za"
    elif problem == "activation":
        site.embedding.activation_fn = torch.nn.Softmax(0)
    elif problem == "width":
        site.embedding.weight = torch.nn.Parameter(torch.ones(8, 2))
    source = analyze_symmetry(model)
    assert source["derivatives"]["gradient_consistency"] == "unknown"
    with pytest.raises(ValueError):
        require_symmetry(source, "rotation")



def test_invariant_scalar_can_still_have_a_coordinate_derivative():
    from enerzyme.certification import molecular_graph

    model = load_model(network(), init_seed=147, dtype=torch.double)
    graph = molecular_graph({k: data()[0][k] for k in ("Za", "Ra")})
    x = graph["Ra"]
    step = torch.zeros_like(x)
    step[1, 0] = 1e-5

    def site(r):
        return (r - r.mean(dim=0)).square().sum(dim=1)

    def evaluate(r, values):
        return model(dict(graph, Ra=r.clone().requires_grad_(), site=values, condition=x.new_tensor([.25])))

    fixed = site(x)
    force = evaluate(x, fixed)["Fa"][1, 0].item()

    def numerical(values):
        lo, hi = (evaluate(r, values(r))["E"].item() for r in (x - step, x + step))
        return (lo - hi) / 2e-5

    assert abs(force - numerical(lambda _: fixed)) < 1e-8
    assert abs(force - numerical(site)) > 1e-3
