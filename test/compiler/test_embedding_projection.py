"""Optimized pre-Core embeddings preserve the former values and joint derivatives."""

from itertools import permutations

import pytest
import torch

from enerzyme.models.layers import (
    ChargeSpinEmbeddingLayer, ElectronicEmbedding, GatherAtomEmbedding, NuclearEmbedding, PairChemicalRadialLayer,
)
from scripts.benchmarks.operators.bench_embeddings import reference_charge, reference_electron, reference_gather, reference_pair


@pytest.mark.parametrize("electron_config", [False, True])
@pytest.mark.parametrize("assign", [False, True])
def test_nuclear_table_reloads_in_eval(device, electron_config, assign):
    # The parent can already be in eval when a new checkpoint is swapped in.
    layer = NuclearEmbedding(8, 4, use_electron_config=electron_config)
    model = torch.nn.Sequential(layer).double().to(device).eval()
    source = NuclearEmbedding(8, 4, zero_init=False, use_electron_config=electron_config).double().to(device)
    z = torch.tensor([1, 6, 8], device=device)
    expected = source.get_embedding(z).detach()
    assert expected.norm() > 0 and not layer.get_embedding(z).count_nonzero()
    model.load_state_dict(torch.nn.Sequential(source).state_dict(), strict=True, assign=assign)
    torch.testing.assert_close(layer.get_embedding(z), expected)
    assert not layer.training and not layer.embedding.requires_grad and "0.embedding" not in model.state_dict()
    layer.reset_parameters()
    assert not layer.get_embedding(z).count_nonzero()


@pytest.mark.parametrize("electron_config", [False, True])
def test_nuclear_eval_tracks_live_weights_without_a_second_eval(electron_config):
    model = NuclearEmbedding(8, 4, use_electron_config=electron_config).eval().double()
    species = torch.tensor([1, 6, 8])
    compiled = torch.compile(model.get_embedding, fullgraph=True, backend="eager")
    for i in range(3):
        with torch.no_grad():
            model.element_embedding.add_(.125)
            if electron_config:
                model.config_linear.weight.add_(.01)
                model.electron_config.add_(.05)
        expected = model._table()[species].detach()
        torch.testing.assert_close(compiled(species), expected)
        observed = model.get_embedding(species)
        assert not observed.requires_grad
        torch.testing.assert_close(observed, expected)
        cached = model.embedding
        model.get_embedding(species)
        assert model.embedding is cached
        if i == 0:
            model.element_embedding = torch.nn.Parameter(model.element_embedding.detach() + 1.)


@pytest.mark.parametrize("electron_config", [False, True])
def test_nuclear_table_training_and_eval(device, electron_config):
    layer = NuclearEmbedding(8, 4, zero_init=False, use_electron_config=electron_config).double().to(device)
    expected_keys = set(layer.state_dict())
    species = torch.tensor([1, 6, 8], device=device)
    for _ in range(2):
        layer.train()
        values = layer.get_embedding(species)
        assert layer.embedding.grad_fn is None
        gradients = torch.autograd.grad(values.square().sum(), tuple(layer.parameters()))
        assert all(grad.norm() > 0 for grad in gradients)
        layer.eval()
        torch.testing.assert_close(layer.get_embedding(species), values)
        assert layer.embedding.grad_fn is None
        assert set(layer.state_dict()) == expected_keys
        with torch.no_grad():
            layer.element_embedding.add_(0.125)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
))])
def device(request):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(131)
        yield request.param


def _derivatives(out, *inputs):
    first = torch.autograd.grad(out.square().sum(), inputs, create_graph=True)
    second = torch.autograd.grad(sum(x.square().sum() for x in first), inputs)
    return out, first, second


@pytest.mark.parametrize("attribute", ["charge", "spin"])
@pytest.mark.parametrize("n,graphs", [(7, 1), (10, 4), (129, 1), (160, 4)])
def test_charge_sign_table_and_mlp(device, attribute, n, graphs):
    layer = ChargeSpinEmbeddingLayer(12, max_Za=8, attribute=attribute).double().to(device)
    assert set(layer.state_dict()) == {"Wq.weight", "Wk", "Wv", "mlp.1.weight", "mlp.3.weight"}
    other = ChargeSpinEmbeddingLayer(12, max_Za=8, attribute=attribute).double().to(device)
    other.load_state_dict(layer.state_dict(), strict=True)
    z = torch.randint(-1, 11, (n * 2,), device=device, dtype=torch.int32)[::2]
    # Noncontiguous species, unsorted batches, an unused graph, clamping and signed totals.
    batch = torch.arange(n, device=device) % max(graphs - 1, 1)
    psi = torch.tensor([-1.7, 0., 2.25, 1.], device=device, dtype=torch.double)[:graphs].requires_grad_()
    args = {"Q" if attribute == "charge" else "S": psi}
    ref = reference_charge(other, z, psi, batch)
    out = layer.get_output(z, batch_seg=batch, **args)[attribute + "_embedding"]
    torch.testing.assert_close(_derivatives(out, psi, *layer.parameters()),
                               _derivatives(ref, psi, *other.parameters()), rtol=1e-10, atol=1e-10)
    with torch.no_grad():
        layer.Wq.weight.add_(0.5)
    current = layer._embed(z, psi, batch)
    torch.testing.assert_close(current, reference_charge(layer, z, psi, batch), rtol=1e-12, atol=1e-12)


def test_charge_empty_missing_and_autocast(device):
    layer = ChargeSpinEmbeddingLayer(8, max_Za=8).to(device)
    z = torch.tensor([2, 1, 7], device=device)
    q = torch.tensor([-2.], device=device)
    assert layer.get_output(z[:0], Q=q)["charge_embedding"].shape == (0, 8)
    assert torch.count_nonzero(layer.get_output(z, N=[len(z)])["charge_embedding"]) == 0
    with torch.autocast(device, dtype=torch.float16 if device == "cuda" else torch.bfloat16):
        result = layer.get_output(z, Q=q)["charge_embedding"]
        torch.testing.assert_close(result, reference_charge(layer, z, q, None), atol=0, rtol=0)


def test_inductor_signed_charge_rows_and_parameter_gradients():
    # A zero total hides the selected key in the output. Its derivative
    # distinguishes the two keys, including for negative floating-point zero.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(239)
        layer = ChargeSpinEmbeddingLayer(8, max_Za=8).double()
    z = torch.tensor([1, 6, 8] * 4)
    batch = torch.arange(4).repeat_interleave(3)
    charge = torch.tensor([1., -1., 0., -0.], dtype=torch.float64, requires_grad=True)
    inputs = (charge, *layer.parameters())
    expected = reference_charge(layer, z, charge, batch)
    derivatives = torch.autograd.grad(expected.sum(), inputs)
    torch.testing.assert_close(derivatives[0][2], derivatives[0][3])
    actual = torch.compile(layer._embed, backend="inductor", fullgraph=True)(z, charge, batch)
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs), derivatives, atol=1.e-10, rtol=1.e-10)


def test_custom_activation_stays_atomwise(device):
    layer = ChargeSpinEmbeddingLayer(8, max_Za=8, activation_fn=torch.nn.Dropout).double().to(device)
    z = torch.ones(160, dtype=torch.long, device=device)
    batch = torch.arange(len(z), device=device) % 2
    psi = torch.tensor([1., -1.], device=device, dtype=torch.double)
    torch.manual_seed(31)
    result = layer._embed(z, psi, batch)
    torch.manual_seed(31)
    expected = reference_charge(layer, z, psi, batch)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("attribute", ["charge", "spin"])
@pytest.mark.parametrize("graphs", [1, 3])
def test_electron_graph_rows(device, attribute, graphs):
    model = ElectronicEmbedding(10, 1, attribute=attribute).double().to(device)
    with torch.no_grad():
        for weight in model.resblock.parameters():
            if weight.ndim == 2:
                weight.normal_(0, 0.1)
    x = torch.randn(25, 10, device=device, dtype=torch.double, requires_grad=True)
    total = torch.tensor([-0.4, 1.6, 2.3], device=device, dtype=x.dtype)[:graphs].requires_grad_()
    args = {"Q" if attribute == "charge" else "S": total, "batch_seg": torch.arange(25, device=device) % graphs}
    ref = reference_electron(model, x, **args)
    out = model.get_electron_embedding(x, **args)
    inputs = (x, total, *model.parameters())
    torch.testing.assert_close(_derivatives(out, *inputs), _derivatives(ref, *inputs), rtol=1e-10, atol=1e-10)


def test_pair_interleaving_preserves_roles():
    model = PairChemicalRadialLayer(8, 5, 12).double()
    z = torch.tensor([1, 7, 8, 7, 6])
    i = torch.arange(105) % 5
    j = (i + 2) % 5
    rbf = torch.randn(105, 5, dtype=torch.double, requires_grad=True)
    out = model.get_output(z, rbf, i, j)["edge_embedding"]
    expected = reference_pair(model, z, rbf, i, j)
    args = (rbf, *model.parameters())
    torch.testing.assert_close(_derivatives(out, *args), _derivatives(expected, *args), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_gather_preserves_scaling_and_fallback(device, size):
    layer = GatherAtomEmbedding(scale_by_sqrt_count=True)
    inputs = {str(k): torch.randn(8, 5, dtype=torch.double, device=device, requires_grad=True)
              for k in range(size)}
    ref = reference_gather(layer, **inputs)["atom_embedding"]
    out = layer.get_output(**inputs)["atom_embedding"]
    torch.testing.assert_close(_derivatives(out, *inputs.values()), _derivatives(ref, *inputs.values()))
    inputs["half"] = torch.randn(8, 5, device=device, dtype=torch.float16)
    torch.testing.assert_close(layer.get_output(**inputs), reference_gather(layer, **inputs))
    with pytest.raises(RuntimeError):
        layer.get_output(**inputs, bad=torch.ones(1, 5, device=device))


def test_gather_rounds_small_corrections_together_in_every_field_order():
    layer = GatherAtomEmbedding()
    atom = torch.ones(1, 2, dtype=torch.float32)
    correction = torch.full_like(atom, 2 ** -24)
    fields = dict(atom_embedding=atom, charge_embedding=correction, spin_embedding=correction)
    expected = (atom.double() + 2 * correction.double()).float()
    assert torch.all(expected > atom)
    for order in permutations(fields):
        actual = layer.get_output(**{k: fields[k] for k in order})["atom_embedding"]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(layer(fields)["atom_embedding"], expected, atol=0, rtol=0)


def test_embedded_module_hooks_keep_per_atom_and_per_edge_calls():
    layer = ChargeSpinEmbeddingLayer(8, max_Za=4)
    z = torch.ones(40, dtype=torch.long)
    psi = torch.tensor([1.])
    observed = []

    def change(module, inputs, output):
        observed.append((module, output.shape))
        return output + 0.375

    with layer.Wq.register_forward_hook(change), layer.mlp[0].register_forward_hook(change):
        result = layer._embed(z, psi, None)
        assert observed == [(layer.Wq, (40, 8)), (layer.mlp[0], (40, 8))]
        torch.testing.assert_close(result, reference_charge(layer, z, psi, None))
    observed.clear()
    pair = PairChemicalRadialLayer(4, 8, 6)
    edges = torch.arange(len(z))
    rbf = torch.randn(len(z), 8)
    with pair.center.register_forward_hook(change):
        actual = pair.get_output(z, rbf, edges, edges)["edge_embedding"]
        assert observed == [(pair.center, (40, 3))]
        expected = torch.cat([pair.center(z), pair.neighbor(z)], -1) * pair.basis(rbf)
        torch.testing.assert_close(actual, expected)


def test_nuclear_config_range_and_explicit_learned_table():
    with pytest.raises(ValueError, match="Z=86"):
        NuclearEmbedding(94, 8)
    learned = NuclearEmbedding(94, 8, use_electron_config=False).eval()
    assert learned.get_embedding(torch.tensor([85, 94])).shape == (2, 8)
