"""Compiled pipelines must not recompile when called again on the same inputs."""

import pytest
import torch
import torch._dynamo


@pytest.mark.parametrize("fullgraph", [False, True])
@pytest.mark.parametrize("use_pyg", [False, True])
def test_compiled_energy_reduction_freezes_each_layers_first_fields(fullgraph, use_pyg):
    from enerzyme.models.layers.reduce import EnergyReduceLayer
    from torch_geometric.data import Data

    @torch.compile(backend="eager", fullgraph=fullgraph)
    def energy(layer, fields):
        return layer(fields)["E"]

    def fields(correction=None):
        values = {"Ea": torch.tensor([1., 2.]), "Za": torch.ones(2, dtype=torch.long),
                  "batch" if use_pyg else "batch_seg": torch.zeros(2, dtype=torch.long), "N": torch.tensor([2])}
        if correction is not None:
            values[correction] = torch.tensor([10., 20.])
        return Data(**values) if use_pyg else values

    torch._dynamo.reset()
    try:
        for layer in (EnergyReduceLayer(), EnergyReduceLayer()):
            torch.testing.assert_close(energy(layer, fields()), torch.tensor([3.]))
            with torch._dynamo.config.patch(error_on_recompile=True):
                torch.testing.assert_close(energy(layer, fields()), torch.tensor([3.]))
            torch.testing.assert_close(energy(layer, fields("Eextraa")), torch.tensor([3.]))
            torch.testing.assert_close(layer(fields("Eextraa"))["E"], torch.tensor([3.]))

        layer = EnergyReduceLayer()
        torch.testing.assert_close(energy(layer, fields("Eextraa")), torch.tensor([33.]))
        layer.reset_field_name(Eextraa="correction")
        torch.testing.assert_close(energy(layer, fields("correction")), layer(fields("correction"))["E"])
    finally:
        torch._dynamo.reset()


def test_compiled_pipeline_second_call_reuses_its_graphs():
    # Layers adapt their input fields lazily on the first call. Doing that by
    # mutating the layer while it is traced made the second call fail the
    # guard on the flag and recompile every graph that inlines the layer.
    from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules

    torch.manual_seed(0)
    model = build("schnet").double()
    batch = make_batch(random_molecules(3, [4, 5], density=0.12), torch.float64)
    expected = forward(model, batch, torch.float64)
    expected = {k: expected[k].detach() for k in ("E", "Fa")}
    fresh = build("schnet").double()
    fresh.load_state_dict(model.state_dict())
    torch._dynamo.reset()
    compiled = torch.compile(fresh, backend="eager")
    forward(compiled, batch, torch.float64)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for _ in range(2):
            out = forward(compiled, batch, torch.float64)
            for key, value in expected.items():
                torch.testing.assert_close(out[key].detach(), value, rtol=1e-12, atol=1e-12)
    torch._dynamo.reset()


def test_float64_cuda_forces_compile_without_mix_order_reductions():
    # PyTorch 2.13 emits float32 accumulators for float64 mix-order reductions,
    # which Triton rejects. Only float64 CUDA coordinates change the setting.
    from types import SimpleNamespace
    from torch._functorch import config as autograd_config
    from torch._inductor import config
    from enerzyme.models.layers.compiled_grad import float64_cuda_reduction_scope

    if not hasattr(config.triton, "mix_order_reduction"):
        return
    default = config.triton.mix_order_reduction
    lazy = getattr(autograd_config, "force_non_lazy_backward_lowering", None)
    cuda64 = SimpleNamespace(is_cuda=True, dtype=torch.float64)
    for training in (False, True):
        core = SimpleNamespace(training=training)
        with float64_cuda_reduction_scope(core, {"Ra": cuda64}):
            assert config.triton.mix_order_reduction is False
            if lazy is not None:
                assert autograd_config.force_non_lazy_backward_lowering is (training or lazy)
        assert config.triton.mix_order_reduction == default
    with float64_cuda_reduction_scope(SimpleNamespace(training=False, _cuda_mix_order_reduction=False),
                                      {"Ra": SimpleNamespace(is_cuda=True, dtype=torch.float32)}):
        assert config.triton.mix_order_reduction is False
    for coordinates in (torch.zeros(2, 3, dtype=torch.float64), SimpleNamespace(is_cuda=True, dtype=torch.float32)):
        with float64_cuda_reduction_scope(SimpleNamespace(training=True), {"Ra": coordinates}):
            assert config.triton.mix_order_reduction == default


def test_compiled_dropout_preserves_unused_draw_and_rng_after_backward():
    from enerzyme.models.mp.nn.drop import NativeDropout

    dropout = NativeDropout(0.5)
    edge = torch.ones(32, 12, requires_grad=True)
    node = torch.ones(9, 12, requires_grad=True)

    def update(edge, node):
        dropout(edge)
        return dropout(node).square()

    def step(run):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(22)
            out = run(edge, node)
            rng = torch.get_rng_state()
            gradients = torch.autograd.grad(out.sum(), (edge, node), allow_unused=True)
            assert torch.equal(torch.get_rng_state(), rng)
            return out, gradients, rng

    expected = step(update)
    actual = step(torch.compile(update, backend="aot_eager", fullgraph=True))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_compiled_dropout_respects_checkpoint_replay_and_deterministic_limits():
    from torch.utils.checkpoint import checkpoint
    from enerzyme.models.mp.nn.drop import NativeDropout

    d = NativeDropout(.3)
    drop_all, keep_all = NativeDropout(1.), NativeDropout(0.)

    def body(x):
        return d(x.sin()) * d(x.cos())

    def update(x):
        d(x[:2])  # An unused draw outside the checkpoint remains ordered.
        return drop_all(x) + checkpoint(body, x, use_reentrant=False) + d(keep_all(x))

    def step(run):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            x = torch.linspace(.1, 2., 80, dtype=torch.double).reshape(10, 8).requires_grad_()
            y = run(x)
            state = torch.get_rng_state()
            grad, = torch.autograd.grad(y.sum(), x)
            assert torch.equal(torch.get_rng_state(), state)
            return y, grad, state

    expected = step(update)
    actual = step(torch.compile(update, backend="aot_eager", fullgraph=True))
    torch.testing.assert_close(actual, expected)


def test_preserve_dropout_order_only_for_stochastic_force_training():
    from types import SimpleNamespace
    from torch._inductor import config
    from enerzyme.models.layers.compiled_grad import float64_cuda_reduction_scope

    if not hasattr(config, "reorder_for_peak_memory"):
        return
    with config.patch(fallback_random=False, reorder_for_peak_memory=True):
        for training, stochastic in ((True, True), (False, True), (True, False)):
            model = SimpleNamespace(training=training, _match_training_dropout=stochastic)
            with float64_cuda_reduction_scope(model, {"Ra": torch.zeros(2, 3)}):
                assert config.fallback_random is (training and stochastic)
                assert config.reorder_for_peak_memory is not (training and stochastic)
            assert not config.fallback_random and config.reorder_for_peak_memory


def test_float64_cuda_scope_is_not_traced_into_recompiles():
    # The force entry points only skip their own frame. Traced, the scope would
    # guard on the Inductor flag it patches and recompile on every later call.
    from types import SimpleNamespace
    from enerzyme.models.layers.compiled_grad import float64_cuda_reduction_scope

    core = SimpleNamespace(training=False)
    inputs = {"Ra": SimpleNamespace(is_cuda=True, dtype=torch.float64)}

    def step(x):
        with float64_cuda_reduction_scope(core, inputs):
            y = x * 2
        return y + 1

    torch._dynamo.reset()
    compiled = torch.compile(step, backend="eager")
    x = torch.ones(3)
    compiled(x)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for _ in range(3):
            torch.testing.assert_close(compiled(x), x * 2 + 1)
    torch._dynamo.reset()
