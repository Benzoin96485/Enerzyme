"""Trace e3nn's generated kernels through the ordinary force-training entry point."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import e3nn
import pytest
import torch

from enerzyme.models import pipeline
from enerzyme.models._e3nn_codegen import DEFAULT_DUAL_PRESETS
from enerzyme.models.ff import get_ff_core
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


def _recorded_eager(model, record):
    # The old CPU compiler deliberately avoids lowering a force VJP to
    # unknown backends. Keep the same backend identity as GraphRecorder.
    from torch._dynamo.backends.registry import lookup_backend

    record.compiler_fn = lookup_backend("eager")
    return torch._dynamo.optimize(record)(model)


def test_dual_spherical_harmonics_remains_scriptable():
    from enerzyme.models.mp.equivariant.e3nn.dispatch import _dispatch_spherical_harmonics

    xyz = torch.eye(3, dtype=torch.float64).unbind(-1)
    scripted = torch.jit.script(_dispatch_spherical_harmonics)
    torch.testing.assert_close(scripted(2, *xyz), _dispatch_spherical_harmonics(2, *xyz))


@pytest.mark.parametrize("architecture", sorted(DEFAULT_DUAL_PRESETS))
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_eager_coordinate_vjp_retains_force_loss_gradients(architecture, device):
    """Exercise the exact VJP path left eager after a Dynamo cache miss."""
    from enerzyme.models.layers.compiled_grad import forward_with_coordinate_gradients

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(163)
        _, params, _ = get_ff_core(architecture)
        model = build(architecture, build_params={**params, "e3nn_codegen": "dual"}).double().to(device).train()
    batch = make_batch(random_molecules(107, [5, 4]), torch.float64)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    weights = {k: p for k, p in model.named_parameters() if p.requires_grad}

    def evaluate(runner):
        fields = {**batch, "Ra": batch["Ra"].clone().requires_grad_()}
        out = runner(fields)
        loss = (out["Fa"] - fields["Ra"].cos()).square().mean()
        gradients = torch.autograd.grad(loss, tuple(weights.values()), allow_unused=True)
        return out["E"], out["Fa"], dict(zip(weights, gradients, strict=True))

    expected = evaluate(model)
    actual = evaluate(lambda inputs: forward_with_coordinate_gradients(model, inputs))
    assert any(v is not None and v.norm() > 0 for v in expected[2].values())
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("architecture", ["nequip", "allegro", "botnet"])
def test_fx_codegen_preserves_checkpoint_derivatives_and_captures_contractions(architecture):
    torch.compiler.reset()
    try:
        torch.manual_seed(142)
        _, build_params, _ = get_ff_core(architecture)
        reference = build(architecture).double()
        model = build(architecture, build_params={**build_params, "e3nn_codegen": "fx"}).double()
        assert not reference._scripted_force_kernels
        assert not model._scripted_force_kernels
        model.load_state_dict(reference.state_dict(), strict=True)

        calls = set()

        def record(graph, _):
            calls.update(getattr(node.target, "__name__", "") for node in graph.graph.nodes)
            return graph.forward

        batch = make_batch(random_molecules(107, [5, 4]), torch.float64)
        compiled = _recorded_eager(model, record)
        expected = forward(reference, batch, torch.float64, train=True)
        actual = forward(compiled, batch, torch.float64, train=True)
        for outputs in (expected, actual):
            (outputs["E"].square().sum() + outputs["Fa"].square().sum()).backward()
        for key in ("E", "Fa"):
            torch.testing.assert_close(actual[key], expected[key])
        assert calls & {"tensordot", "einsum"}
        assert dict(model.named_parameters()).keys() == dict(reference.named_parameters()).keys()
        for (name, weight), ref_weight in zip(model.named_parameters(), reference.parameters()):
            torch.testing.assert_close(weight.grad, ref_weight.grad, msg=name)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("architecture,dtype", [
    ("equflash_v2", torch.float32),
    ("equflash_v2", torch.float64),
    ("equiformer", torch.float32),
    ("equiformer", torch.float64),
    ("nequix", torch.float32),
    ("nequix", torch.float64),
])
def test_fx_cpu_force_training_matches_scripted_derivatives(architecture, dtype):
    torch.compiler.reset()
    try:
        torch.manual_seed(142)
        _, params, _ = get_ff_core(architecture)
        reference = build(architecture).to(dtype)
        model = build(architecture, build_params={**params, "e3nn_codegen": "fx"}).to(dtype)
        model.load_state_dict(reference.state_dict(), strict=True)
        batch = make_batch(random_molecules(107, [5, 4]), dtype)
        expected = forward(reference, batch, dtype, train=True)
        actual = forward(torch.compile(model), batch, dtype, train=True)
        for output in (expected, actual):
            (output["E"].square().sum() + output["Fa"].square().sum()).backward()
        from torch._functorch import config as autograd_config
        from torch._inductor import config

        compiled_expected = (architecture in ("nequix", "equflash_v2") and hasattr(config.cpp, "simdlen")
                             and hasattr(autograd_config, "force_non_lazy_backward_lowering"))
        for key in ("E", "Fa"):
            torch.testing.assert_close(actual[key], expected[key])
            compiled = type(actual[key].grad_fn).__name__ == "CompiledFunctionBackward"
            assert compiled == compiled_expected
        for (name, weight), ref_weight in zip(model.named_parameters(), reference.parameters()):
            torch.testing.assert_close(weight.grad, ref_weight.grad, msg=name)
    finally:
        torch.compiler.reset()


def test_concurrent_default_build_keeps_the_callers_e3nn_configuration(monkeypatch):
    entered, release, default_started, default_read = Event(), Event(), Event(), Event()
    original = e3nn.get_optimization_defaults()["jit_script_fx"]

    def read_codegen(_core, _layers, params, _verbose, _preset):
        if params.get("e3nn_codegen") == "fx":
            entered.set()
            assert release.wait(timeout=10)
        else:
            default_read.set()
        return e3nn.get_optimization_defaults()["jit_script_fx"]

    def default_build():
        default_started.set()
        return pipeline.build_model("physnet", [], {})

    monkeypatch.setattr(pipeline, "_build_layers", read_codegen)
    with ThreadPoolExecutor(2) as pool:
        fx = pool.submit(pipeline.build_model, "nequip", [], {"e3nn_codegen": "fx"})
        try:
            assert entered.wait(timeout=10)
            regular = pool.submit(default_build)
            assert default_started.wait(timeout=10)
            assert not default_read.wait(timeout=0.1)
        finally:
            release.set()
        assert fx.result() is False
        assert regular.result() is original
    assert e3nn.get_optimization_defaults()["jit_script_fx"] is original


@pytest.mark.parametrize("architecture", ["nequip", "allegro", "body-ordered", "equflash_v2"])
def test_default_compiled_kernels_match_the_scripted_checkpoint(architecture):
    import copy
    import io

    torch.compiler.reset()
    try:
        torch.manual_seed(21)
        core, params, layers = get_ff_core(architecture)
        reference = pipeline._build_layers(core, layers, params, verbose=0).double()
        model = build(architecture).double()
        assert reference._scripted_force_kernels
        assert not model._scripted_force_kernels
        if architecture == "equflash_v2":
            assert model._cpu_force_training_option == "cpp.simdlen"
        assert model.state_dict().keys() == reference.state_dict().keys()
        model.load_state_dict(reference.state_dict(), strict=True, assign=True)
        model = copy.deepcopy(model)
        stream = io.BytesIO()
        torch.save(model, stream)
        stream.seek(0)
        model = torch.load(stream, map_location="cpu", weights_only=False)
        assert model.state_dict().keys() == reference.state_dict().keys()
        batch = make_batch(random_molecules(107, [5, 4]), torch.float64)
        calls = set()

        def record(graph, _):
            calls.update(getattr(n.target, "__name__", "") for n in graph.graph.nodes)
            return graph.forward

        def result(module, runner):
            module.zero_grad(set_to_none=True)
            output = forward(runner, batch, torch.float64, train=True)
            (output["E"].square().sum() + output["Fa"].square().sum()).backward()
            return {key: output[key] for key in ("E", "Fa")}, {
                name: p.grad for name, p in module.named_parameters()
            }

        gold, expected_gradients = result(reference, reference)
        for runner in (model, _recorded_eager(model, record)):
            actual, gradients = result(model, runner)
            for key in gold:
                torch.testing.assert_close(actual[key], gold[key])
            assert gradients.keys() == expected_gradients.keys()
            for key in gradients:
                torch.testing.assert_close(gradients[key], expected_gradients[key], msg=key)
        assert calls & {"tensordot", "einsum"}
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("architecture,dtype", [
    ("e2former", torch.float64),
    ("equflash", torch.float32),
    ("equflash", torch.float64),
])
def test_opt_in_dual_kernels_preserve_gradients_and_precision_guards(architecture, dtype):
    import copy
    from enerzyme.diagnostics.audit.forces import step
    from enerzyme.models.mp.equivariant.e3nn.dispatch import _GeneratedKernel

    torch.compiler.reset()
    try:
        torch.manual_seed(21)
        from enerzyme.models.presets import default_params

        params, layers = default_params(architecture)
        if architecture == "equflash":
            params.update(dim_embedding=4, num_rbf=3)
            core = next(layer["params"] for layer in layers if layer["name"] == "Core")
            core.update(num_layers=2, lmax=1, radial_hidden=[8])
        reference = build(architecture, layers, params).to(dtype)
        model = build(architecture, layers, {**params, "e3nn_codegen": "dual"}).to(dtype)
        assert reference._scripted_force_kernels and not model._scripted_force_kernels
        model.load_state_dict(reference.state_dict(), strict=True)
        model = copy.deepcopy(model)
        if architecture == "e2former":
            products = [m for m in model.modules() if type(m).__name__ == "FullyConnectedTensorProductWigner6j"]
            assert products and all(not m.__codegen__ for m in products)
            assert all(isinstance(m._compiled_main_left_right, _GeneratedKernel) for m in products)
        graphs = []

        def record(graph, _):
            graphs.append(graph)
            return graph.forward

        batch = make_batch(random_molecules(107, [5, 4]), dtype)
        expected = step(reference, reference, batch, dtype)
        for runner in (model, _recorded_eager(model, record)):
            actual = step(model, runner, batch, dtype)
            torch.testing.assert_close(actual, expected)
        if architecture == "equflash":
            assert model._cpu_force_training_option_dtype == torch.float32
        assert len(graphs) == 1
        assert any(n.target in (torch.einsum, torch.tensordot) for n in graphs[0].graph.nodes)
    finally:
        torch.compiler.reset()


def test_default_respects_process_wide_fx_and_restores_codegen_after_failure():
    from enerzyme.models.mp.equivariant.e3nn.dispatch import _GeneratedKernel

    previous = e3nn.get_optimization_defaults()["jit_script_fx"]
    with pipeline.traceable_e3nn_kernels():
        model = build("EQUFLASH_V2")
        assert not any(isinstance(m, _GeneratedKernel) for m in model.modules())
        assert not model._scripted_force_kernels
        assert model._cpu_force_training_option == "cpp.simdlen"
    with pytest.raises(NotImplementedError):
        pipeline.build_model("botnet", [{"name": "MissingLayer"}], {"e3nn_codegen": "dual"})
    assert e3nn.get_optimization_defaults()["jit_script_fx"] is previous


def test_dual_kernel_observes_temporary_tables_and_precision_without_rebinding():
    from copy import deepcopy
    from e3nn import o3
    from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels
    from enerzyme.models.mp.equivariant.e3nn.dispatch import install_generated_kernels
    from enerzyme.models.mp.precision_core import _call_double

    with traceable_e3nn_kernels():
        layer = o3.TensorProduct("2e", "2e", "0e + 2e + 4e",
                                 [(0, 0, i, "uuu", True) for i in range(3)], shared_weights=False).float()
    original = deepcopy(layer)
    install_generated_kernels(layer)
    kernel = layer._compiled_main_left_right
    name, table = next((k, t) for k, t in layer.named_buffers() if "_w3j_2_2_2" in k)
    args = tuple(torch.ones(2, d, dtype=torch.float32, requires_grad=True) for d in (5, 5, 3))
    expected = layer(*args)
    constants = {name: torch.full_like(table, 2., requires_grad=True)}
    actual = torch.func.functional_call(layer, constants, args)
    assert not torch.equal(expected, actual)
    torch.testing.assert_close(actual, torch.func.functional_call(original, constants, args))
    assert torch.autograd.grad(actual.sum(), constants[name])[0].abs().sum() > 0

    wide = tuple(t.double() for t in args)
    result = _call_double(layer, *wide)
    torch.testing.assert_close(result, original.double()(*wide))
    assert result.dtype == torch.float64
    assert layer.get_buffer(name) is table
    assert getattr(kernel._script, name.rsplit(".", 1)[-1]) is table
    torch.testing.assert_close(layer(*args), expected)


def _generated_linear(**options):
    from e3nn import o3
    from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels

    with traceable_e3nn_kernels():
        return o3.Linear("2x0e + 3x1o + 1x2e", "3x0e + 2x1o + 3x2e + 2x1o", **options).double()


def test_partitioned_projection_changes_the_measured_program(monkeypatch):
    import copy
    from enerzyme.models.mp.equivariant.e3nn import dispatch
    from enerzyme.models.mp.fusion_cost import program_signature

    first = _generated_linear()
    second = copy.deepcopy(first)
    dispatch.install_generated_kernels(first)
    monkeypatch.setattr(dispatch, "_split_linear_partitions", lambda owner, name, graph: graph)
    dispatch.install_generated_kernels(second)
    assert type(first._compiled_main) is type(second._compiled_main)
    assert program_signature(first) != program_signature(second)
    assert program_signature(first) == program_signature(copy.deepcopy(first))


@pytest.mark.parametrize("optimized", [True, False])
def test_generated_linear_splits_share_input_and_weight_pullbacks(optimized):
    import copy
    import io
    from e3nn.util.jit import script
    from enerzyme.models.mp.equivariant.e3nn.dispatch import install_generated_kernels

    torch.manual_seed(912)
    layer = _generated_linear(_optimize_einsums=optimized)
    plain = copy.deepcopy(layer)
    original = layer._compiled_main
    install_generated_kernels(layer)
    assert sum(n.target == "split" for n in layer._compiled_main._fx.graph.nodes) == 2
    assert sum(n.target == "narrow" for n in original.graph.nodes) == 7
    stream = io.BytesIO()
    torch.save(copy.deepcopy(layer), stream)
    stream.seek(0)
    layer = torch.load(stream, weights_only=False)
    with torch.no_grad():
        plain.weight.mul_(-1.25)
    layer.load_state_dict(copy.deepcopy(plain.state_dict()), strict=True, assign=True)
    x = torch.randn(5, 32, dtype=torch.float64)[:, 1::2].requires_grad_()
    probe = torch.randn(5, layer.irreps_out.dim, dtype=x.dtype, requires_grad=True)

    def evaluate(fn, weight):
        value = fn(x)
        grad = torch.autograd.grad(value.sin(), (x, weight), probe, create_graph=True)
        mixed = torch.autograd.grad(sum(g.square().sum() for g in grad), (x, weight, probe))
        return value, grad, mixed

    ref = evaluate(plain, plain.weight)
    scripted = script(copy.deepcopy(layer))
    torch.testing.assert_close(evaluate(scripted, scripted.weight), ref, atol=0., rtol=0.)
    torch.testing.assert_close(evaluate(layer, layer.weight), ref, atol=0., rtol=0.)

    def aliased(fn):
        # An explicit weight argument can share storage and gradients with x.
        weight = x.flatten()[:layer.weight_numel]
        assert weight.data_ptr() == x.data_ptr()
        grad, = torch.autograd.grad(fn(x, weight).square().sum(), x, create_graph=True)
        return grad, torch.autograd.grad(grad.sin().sum(), x)

    torch.testing.assert_close(aliased(layer), aliased(plain), atol=0., rtol=0.)
    tangent = torch.randn_like(x)
    torch.testing.assert_close(torch.func.jvp(layer, (x,), (tangent,)), torch.func.jvp(plain, (x,), (tangent,)))
    torch.compiler.reset()
    try:
        compiled = torch.compile(layer, backend="eager", fullgraph=True)
        torch.testing.assert_close(evaluate(compiled, layer.weight), ref, atol=0., rtol=0.)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("case", ["overlap", "gap", "alias", "inplace", "custom", "stale", "hook"])
def test_generated_linear_preserves_modified_or_instrumented_fx(case):
    from enerzyme.models.mp.equivariant.e3nn.dispatch import _split_linear_partitions

    owner = _generated_linear()
    kernel = owner._compiled_main
    graph = kernel.graph
    first, second, *_ = (n for n in graph.nodes if n.target == "narrow")
    output = next(n for n in graph.nodes if n.op == "output")
    if case in ("overlap", "gap"):
        second.update_arg(2, 1 if case == "overlap" else 3)
    elif case == "alias":
        output.args = (first,)
    elif case == "inplace":
        with graph.inserting_after(first):
            graph.call_method("add_", (first, 1.))
    elif case == "hook":
        kernel.register_forward_hook(lambda m, args, value: value + 1)
    elif case == "stale":
        # A pending edit still uses standard arithmetic, but the caller
        # hasn't recompiled it and the old forward remains observable.
        import operator
        scale = next(n for n in graph.nodes if n.target is operator.mul)
        scale.update_arg(1, .375)
    else:
        with graph.inserting_before(output):
            output.args = (graph.call_function(torch.sin, (output.args[0],)),)
    if case != "stale":
        kernel.recompile()
    assert _split_linear_partitions(owner, "_compiled_main", kernel) is kernel


@pytest.mark.parametrize("options", [
    {"shared_weights": False}, {"biases": True}, {"f_in": 2, "f_out": 3}, {"instructions": [(0, 0), (1, 1)]},
])
def test_generated_linear_declines_nonstandard_or_partial_partitions(options):
    from enerzyme.models.mp.equivariant.e3nn.dispatch import _split_linear_partitions

    owner = _generated_linear(**options)
    kernel = owner._compiled_main
    assert _split_linear_partitions(owner, "_compiled_main", kernel) is kernel


def test_generated_tensor_product_keeps_one_set_of_movable_constants():
    import copy
    import io
    from e3nn import o3
    from e3nn.util.jit import script
    from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels
    from enerzyme.models.mp.equivariant.e3nn.dispatch import install_generated_kernels

    def tensor_product():
        return o3.FullyConnectedTensorProduct("3x1o+3x2e", "2x2e", "3x1o+2x2e")

    stock = tensor_product()
    with traceable_e3nn_kernels():
        product = install_generated_kernels(tensor_product())
    product.load_state_dict(stock.state_dict(), strict=True)
    assert product.state_dict().keys() == stock.state_dict().keys()
    kernel = product._compiled_main_left_right
    kernel.double()
    for name, buffer in kernel.named_buffers():
        assert "_w3j" in name and buffer.dtype == torch.float64
        assert getattr(kernel._script, name).data_ptr() == getattr(kernel._fx, name).data_ptr() == buffer.data_ptr()
    stream = io.BytesIO()
    torch.save(product, stream)
    assert kernel._fx.graph.owning_module is kernel._fx
    stream.seek(0)
    meta = torch.load(stream, map_location="meta", weights_only=False)
    assert all(buffer.device.type == "meta" for buffer in meta.buffers())
    meta.to_empty(device="cpu")
    stock.double()
    weights = {key: val.clone() for key, val in stock.state_dict().items()}
    for key in weights:
        if "_w3j" in key:
            weights[key].mul_(1.125)
    stock.load_state_dict(weights)
    meta.double().load_state_dict(copy.deepcopy(weights), assign=True)
    args = (torch.randn(8, stock.irreps_in1.dim, dtype=torch.float64),
            torch.randn(8, stock.irreps_in2.dim, dtype=torch.float64))
    torch.testing.assert_close(meta(*args), stock(*args))
    torch.testing.assert_close(script(meta)(*args), stock(*args))
