"""Shared parameter mapping and gradient checks for vector attention recipes."""

from copy import deepcopy
from pathlib import Path

import torch
from .recipe_forces import fullgraph_forces

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.diagnostics.harness import build, clone_batch, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


def copy_module(src, dst):
    dst.load_state_dict(src.state_dict(), strict=True)
    return [(param, dst.get_parameter(name)) for name, param in src.named_parameters()]


@torch.no_grad()
def copy_attention(native, recipe, *, output=True):
    """Match one neighbor program, independent attention layers and an optional final norm."""
    pairs = copy_module(native.pre_sequence, recipe.pre_sequence)
    pairs += copy_module(native.post_sequence, recipe.post_sequence)
    start = recipe.blocks[0].fn
    neighbors = native.embed.neighborhood
    pairs += copy_module(neighbors.species.embedding, start.op_species_j)
    pairs += copy_module(neighbors.distance_proj, start.op_distance_proj)
    pairs += copy_module(neighbors.combine, start.op_combine)
    if native.embed.edge_embedding is not None:
        pairs += copy_module(native.embed.edge_embedding.edge_proj, start.op_edge_proj)
    for index in range(native.num_layers):
        layer, fn = native.blocks[index].module, recipe.blocks[index + 1].fn
        for name, module in layer.named_children():
            pairs += copy_module(module, getattr(fn, "op_" + name))
        if hasattr(layer, "ratio"):
            fn.op_ratio.weight.copy_(layer.ratio)
            pairs.append((layer.ratio, fn.op_ratio.weight))
    if output:
        head = recipe.blocks[-1].fn
        pairs += copy_module(native.head.out_norm, head.op_out_norm)
        if native.head.vec_out_norm is not None:
            pairs += copy_module(native.head.vec_out_norm, head.op_vec_out_norm)
    return pairs


def assert_coverage(native, recipe, pairs):
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    assert len(pairs) == len(list(native.parameters())) == len(list(recipe.parameters()))


def exported_attention(native, bound):
    """Instantiate the exported template as a separate model, then map its weights."""
    info = bound.block_recipe
    spec = info["template"]
    layers, params = recipe_pipeline(CONFIG / f"recipe_{info['preset']}.yaml")
    params.update(recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"],
                  cutoff_sr=spec["cutoff"], max_Za=native.embed.max_Za)
    for step in layers:
        if step["name"] == "RangeSeparation":
            step.setdefault("params", {})["include_self"] = native.embed.include_self
    recipe = build("recipe", layers, params).double()
    assert recipe.feature_spec == native.feature_spec
    pairs = copy_module(native.pre_sequence, recipe.pre_sequence)
    pairs += copy_module(native.post_sequence, recipe.post_sequence)
    owners = [(native.embed, info["embedding_bindings"])]
    owners.extend(zip(native.blocks, info["bindings"].values(), strict=True))
    with torch.no_grad():
        for index, block in enumerate(recipe.blocks):
            owner, paths = owners[index]
            for label, op in block.fn.named_children():
                key = label.removeprefix("op_")
                if key in info["head_bindings"] and index == len(recipe.blocks) - 1:
                    source, path = native.head, info["head_bindings"][key]
                elif key in paths:
                    source, path = owner, paths[key]
                else:
                    assert not op.state_dict(), key
                    continue
                if key == "ratio":
                    weight = source.get_parameter(path)
                    op.weight.copy_(weight)
                    pairs.append((weight, op.weight))
                else:
                    pairs += copy_module(source.get_submodule(path), op)
    assert_coverage(native, recipe, pairs)
    return recipe, pairs


def models(name, **options):
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    _, _, defaults = get_ff_core(name)
    native_layers = deepcopy(defaults)
    core = next(layer for layer in native_layers if layer["name"] == "Core")
    core["params"].update(num_heads=4, num_layers=3, **options)
    native_params = {k: v for k, v in params.items() if k != "recipe"}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(74)
        native = build(name, native_layers, native_params).double()
        for block in native.blocks:
            if hasattr(block.module, "ratio"):
                # Distinct coefficients detect a permutation of body orders.
                block.module.ratio.detach().uniform_(-0.5, 1.25)
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            assert recipe.head.output_fields == native.head.output_fields
            for key in ("layer1", "layer2", "layer3"):
                changes = recipe.recipe_plan["blocks"][key]["rewrites"]
                assert ("transport_sum transported" in changes) == optimize
            pairs = copy_attention(native, recipe)
            assert_coverage(native, recipe, pairs)
            variants.append((recipe, pairs))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def batch_for(case):
    batch = make_batch(random_molecules(25, [1] if case == "isolated" else [6, 3, 1], density=0.18))
    if case == "directed":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    if case == "images":
        # An existing on-site pair and a periodic self-image of another atom.
        for key in ("idx_i", "idx_j"):
            batch[key] = torch.cat((batch[key], torch.tensor([0, 1])))
        batch["offsets"] = torch.zeros(len(batch["idx_i"]), 3, dtype=torch.double)
        batch["offsets"][-1, 0] = 0.75
    return batch


def evaluate(model, batch, *, vectors=False, compiled=False):
    model.zero_grad(set_to_none=True)
    if compiled:
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True, capture_scalar_outputs=True):
            out = fullgraph_forces(model, batch)
    else:
        out = forward(model, batch, torch.double, train=True)
    loss = out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()
    if vectors:
        loss += out["atom_vector_feature"].square().mean()
        if "atom_l2_feature" in out:
            loss += out["atom_l2_feature"].square().mean()
    loss.backward()
    fields = ("atom_embedding", "rbf", "atom_feature", "atom_vector_feature", "Ea", "E", "Fa")
    if "atom_l2_feature" in out:
        fields += ("atom_l2_feature",)
    return {k: out[k].detach() for k in fields}


def check_parity(native, variants, case):
    batch = batch_for(case)
    expected = evaluate(native, batch, vectors=case == "vectors")
    assert expected["atom_vector_feature"].shape == (len(batch["Za"]), 3, 16)
    if native.lmax == 2:
        assert expected["atom_l2_feature"].shape == (len(batch["Za"]), 5, 16)
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = evaluate(recipe, batch, vectors=case == "vectors")
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-10)


def check_graph(variants):
    model = variants[-1][0]
    batch = batch_for("mixed")
    try:
        torch.compiler.reset()
        expected = evaluate(model, batch)
        gradients = [p.grad for p in model.parameters()]
        result = evaluate(model, batch, compiled=True)
        torch.testing.assert_close(result, expected, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close([p.grad for p in model.parameters()], gradients, atol=1e-9, rtol=1e-9)
    finally:
        torch.compiler.reset()


def check_terminal_vector(native, variants):
    """Scalar force losses must leave the independent vector tail untouched."""
    model, pairs = variants[-1]
    tail = model._terminal_vector
    assert not list(tail.prefix.parameters()) and not list(tail.suffix.parameters())
    batch = batch_for("mixed")
    try:
        torch.compiler.reset()
        compiled = torch.compile(model, backend="aot_eager")
        for vectors in (False, True):
            expected = evaluate(native, batch, vectors=vectors)
            actual = evaluate(compiled, batch, vectors=vectors)
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
            for p, q in pairs:
                torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-9)
    finally:
        torch.compiler.reset()


def check_initial_vectors(native, variants):
    """Compare a nonzero input, including the force-loss gradient sent to its producer."""
    batch = batch_for("directed")
    shape = (len(batch["Za"]), native.angular_dim, native.dim_embedding)
    seed = 0.1 * torch.randn(shape, dtype=torch.double, generator=torch.Generator().manual_seed(11))

    def run(model):
        model.train()
        data = clone_batch(batch, torch.double)
        data["Ra"].requires_grad_(True)
        data["atom_vector_embedding"] = seed.clone().requires_grad_(True)
        out = model(data)
        loss = out["E"].square().mean() + (out["Fa"] - data["Ra"].detach().cos()).square().mean()
        (grad,) = torch.autograd.grad(loss, data["atom_vector_embedding"])
        assert grad.norm() > 0
        fields = ("E", "Fa", "atom_feature", "atom_vector_feature", "atom_l2_feature")
        return {k: out[k].detach() for k in fields if k in out}, grad

    expected = run(native)
    for recipe, _ in variants:
        torch.testing.assert_close(run(recipe), expected, atol=1e-10, rtol=1e-10)
    return batch, seed
