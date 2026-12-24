"""HyFF Presto from editable scalar, vector, and traceless tensor operations."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.equivariant.cartesian import packed_l2_to_stf
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.models.mp.recipe.stf import _STFProduct
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_hyff.yaml"


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, (dst.get_parameter(name),)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for block, program in zip(native.blocks, recipe.blocks):
        fn = program.fn
        for name in ("scalar_norm", "update_norm", "s_out", "v_mix", "t_mix", "closure", "expert"):
            copy(getattr(block, name), getattr(fn, "op_" + name))
        for path in ("sender", "radial"):
            for index in (0, 2):
                copy(getattr(block, path)[index], getattr(fn, f"op_{path}{index}"))
        for kind in ("v", "t"):
            output = "current" if block.first else "out"
            copy(getattr(block, kind + "_out"), getattr(fn, f"op_{kind}_{output}"))
            if not block.first:
                copy(getattr(block, kind + "_in"), getattr(fn, f"op_{kind}_in"))
        if block.cross:
            gains = fn.op_gain_v.weight, fn.op_gain_t.weight
            with torch.no_grad():
                for gain, value in zip(gains, block.cross_gain):
                    gain.copy_(value)
            pairs.append((block.cross_gain, gains))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, group in pairs for q in group} == set(recipe.parameters())
    return pairs


def _models(optimize=True):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(53)
        layers, params = recipe_pipeline(RECIPE)
        native = build("hyff").double()
        # Exercise zero-initialized gates and readout weights too.
        with torch.no_grad():
            for p in native.parameters():
                p.add_(0.02 * torch.randn_like(p))
        recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
        return native, recipe, _match(native, recipe)


def _batch(case):
    batch = make_batch(random_molecules(108, [1] if case == "isolated" else [5, 4, 1]))
    if case == "asymmetric":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    if case != "isolated":
        batch["Q"][0] = 1.0
        batch["S"][1] = 1.0
    return batch


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "E", "Fa")}


def _compare(expected, actual, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for ref, group in pairs:
        assert all((ref.grad is None) == (p.grad is None) for p in group)
        if ref.grad is not None:
            grad = group[0].grad if len(group) == 1 else torch.stack([p.grad for p in group])
            torch.testing.assert_close(grad, ref.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("optimize", [False, True])
def test_hyff_presto(optimize):
    native, recipe, pairs = _models(optimize)
    for case in ("batch", "asymmetric", "isolated"):
        batch = _batch(case)
        expected = _evaluate(native, batch)
        assert expected["atom_feature"].shape == (len(batch["Za"]), 32, 2)
        if case == "batch":
            assert expected["Fa"].norm() > 0
            assert native.blocks[0].cross_gain.grad.norm(dim=-1).min() > 0
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            _compare(expected, _evaluate(recipe, batch), pairs)


def test_hyff_compiled_blocks():
    native, recipe, pairs = _models()
    for block in recipe.blocks:
        block.fn = torch.compile(block.fn, backend="eager", fullgraph=True)
    for distance in (3.25, 3.5, 4.75):
        batch = make_batch(random_molecules(291, [2]))
        with torch.no_grad():
            batch["Ra"].zero_()
            batch["Ra"][1, 0] = distance
        _compare(_evaluate(native, batch), _evaluate(recipe, batch), pairs)


@pytest.mark.parametrize("width", [1, 4])
def test_cartesian_tensor_products(width):
    generator = torch.Generator().manual_seed(54)
    x = torch.randn(3, 3, width, generator=generator, dtype=torch.double)
    y = torch.randn(3, 3, 4, generator=generator, dtype=torch.double)
    packed = _STFProduct("stf_outer", width == 1)(x, y)
    matrix = packed_l2_to_stf(packed.transpose(1, 2))
    outer = x.transpose(1, 2).unsqueeze(-1) * y.transpose(1, 2).unsqueeze(-2)
    isotropic = outer.diagonal(dim1=-2, dim2=-1).mean(-1)
    traceless = (outer + outer.transpose(-1, -2)) / 2 - isotropic[..., None, None] * torch.eye(
        3, dtype=x.dtype
    )
    torch.testing.assert_close(matrix, traceless)
    applied = _STFProduct("stf_apply", width == 1)(x, packed)
    torch.testing.assert_close(
        applied, (matrix @ x.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
    )
    cubic = _STFProduct("stf_trace_cube", False)(packed)
    torch.testing.assert_close(cubic, (matrix @ matrix @ matrix).diagonal(dim1=-2, dim2=-1).sum(-1))


def _spec():
    _, params = recipe_pipeline(RECIPE)
    return dict(
        params["recipe"],
        channels=params["dim_embedding"],
        num_rbf=params["num_rbf"],
        cutoff=params["cutoff_sr"],
    )


def test_hyff_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPE.parent / "recipes/recipe.schema.json").read_text())
    spec = _spec()
    jsonschema.validate(spec, schema)
    spec["state"]["tensor"]["irrep"] = "stf:5"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(spec, schema)


@pytest.mark.parametrize(
    "name,arguments,error",
    [
        ("q", ["u", "safe"], "two polar vectors"),
        ("tv_src", ["u", "v_src"], "rank-two STF"),
        ("cubic", ["vn"], "rank-two STF"),
        ("env", ["bond_length", dict(cutoff=4.5, width=6.0, order=2)], "width <= cutoff"),
        ("expert", ["environment", dict(max_Za=0, hidden=32, width=64)], "max_Za"),
        ("inv_t", ["t2", 0], "positive offset"),
    ],
)
def test_invalid_cartesian_inputs(name, arguments, error):
    spec = _spec()
    ops = spec["blocks"]["refine"]["ops"]
    instructions = (op for line in ops for op in (line["sequence"] if isinstance(line, dict) else [line]))
    op = next(line for line in instructions if line[0] == name)
    op[2:] = arguments
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)
