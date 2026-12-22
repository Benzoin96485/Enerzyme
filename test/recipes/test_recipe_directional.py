"""Compare full force-loss gradients after moving mapped models to a device."""

from importlib import import_module

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.diagnostics.audit.forces import compare_fields
from enerzyme.diagnostics.harness import build, forward
from ..helpers import recipe_polynomial as attention
from ..recipe_models import test_recipe_alignn as alignn
from ..recipe_models import test_recipe_chgnet as chgnet
from ..recipe_models import test_recipe_dimenet as dimenet
from ..recipe_models import test_recipe_dpa4 as focus
from ..recipe_models import test_recipe_e2former_v3 as v3
from ..recipe_models import test_recipe_gemnet as triplets
from ..recipe_models import test_recipe_gemnet_oc as oc
from ..recipe_models import test_recipe_gemnet_q as quads
from ..recipe_models import test_recipe_geodite as geodite
from ..recipe_models import test_recipe_visnet_pima as pima
from ..recipe_models import test_recipe_tensornet as tensors


ADDITIONAL_MODELS = (
    "xpainn", "nequix", "eqnorm", "esen", "equflash", "mace_polar", "allscaip", "spinconv",
)

MODELS = (
    "dpa4", "geodite", "tensornet", "tensornet2", "gemnet", "gemnet_q", "gemnet_oc",
    "e2former_v3", "e2former_v3_flash",
    "et", "visnet", "quinnet", "freecg", "visnet_pima", "alignn", "chgnet", "dimenet",
    *ADDITIONAL_MODELS,
)


def _pair(name):
    torch.manual_seed(188)
    if name == "dpa4":
        native = build("dpa4").double()
        focus._activate(native)
        recipe = focus._recipe()
        return native, recipe, focus._map(native, recipe)
    if name in ADDITIONAL_MODELS:
        native, variants = import_module(f"..recipe_models.test_recipe_{name}", __package__)._models()
    elif name.startswith("e2former_v3"):
        native, variants = v3._models(name)
    elif name in ("et", "visnet", "quinnet", "freecg"):
        native, variants = attention.models(name, **({"num_groups": 4} if name == "freecg" else {}))
    elif name.startswith("tensornet"):
        native, variants = tensors._models(name)
    else:
        native, variants = {
            "gemnet": triplets._models, "gemnet_q": quads._variants,
            "gemnet_oc": oc._models, "geodite": geodite._models,
            "visnet_pima": pima._models, "alignn": alignn._models,
            "chgnet": chgnet._models, "dimenet": dimenet._models,
        }[name]()
    return native, *variants[1]


def _compare(name, device, dtype, tol):
    if name not in ("dimenet", "spinconv") or device != "cuda":
        return _compare_step(name, device, dtype, tol)
    # A different summation order can also move the spin grid at a pole.
    # The six bilinear paths can magnify independent roundoff from CUDA
    # atomics. Compare the two implementations with identical reductions.
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        return _compare_step(name, device, dtype, tol)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def _compare_step(name, device, dtype, tol):
    native, recipe, mapping = _pair(name)
    if name == "mace_polar":
        from ..recipe_models.test_recipe_mace_polar import _batch

        batch = _batch("charged")
    elif name == "allscaip":
        from ..recipe_models.test_recipe_allscaip import _batch

        batch = _batch([5, 4, 1])
    else:
        batch = v3._batch("mixed") if name.startswith("e2former_v3") else tensors._batch()
    batch = {k: x.to(device) if torch.is_tensor(x) else x for k, x in batch.items()}
    # Module.to() can replace Parameters. Resolve the correspondence by
    # name before moving, then read gradients from the live parameters.
    left = {p: k for k, p in native.named_parameters()}
    right = {p: k for k, p in recipe.named_parameters()}
    keys = [(left[p], right[q]) for p, q in mapping]

    def step(model):
        torch.manual_seed(268)
        model.to(device=device, dtype=dtype)
        out = forward(model, batch, dtype, train=True)
        loss = out["E"].square().mean() + (out["Fa"] - out["Ra"].cos()).square().mean()
        loss.backward()
        return {k: out[k].detach() for k in ("E", "Fa")}, {k: p.grad for k, p in model.named_parameters()}

    expected, first = step(native)
    actual, second = step(compile_layers(recipe))
    for k, other in keys:
        x, y = first[k], second[other]
        if x is not None and y is not None:
            if name == "gemnet_q" and "mlp_cbf4.linear.weight" in k:
                x = quads._factored(x)
            y = y.reshape_as(x)
        expected[k], actual[k] = x, y
    return compare_fields(expected, actual, tol, tol)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-8), (torch.float32, 5e-4)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mapped_force_loss(name, dtype, tol, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    errors, changed, failed = _compare(name, device, dtype, tol)
    assert not changed
    assert not failed, {key: errors[key] for key in failed}
