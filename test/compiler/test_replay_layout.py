"""CPU checks of the live training replay guard, without recording a CUDA graph."""
from collections import OrderedDict

import pytest
import torch
from torch import nn

from enerzyme.models.mp.replay import ForceLossReplay


def _checked(model):
    capture = object.__new__(ForceLossReplay)
    capture._model = model
    capture._captured_layout = capture._layout()
    capture._target_e, capture._target_f = torch.zeros(1), torch.zeros(1, 3)
    capture._dispatch = lambda *args: True
    return lambda: capture(None, None, None, torch.ones(1), torch.ones(1, 3))


def _tied():
    model = nn.Module()
    model.p = nn.Parameter(torch.ones(2))
    model.q = nn.Parameter(torch.zeros(2))
    model.alias = model.p
    model.register_parameter("empty", None)
    model.register_buffer("a", torch.ones(1), persistent=False)
    model.register_buffer("b", torch.zeros(1))
    model.register_buffer("table", model.a)
    model.register_buffer("unused", None)
    model.left, model.right = nn.Linear(2, 2), nn.Linear(2, 2)
    model.tied = model.left
    model.add_module("spare", None)
    return model


@pytest.mark.parametrize("slot,replacement", [
    ("alias", "q"), ("empty", "q"), ("table", "b"), ("unused", "a"), ("tied", "right"), ("spare", "left"),
])
def test_rejects_rebound_alias_when_deduplicated_lists_stay_the_same(slot, replacement):
    model = _tied()
    run = _checked(model)
    assert run()
    unique = tuple(map(id, model.parameters())), tuple(map(id, model.buffers()))
    setattr(model, slot, getattr(model, replacement))
    assert unique == (tuple(map(id, model.parameters())), tuple(map(id, model.buffers())))
    with pytest.raises(ValueError, match="recapture"):
        run()


def test_updates_and_hooks():
    model = _tied()
    run = _checked(model)
    with torch.no_grad():
        model.p.add_(1)
    assert run()
    for register in (model.p.register_hook, model.p.register_post_accumulate_grad_hook):
        with register(lambda *_: None), pytest.raises(ValueError, match="parameter gradient hooks"):
            run()
    for register in (model.right.register_forward_pre_hook, model.left.register_full_backward_hook,
                     nn.modules.module.register_module_forward_hook):
        with register(lambda *_: None), pytest.raises(ValueError, match="recapture"):
            run()
    model.left.eval()
    with pytest.raises(ValueError, match="recapture"):
        run()
    model.left.train()
    assert run()
    model.a.add_(1)
    with pytest.raises(ValueError, match="recapture"):
        run()


@pytest.mark.parametrize("kind", ["order", "parameter", "requires_grad", "storage", "forward"])
def test_rejects_structural_changes(kind):
    model = _tied()
    run = _checked(model)
    if kind == "order":
        model._parameters["alias"] = model._parameters.pop("alias")
    elif kind == "parameter":
        model.q = nn.Parameter(model.q.detach())
    elif kind == "requires_grad":
        model.q.requires_grad_(False)
    elif kind == "storage":
        with torch.no_grad():
            model.q.set_(model.q.clone())
    else:
        model.right.forward = lambda x: x
    with pytest.raises(ValueError, match="recapture"):
        run()


def test_custom_parent_iterators_and_mapping():
    model = _tied()
    virtual = nn.Parameter(torch.ones(1))
    model.parameters = lambda: iter((*nn.Module.parameters(model), virtual))
    run = _checked(model)
    assert run()
    with virtual.register_hook(lambda *_: None), pytest.raises(ValueError, match="parameter gradient hooks"):
        run()
    model.parameters = lambda: iter(nn.Module.parameters(model))
    with pytest.raises(ValueError, match="recapture"):
        run()

    run = _checked(model)
    assert run()
    model.alias = model.q
    with pytest.raises(ValueError, match="recapture"):
        run()

    class Reversed(OrderedDict):
        def items(self):
            return reversed(list(super().items()))

    model = _tied()
    model._buffers = Reversed(model._buffers)
    run = _checked(model)
    assert run()
    model._buffers.move_to_end("b")
    with pytest.raises(ValueError, match="recapture"):
        run()


def test_custom_descendant_traversal():
    extra = nn.Linear(1, 1)

    class Custom(nn.Module):
        def named_modules(self, memo=None, prefix="", remove_duplicate=True):
            yield from extra.named_modules(memo, prefix, remove_duplicate)

    model = nn.Sequential(nn.Linear(2, 1), Custom())
    run = _checked(model)
    assert run()
    extra.eval()
    with pytest.raises(ValueError, match="recapture"):
        run()
    extra.train()
    assert run()
    extra.weight = nn.Parameter(extra.weight.detach())
    with pytest.raises(ValueError, match="recapture"):
        run()
