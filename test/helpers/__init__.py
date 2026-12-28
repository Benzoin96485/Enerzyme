"""Shared test controls."""

from types import MethodType


def perturb_output(model, change):
    """Make the perturbation part of the forward on every private copy."""
    def forward(self, data, *args, **kwargs):
        return change(data, type(self).forward(self, data, *args, **kwargs))

    model.forward = MethodType(forward, model)
