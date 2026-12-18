"""DPA3 scalar edge seeds and smooth gates on the short-range graph."""

from __future__ import annotations

import torch
from torch import nn

from ..mp.basis.envelope import exponential_switch, polynomial_transition
from ..mp.nn.activation import resolve_scalar_activation
from ._base_layer import BaseFFLayer
from .rbf import BaseRBF


class DPA3RadialLayer(BaseRBF):
    """Publish [distance, edge gate, angle gate, protected r², edge seed].

    The distance column keeps angular and radial derivatives on the same
    cast when geometry and embeddings have different floating-point dtypes.
    The Core selects the same rows for these columns and its line graph.
    """

    defaults = dict(
        e_rcut=6.0, e_rcut_smth=5.0, a_rcut=4.0, a_rcut_smth=3.5,
        switch="polynomial", switch_decay=20.0, fix_stat_std=0.3, env_protection=0.0,
        edge_init_use_dist=False, activation="silu",
    )

    def _init_radial_module(self, apply_cutoff_fn):
        BaseFFLayer.__init__(self, input_fields={"Dij_sr", "atom_embedding"}, output_fields={"rbf"})

    def __init__(
        self,
        e_rcut: float | None = None,
        e_rcut_smth: float | None = None,
        a_rcut: float | None = None,
        a_rcut_smth: float | None = None,
        switch: str | None = None,
        switch_decay: float | None = None,
        fix_stat_std: float | None = None,
        env_protection: float | None = None,
        edge_init_use_dist: bool | None = None,
        activation: str | None = None,
        e_dim: int | None = None,
    ):
        super().__init__(None, e_rcut, apply_cutoff_fn=False)
        self.options = dict(
            e_rcut=e_rcut, e_rcut_smth=e_rcut_smth, a_rcut=a_rcut, a_rcut_smth=a_rcut_smth,
            switch=switch, switch_decay=switch_decay, fix_stat_std=fix_stat_std, env_protection=env_protection,
            edge_init_use_dist=edge_init_use_dist, activation=activation,
        )
        if e_dim is not None:
            self.bind(e_dim)

    def bind(self, e_dim, **core):
        """Resolve layer and legacy Core options before initializing the angle map."""
        settings = self.defaults.copy()
        for key, explicit in self.options.items():
            value = core.get(key)
            if explicit is not None and value is not None and explicit != value:
                raise ValueError(f"DPA3Radial {key} must match Core {key}")
            if explicit is not None:
                settings[key] = explicit
            elif value is not None:
                settings[key] = value
        if type(e_dim) is not int or e_dim < 1:
            raise ValueError("e_dim must be a positive integer")
        if self.num_rbf is not None and self.edge_embed.out_features != e_dim:
            raise ValueError("DPA3Radial e_dim must match Core e_dim")
        self.cutoff_sr = self.e_rcut = float(settings["e_rcut"])
        self.e_rcut_smth = float(settings["e_rcut_smth"])
        self.a_rcut = float(settings["a_rcut"])
        self.a_rcut_smth = float(settings["a_rcut_smth"])
        self.switch = settings["switch"]
        self.switch_decay = float(settings["switch_decay"])
        self.env_protection = float(settings["env_protection"])
        self.stat_std = float(settings["fix_stat_std"])
        self.edge_init_use_dist = bool(settings["edge_init_use_dist"])
        self.act = resolve_scalar_activation(settings["activation"])
        if not 0.0 < self.a_rcut <= self.e_rcut + 1e-8:
            raise ValueError("DPA3Radial requires 0 < a_rcut <= e_rcut")
        if not 0.0 <= self.e_rcut_smth < self.e_rcut:
            raise ValueError("e_rcut_smth must lie in [0, e_rcut)")
        if not 0.0 <= self.a_rcut_smth < self.a_rcut:
            raise ValueError("a_rcut_smth must lie in [0, a_rcut)")
        if self.switch not in ("polynomial", "exponential"):
            raise ValueError("switch must be 'polynomial' or 'exponential'")
        if self.switch == "exponential" and min(self.e_rcut_smth, self.a_rcut_smth) <= 0:
            raise ValueError("exponential switch needs a positive smoothing distance")
        if self.switch_decay <= 0:
            raise ValueError("switch_decay must be positive")
        if self.stat_std < 0 or self.env_protection < 0:
            raise ValueError("fix_stat_std and env_protection must be non-negative")
        self.stat_std = self.stat_std or 1.0
        if self.num_rbf is None:
            self.num_rbf = 4 + e_dim
            self.edge_embed = nn.Linear(1, e_dim)

    def _switch(self, distance, cutoff, cuton):
        if self.switch == "polynomial":
            return polynomial_transition(distance, cutoff, cuton)
        # An outer list may extend well beyond the angular/edge radius.
        # Keep excluded distances out of the nested exponential's backward.
        inside = distance < cutoff
        gate = exponential_switch(torch.where(inside, distance, cuton), cutoff, cuton, self.switch_decay)
        return torch.where(inside, gate, 0.0)

    def get_rbf(self, Dij_sr, atom_embedding=None):
        if self.num_rbf is None:
            raise ValueError("DPA3Radial requires e_dim or a DPA3 preset")
        if Dij_sr.ndim != 1:
            raise ValueError("Dij_sr must contain one distance per edge")
        dtype = self.edge_embed.weight.dtype if atom_embedding is None else atom_embedding.dtype
        dist = Dij_sr.to(dtype=dtype)
        edge = self._switch(dist, self.e_rcut, self.e_rcut_smth)
        angle = self._switch(dist, self.a_rcut, self.a_rcut_smth)
        denom = (dist + self.env_protection).clamp(min=1e-12)
        if self.edge_init_use_dist:
            seed = self.edge_embed(dist.unsqueeze(-1))
        else:
            seed = self.act(self.edge_embed((edge / denom / self.stat_std).unsqueeze(-1)))
        return torch.cat((torch.stack((dist, edge, angle, denom.square()), -1), seed), -1)
