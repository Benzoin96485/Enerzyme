"""Atom to cloud lift and the immutable, role-aware Verlet graph."""

import torch
from torch import nn
from torch.nn import functional as F

from ..layers import BaseFFLayer
from ..mp.block import BlockState
from ..mp.core import Embed
from ..mp.graph import GraphContext
from ..mp.basis.hybrid import HybridExpSincRBF
from ..mp.ops.sites import radial_tanh, site_candidates
from ..mp.equivariant.cartesian import symmetric_traceless as sym_traceless
from .geometry import covariance, dot


def pair_filter(layers, h, edge, graph):
    """Project both atom endpoints once before the gather."""
    left, right, radial = layers[0].weight.split(
        (h.size(-1), h.size(-1), edge.size(-1)), 1
    )
    x = graph.left(F.linear(h, left)) + graph.right(F.linear(h, right))
    return layers[2](layers[1](x + F.linear(edge, radial, layers[0].bias)))


class CloudInitializer(nn.Module):
    wide_centers = False

    def __init__(
        self,
        hidden_dim: int = 196,
        num_vec_channels: int = 72,
        num_quad_channels: int = 32,
        d_edge_vec: int = 24,
        k_bond_splats: int = 1,
        num_radial: int = 32,
        r_max: float = 5.5,
        r0: float = 0.06,
        s_min: float = 0.2,
        max_shift: float = 0.5,
        anisotropic: bool = True,
        max_z: int = 100,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_vec = num_vec_channels
        self.num_quad = num_quad_channels
        self.d_ev = d_edge_vec
        self.k_bond = k_bond_splats
        self.n_roles = 1 + k_bond_splats
        self.r_max = r_max
        self.r0 = r0
        self.s_min = s_min
        self.max_shift = max_shift
        self.anisotropic = bool(anisotropic)
        self.z_emb = nn.Embedding(max_z, hidden_dim)
        self.role_emb = nn.Embedding(self.n_roles, hidden_dim)
        self.rbf = HybridExpSincRBF(num_radial=num_radial, r_max=r_max, r0=r0)
        out_pair = (
            hidden_dim
            + self.n_roles * num_vec_channels
            + self.n_roles * num_quad_channels
            + k_bond_splats
        )
        self.pair_filter = nn.Sequential(
            nn.Linear(2 * hidden_dim + num_radial, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_pair),
        )
        self.nbr_proj = nn.Linear(hidden_dim, hidden_dim)
        dh = hidden_dim // 2
        cov_out_dim = 1 + d_edge_vec + num_quad_channels if self.anisotropic else 1
        self.cov_mlp = nn.Sequential(
            nn.Linear(hidden_dim, dh), nn.SiLU(), nn.Linear(dh, cov_out_dim)
        )
        self.cov_v_proj = (
            nn.Linear(num_vec_channels, d_edge_vec, bias=False)
            if self.anisotropic
            else None
        )
        self.register_buffer("eye3", torch.eye(3))

    def _messages(self, pos, z, graph):
        if self.wide_centers and (
            pos.dtype not in (torch.float32, torch.float64)
            or torch.is_autocast_enabled(pos.device.type)
        ):
            raise ValueError("a precision span requires FP32 or FP64 without autocast")
        delta = graph.displacement(pos)
        r2 = dot(delta, delta)
        unit = delta * torch.rsqrt(r2 + self.r0**2)[:, None]
        radial, env = self.rbf(r2)
        h = self.z_emb(z)
        messages = (
            pair_filter(self.pair_filter, h, radial, graph) * (env * 0.25)[:, None]
        )
        k = self.n_roles
        scalar, v, q, shift = messages.split(
            (self.hidden_dim, k * self.num_vec, k * self.num_quad, self.k_bond), -1
        )
        mu = pos[:, None].expand(-1, k, -1)
        if self.k_bond and self.max_shift:
            raw = graph.sum(unit[:, None] * shift[..., None])
            if self.wide_centers and pos.dtype == torch.float32:
                # The offset can be much smaller than the coordinate. Keep
                # the low bits until nearby centers have been subtracted.
                mu = mu.double()
            mu = torch.cat(
                (mu[:, :1], mu[:, 1:] + self.max_shift * radial_tanh(raw)), 1
            )
        return mu.flatten(0, 1), h, unit, scalar, v, q

    def forward(self, pos, z, graph):
        mu, h, unit, scalar, v, q = self._messages(pos, z, graph)
        k = self.n_roles
        h = h + graph.sum(graph.right(self.nbr_proj(h)) * scalar)
        roles = self.role_emb(torch.arange(k, device=pos.device))
        h = (h[:, None] + roles).flatten(0, 1)

        v = graph.sum(unit[:, :, None] * v[:, None])
        v = v.view(len(pos), 3, k, self.num_vec).transpose(1, 2).flatten(0, 1)
        dyad = unit[:, :, None] * unit[:, None, :]
        q = graph.sum(dyad[..., None] * q[:, None, None])
        q = q.view(len(pos), 3, 3, k, self.num_quad).movedim(3, 1).flatten(0, 1)
        q = sym_traceless(q)
        shape = covariance(self, h, self.cov_v_proj(v) if self.anisotropic else None, q)
        return h, v, q, mu, shape


class CloudLiftLayer(BaseFFLayer):
    """Static atom and initial cloud bases. The Core receives only the lifted graph."""

    _uses_prepared_topology = True
    wide_radial = False

    def precision_paths(self):
        if self.options.k_bond_splats and self.options.max_shift:
            yield ("centers", "displacement")
            yield ("centers", "displacement", "radial")

    def bind_precision_path(self, path):
        self.initializer.wide_centers = True
        self.wide_radial = path[-1] == "radial"

    fields = ("Ra", "Za", "batch_seg", "cell", "offsets", "pbc")

    def __init__(self, options):
        super().__init__(
            input_fields=set(self.fields),
            output_fields={"cloud_lift", "rbf", "cloud_window"},
        )
        self.initializer = CloudInitializer(**options.for_component(CloudInitializer))
        self.edge_init_rbf = HybridExpSincRBF(
            options.num_radial, options.r_max, options.r0
        )
        self.options = options

    @staticmethod
    def _validate(inputs):
        for key in ("pbc", "offsets", "cell"):
            value = inputs.get(key)
            if value is not None and torch.as_tensor(value).any():
                raise ValueError("TUCIP supports nonperiodic molecules only")

    @staticmethod
    def _atoms(inputs):
        pos = inputs["Ra"]
        z = inputs["Za"].long().reshape(-1)
        batch = inputs.get("batch_seg")
        batch = torch.zeros_like(z) if batch is None else batch.long().reshape(-1)
        return pos, z, batch

    def _cloud_graph(self, mu, batch, prepared=None, buffer=0.0):
        p = self.options
        roles = 1 + p.k_bond_splats
        group = batch.repeat_interleave(roles)
        movable = (torch.arange(len(mu), device=mu.device) % roles != 0).to(mu.dtype)
        # Static centers need no skin. The mobile list bounds both endpoints
        # separately around their initial centers, not around the nuclei.
        skin = movable * p.max_shift if p.k_bond_splats and p.max_shift else None
        graph = (
            prepared
            if prepared is not None
            else site_candidates(
                mu, group, p.r_max + buffer + (0.03 if skin is not None else 0), skin
            )
        )
        return graph, group, movable

    def topology(self, inputs, *, skin=None):
        self._validate(inputs)
        pos, z, batch = self._atoms(inputs)
        p = self.options
        atom = site_candidates(pos, batch, p.r_max + (skin or 0.0))
        mu = self.initializer._messages(pos, z, atom)[0]
        if self.initializer.wide_centers:
            mu = mu.to(pos.dtype)
        graph, group, _ = self._cloud_graph(mu, batch, buffer=skin or 0.0)
        return atom, graph, group, mu

    def get_output(self, **inputs):
        # Lift before selecting a plan so calibration observes cloud counts.
        prepared = inputs.get("_prepared_topology")
        if prepared is None:
            self._validate(inputs)
        pos, z, batch = self._atoms(inputs)
        p = self.options
        atom = site_candidates(pos, batch, p.r_max) if prepared is None else prepared[0]
        h, v, q, mu, shape = self.initializer(pos, z, atom)
        # Topology and later layers see the public centers, including when
        # a prepared graph is used by the coordinate VJP.
        wide = self.initializer.wide_centers and pos.dtype == torch.float32
        centers = mu.to(pos.dtype) if wide else mu
        graph, group, movable = self._cloud_graph(
            centers, batch, None if prepared is None else prepared[1]
        )
        roles = 1 + p.k_bond_splats
        delta = graph.displacement(mu)
        r2 = dot(delta, delta)
        r0 = r2.new_full(r2.shape, p.r0)
        if roles > 1 and p.r0_intra > p.r0:
            r0 = torch.where(graph.i // roles == graph.j // roles, p.r0_intra, r0)
        if wide and not self.wide_radial:
            r2 = r2.to(pos.dtype)
        radial, env = self.edge_init_rbf(r2)
        if wide:
            delta, r2, r0 = delta.to(pos.dtype), r2.to(pos.dtype), r0.to(pos.dtype)
            radial, env = radial.to(pos.dtype), env.to(pos.dtype)
        return dict(
            cloud_lift=(h, v, q, centers, shape, delta, r2, graph, movable, r0, group),
            rbf=radial,
            cloud_window=env,
        )


class CloudEmbed(Embed):
    precision_fields = ("cache", "rbf", "cutoff_values")
    input_fields = ("cloud_lift", "rbf", "cloud_window", *CloudLiftLayer.fields)

    def __init__(self, options):
        super().__init__()
        width = options.d_edge + options.d_bond_vec
        self.edge_init = nn.Sequential(
            nn.Linear(2 * options.hidden_dim + options.num_radial, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.options = options

    @staticmethod
    def context(inputs):
        h, v, q, mu, shape, delta, r2, graph, movable, r0, group = inputs["cloud_lift"]
        ctx = GraphContext(
            graph.i,
            graph.j,
            len(mu),
            rbf=inputs["rbf"],
            cutoff_values=inputs["cloud_window"],
            inputs=inputs,
            batch=group,
            key=(),
        )
        ctx.cache["cloud_lift"] = (h, v, q, mu, shape, delta, r2)
        ctx.cache["cloud_fixed"] = (graph, mu, movable, r0)
        return ctx

    def forward(self, inputs, ctx):
        h, v, q, mu, shape, delta, r2 = ctx.cache.pop("cloud_lift")
        graph, _, _, r0 = ctx.cache["cloud_fixed"]
        edge = (
            pair_filter(self.edge_init, h, ctx.rbf, graph) * ctx.cutoff_values[:, None]
        )
        w, b = edge.split((self.options.d_edge, self.options.d_bond_vec), -1)
        unit = delta * torch.rsqrt(r2 + r0.square())[:, None]
        return BlockState(h, (v, q, mu, shape), (w, unit[:, :, None] * b[:, None]))
