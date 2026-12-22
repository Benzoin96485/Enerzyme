"""Named directed edge sets and image-aware angles between different sets.

Only integer membership is prepared outside a force graph. All displacement
vectors, angular functions and gathers from the pre-Core radial fields remain
on the differentiable path. Each row index is typed by the set it addresses.
"""

from dataclasses import dataclass

import torch

from ..graph import GraphContext
from ..quadruplets import dihedral_geometry, quadruplet_indices
from .ir import Port, _name, _positive, _require


def _domain(name):
    return "edges:" + name


def add_ports(spec, ports):
    edges = spec.get("edge_views", {})
    names = set()
    for kind in ("edge_views", "angle_views", "torsion_views"):
        if kind not in spec:
            continue
        group = spec[kind]
        _require(isinstance(group, dict) and group and edges, f"{kind} requires named edge_views")
        for name, config in group.items():
            _require(
                _name(name) and name not in names and isinstance(config, dict),
                f"{kind} needs distinct names and mapping values",
            )
            names.add(name)
            inputs = {}
            if kind == "edge_views":
                _require(
                    set(config) - {"limit", "limit_mode", "mirror", "reverse", "radial"} == {"cutoff"}
                    and ("limit" not in config or (type(config["limit"]) is int and config["limit"] > 0))
                    and _positive(config["cutoff"]) and config["cutoff"] <= spec["cutoff"]
                    and all(type(config.get(flag, False)) is bool for flag in ("mirror", "reverse"))
                    and not (config.get("mirror") and config.get("reverse")),
                    "edge_views needs an in-range cutoff, optional positive limit and either mirror or reverse",
                )
                _require(
                    "limit_mode" not in config or (
                        "limit" in config and config["limit_mode"] in ("strict", "include_ties", "symmetric")
                    ),
                    "edge_views limit_mode needs a limit and one of strict, include_ties or symmetric",
                )
                basis = config.get("radial", "rbf")
                _require(
                    _name(basis) and (basis == "rbf" or any(r["name"] == basis for r in spec.get("radial_inputs", ())))
                    and ports[basis].domain == "edge",
                    "edge_views radial must reference a pre-Core edge basis",
                )
                domain = _domain(name)
                inputs["rbf"] = Port(domain, "0e", ports[basis].width)
                inputs["sender"] = inputs["receiver"] = Port(domain, "rows:node", 1)
                if not config.get("mirror", False):
                    # Only a literal subset has a source row for every edge.
                    inputs["rows"] = Port(domain, "rows:edge", 1)
                if config.get("mirror") or config.get("reverse"):
                    inputs["reverse"] = Port(domain, "rows:" + domain, 1)
            else:
                angle = kind == "angle_views"
                refs = ("source", "target") if angle else ("edge", "bridge")
                _require(
                    set(config) - ({"images"} if angle else {"images", "basis"}) == {"degrees", *refs}
                    and type(config.get("images", True)) is bool
                    and config.get("basis", "legendre") in ("legendre", "spherical_harmonics")
                    and type(config["degrees"]) is int and config["degrees"] > 0
                    and all(_name(config[k]) and config[k] in edges for k in refs),
                    f"{kind} needs declared edge sets and positive degrees",
                )
                domain = ("angles:" if angle else "torsions:") + name
                degree = config["degrees"]
                inputs["angular"] = Port(domain, "0e", degree if angle else degree**2)
                for end in ("source", "target"):
                    inputs[end] = Port(domain, "rows:" + _domain(config[end if angle else "edge"]), 1)
                if not angle:
                    inputs["center"] = Port(domain, "rows:" + _domain(config["bridge"]), 1)
                    inputs["zonal"] = Port(domain, "0e", degree)
            for suffix, port in inputs.items():
                key = f"{name}_{suffix}"
                _require(key not in ports, f"duplicate edge view field {key}")
                ports[key] = port


def _graph(ctx, ids, mirror):
    i, j = ctx.receiver[ids], ctx.sender[ids]
    vec = ctx.vec[ids]
    if mirror:
        # The second half mirrors the canonical half, including the offset.
        i, j = torch.cat((i, j)), torch.cat((j, i))
        vec = torch.cat((vec, -vec))
    return GraphContext(i, j, ctx.num_nodes, vec=vec)


@dataclass(frozen=True)
class Views:
    edges: tuple
    angles: tuple
    torsions: tuple

    @classmethod
    def from_spec(cls, spec):
        return cls(
            tuple((k, e["cutoff"], e.get("limit"), e.get("mirror", False), e.get("radial", "rbf"),
                   e.get("reverse", False), e.get("limit_mode", "strict"))
                  for k, e in spec["edge_views"].items()),
            tuple((k, a["target"], a["source"], a["degrees"], a.get("images", True))
                  for k, a in spec.get("angle_views", {}).items()),
            tuple((k, t["edge"], t["bridge"], t["degrees"], t.get("images", True), t.get("basis", "legendre"))
                  for k, t in spec.get("torsion_views", {}).items()),
        )

    @property
    def force_cache_key(self):
        return ("recipe_views", self.edges, self.angles, self.torsions)

    def prepare(self, ctx):
        return ctx.cached(self.force_cache_key, lambda: self._indices(ctx))

    def _indices(self, ctx):
        from ...gemnet.geometry import canonical_edge_indices, mixed_triplet_indices

        selection, graphs = {}, {}
        for name, cutoff, limit, mirror, _, match, mode in self.edges:
            if match and mode == "symmetric":
                ids, reverse = ctx.closest_with_reverse(cutoff, limit)
            else:
                ids = ctx.closest_indices(cutoff, limit, mode=mode) if limit else ctx.edge_indices(cutoff, strict=True)
                reverse = None
            if mirror:
                canonical = canonical_edge_indices(ctx.receiver[ids], ctx.sender[ids], ctx.vec[ids])
                ids = ids[canonical]
                rows = torch.arange(ids.shape[0], device=ids.device)
                reverse = torch.cat((rows + ids.shape[0], rows))
            graphs[name] = _graph(ctx, ids, mirror)
            selection[name] = ids, graphs[name].reverse_edge() if match and reverse is None else reverse
        pairs = {}
        for k, t, s, _, images in self.angles:
            if images:
                pairs[k] = mixed_triplet_indices(graphs[t], graphs[s])
            elif t == s:
                pairs[k] = graphs[t].triplets("receiver", exclude_same_sender=True)
            else:
                left, right = graphs[t].cross_pairs(graphs[s])
                keep = graphs[t].sender[left] != graphs[s].sender[right]
                pairs[k] = left[keep], right[keep]
        quads = {k: quadruplet_indices(graphs[e], graphs[b], images=images) for k, e, b, _, images, _ in self.torsions}
        return selection, pairs, quads

    def publish(self, ctx):
        from ...gemnet.basis import legendre_outer, real_spherical_harmonics, y_lm0
        from ...gemnet.geometry import mixed_graph_triplets

        selection, pairs, quads = self.prepare(ctx)
        graphs = {}
        for name, _, _, mirror, basis, _, _ in self.edges:
            ids, reverse = selection[name]
            graph = graphs[name] = _graph(ctx, ids, mirror)
            root = ctx.rbf if basis == "rbf" else ctx.cache["recipe_input", basis]
            if root.ndim != 2 or root.shape[0] != ctx.num_edges:
                raise ValueError(f"edge view {name} needs one radial row per input edge")
            radial = root.index_select(0, ids)
            if reverse is not None:
                ctx.cache["recipe_input", name + "_reverse"] = reverse
            if mirror:
                radial = torch.cat((radial, radial))
            else:
                ctx.cache["recipe_input", name + "_rows"] = ids
            ctx.cache["recipe_input", name + "_rbf"] = radial
            ctx.cache["recipe_input", name + "_receiver"] = graph.receiver
            ctx.cache["recipe_input", name + "_sender"] = graph.sender
        for name, target, source, degree, _ in self.angles:
            triplet = mixed_graph_triplets(graphs[target], graphs[source], pairs[name])
            ctx.cache["recipe_input", name + "_target"] = triplet.idx_edge
            ctx.cache["recipe_input", name + "_source"] = triplet.idx_other
            ctx.cache["recipe_input", name + "_angular"] = y_lm0(triplet.angle, degree)
        for name, edge, bridge, degree, _, basis in self.torsions:
            quad = dihedral_geometry(graphs[edge], graphs[bridge], quads[name])
            ctx.cache["recipe_input", name + "_target"] = quad.edge_ca
            ctx.cache["recipe_input", name + "_source"] = quad.edge_db
            ctx.cache["recipe_input", name + "_center"] = quad.int_local
            ctx.cache["recipe_input", name + "_zonal"] = y_lm0(quad.angle_abd, degree)
            angular = real_spherical_harmonics if basis == "spherical_harmonics" else legendre_outer
            ctx.cache["recipe_input", name + "_angular"] = angular(quad.angle_cab, quad.dihedral, degree)
