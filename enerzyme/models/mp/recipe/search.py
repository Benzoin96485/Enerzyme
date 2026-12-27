"""Bounded enumeration of legal, distinct recipe graphs."""

from collections import deque
from dataclasses import dataclass, replace
from hashlib import sha256
import json

from ..fusion_cost import DEFAULT_MAX_VARIANTS, resolve_search_strategy, variant_limit
from .ir import Program, check_recipe
from .optimize import greedy
from .rules import matches


@dataclass(frozen=True)
class Alternative:
    blocks: dict[str, Program]
    sites: tuple[tuple[str, str], ...] = ()
    grouped: bool = False
    # A partial schedule can only be completed by the same family.
    split_family: tuple[str, ...] = ()
    reciprocal: bool = False

    def identity(self):
        # The input types, schedule and block order are fixed within one
        # search. Match the final graph, independent of the path to it.
        blocks = [(name, [vars(op) for op in p.ops], p.returns) for name, p in self.blocks.items()]
        layout = "reciprocal" if self.reciprocal else self.grouped
        return sha256(json.dumps((blocks, layout), sort_keys=True).encode()).hexdigest()

    def describe(self):
        return dict(
            graph_id=self.identity(),
            operations=[rule for _, rule in self.sites],
            sites=[f"{name}:{rule}" for name, rule in self.sites],
        )

    def successors(self, fuse_edges, projections, algebra, *, root=False):
        grouped = set()
        for name, p in self.blocks.items():
            for rule, edit in matches(p, fuse_edges, algebra=algebra):
                if self.split_family and rule.name not in self.split_family:
                    continue
                if edit.group_by_rule:
                    if rule not in grouped:
                        grouped.add(rule)
                        yield from self._group_sites(rule, fuse_edges, algebra, split=root)
                    continue
                site = (f"{name}.{edit.replacement.name}", rule.name)
                yield Alternative({**self.blocks, name: edit.apply(p)}, (*self.sites, site), self.grouped)
        if projections and not self.grouped and not self.split_family:
            yield self.group()

    def _group_sites(self, rule, fuse_edges, algebra, *, grouped=True, nodes_only=False, split=True):
        """Group compatible edits, recomputing liveness after each one."""
        blocks, sites = self.blocks.copy(), list(self.sites)
        changed = []
        domains = set()
        for name, program in self.blocks.items():
            while True:
                candidates = matches(program, fuse_edges, algebra=algebra)
                edit = next((
                    e for r, e in candidates if r is rule and e.group_by_rule == grouped
                    and (not nodes_only or program.ports[e.replacement.name].domain == "node")
                ), None)
                if edit is None:
                    break
                if rule.node_subset:
                    domains.add(program.ports[edit.replacement.name].domain)
                sites.append((f"{name}.{edit.replacement.name}", rule.name))
                program = edit.apply(program)
            if program is not self.blocks[name]:
                changed.append((name, len(sites)))
                blocks[name] = program
        yield Alternative(blocks, tuple(sites), self.grouped, self.split_family)
        # Rematch from the original graph so dependencies and liveness
        # remain correct. Execution separately proves the whole graph diff.
        if "node" in domains and len(domains) > 1:
            yield from self._group_sites(rule, fuse_edges, algebra, grouped=grouped, nodes_only=True)
        # A full contraction group can exceed the workspace limit even
        # when a substantial subset fits. Offer one prefix without growing
        # an exponential set of schedules or splitting a shared weight.
        # For competing contraction orders, probe prefixes on the plain
        # and greedy graphs only. Full groups still compose with every
        # unrelated optimization. A single-order family has no such cross product.
        family = rule.split_family if len(rule.split_family) > 1 else ()
        if family and not split:
            return
        if rule.split_family and len(changed) > 1 and not any(r in rule.split_family for _, r in self.sites):
            prefix = changed[:len(changed) // 2]
            partial = {**self.blocks, **{k: blocks[k] for k, _ in prefix}}
            yield Alternative(partial, tuple(sites[:prefix[-1][1]]), self.grouped, family)

    def group(self):
        return replace(self, grouped=True, sites=(*self.sites, ("rbf", "radial_projection")))


def _coverage(roots, default, fuse_edges, algebra):
    """Try one rule across all compatible sites before isolated edits.

    Prefer rules missing from the static plan, including any first enabled
    by that plan. Try each family once before revisiting it on another root.
    The matcher still checks every edit against the current live graph.
    """
    represented = {name for _, name in default.sites}
    first, repeated = {}, []
    for root in roots:
        families = dict.fromkeys(
            (rule, edit.group_by_rule)
            for program in root.blocks.values()
            for rule, edit in matches(program, fuse_edges, algebra=algebra)
        )
        for rule, grouped in families:
            choice = (root, rule, grouped)
            if rule.name in first:
                repeated.append(choice)
            else:
                first[rule.name] = choice

    for name in sorted(first, key=lambda name: name in represented):
        root, rule, grouped = first[name]
        yield from root._group_sites(rule, fuse_edges, algebra, grouped=grouped)
    if default.grouped:
        yield roots[0].group()
    for root, rule, grouped in repeated:
        yield from root._group_sites(rule, fuse_edges, algebra, grouped=grouped)
    if default.grouped:
        # A rule first enabled by the greedy rewrites can also run
        # without the radial projection. Try that group before exploring
        # products of independent schedules one site at a time.
        bare = replace(default, grouped=False, sites=default.sites[:-1])
        for root, rule, grouped in first.values():
            if root is default:
                yield from bare._group_sites(rule, fuse_edges, algebra, grouped=grouped, split=False)


def _endpoints(programs, fuse_edges, projections):
    reference = Alternative(programs)
    blocks, sites = {}, []
    for name, p in programs.items():
        blocks[name], steps = greedy(p, fuse_edges)
        sites.extend((f"{name}.{edit.replacement.name}", rule.name) for rule, edit in steps)
    default = Alternative(blocks, tuple(sites))
    if projections:
        default = default.group()
    return reference, default


def reciprocal_eligible(core, groups, fields):
    return (len(groups) == 1 and tuple(fields) == ("rbf",)
            and all(p.device.type == "cpu" for p in core.parameters()))


def enumerate_rewrites(programs, *, fuse_edges, projections, max_variants, algebra=False, search_strategy=None,
                       reciprocal=False):
    """Include the static plan first, then explore distinct legal alternatives.

    The cap excludes the untouched reference. Probe one extra *distinct* graph
    before marking a search incomplete. For algebraic search start from both
    endpoints so the budget covers changes on top of the static plan too.
    """
    max_variants = variant_limit(max_variants)
    strategy = resolve_search_strategy(search_strategy, algebra)
    reference, default = _endpoints(programs, fuse_edges, projections)
    roots = [reference]
    seen = {reference.identity()}
    emitted = seen.copy()
    candidates = []
    if default.sites:
        key = default.identity()
        candidates.append(default)
        emitted.add(key)
        if algebra:
            roots.append(default)
            seen.add(key)
    if algebra and projections and reciprocal:
        if len(candidates) == max_variants:
            return reference, candidates, True
        # Isolate this backend on the original blocks. It must not get
        # credit for edits to skipped paths or depend on any other rewrite.
        paired = replace(reference, grouped=True, reciprocal=True, sites=(("rbf", "reciprocal_projection"),))
        candidates.append(paired)
        emitted.add(paired.identity())
    if strategy == "coverage":
        for alt in _coverage(roots, default, fuse_edges, algebra):
            key = alt.identity()
            if key in emitted:
                continue
            if len(candidates) == max_variants:
                return reference, candidates, True
            emitted.add(key)
            candidates.append(alt)

    # A coordinated graph can be reached again through single edits. It
    # still needs expansion there to preserve all of its descendants.
    queue = deque(roots)
    while queue:
        parent = queue.popleft()
        for alt in parent.successors(fuse_edges, projections, algebra, root=any(parent is r for r in roots)):
            key = alt.identity()
            if key in seen:
                continue
            if key not in emitted:
                if len(candidates) == max_variants:
                    return reference, candidates, True
                candidates.append(alt)
            seen.add(key)
            queue.append(alt)
    return reference, candidates, False


def _projection_bindings(program, block, paths=None):
    """Expose only ordinary live matrix calls, excluding cached or adapted maps."""
    from torch import fx
    from .fixed import _linear_calls

    fn = getattr(block, "fn", None)
    if not isinstance(fn, fx.GraphModule):
        return program
    owner = block if paths is not None else fn
    live = {layer for group in _linear_calls(fn, owner).values() if len(group) > 1 for _, layer in group}
    if not live:
        return program
    affine = {}
    for op in program.ops:
        if op.kind not in ("linear", "linear_no_bias") or op.name.startswith("_"):
            continue
        source = program.ports[op.inputs[0]]
        if source.irrep != "0e" or source.coefficients is not None or source.domain not in ("node", "edge"):
            continue
        path = paths.get(op.name) if paths is not None else "op_" + op.name
        if not path:
            continue
        try:
            layer = owner.get_submodule(path)
        except AttributeError:
            continue
        if layer in live and (layer.bias is None) == (op.kind == "linear_no_bias"):
            affine[op.name] = (op.kind, path)
    return replace(program, affine_paths=affine)


def search_inputs(core):
    """Return the actual programs being timed, excluding native taps and readouts."""
    binding = getattr(core, "block_recipe", {})
    if "stages" in binding:
        from .bind import stage_programs

        programs = stage_programs(binding)
        if "clouds" in binding["template"]:
            from .clouds import support_mismatch

            if support_mismatch(core, binding["template"]):
                for name, p in programs.items():
                    ops = [replace(op, literal=False) if op.kind == "cloud_pairs" else op for op in p.ops]
                    programs[name] = replace(p, ops=ops)
        fuse_edges = getattr(core, "recipe_plan", {}).get("fuse_edges", True)
        return {**binding["template"], "schedule": list(programs)}, programs, fuse_edges
    if "interaction_ports" in binding:
        from .bind import interactions

        programs = interactions(binding, include_embedding=True)
        keys = list(programs)
        for name, block in zip(keys, core.blocks):
            programs[name] = _projection_bindings(programs[name], block, binding["bindings"][name])
        schedule = [keys[i] for i in binding["schedule"]]
        if "embedding_program" in binding:
            schedule.insert(0, binding["embedding_program"])
        return {**binding["template"], "schedule": schedule}, programs, True
    if "irreps_ports" in binding:
        from .bind_irreps import _extract

        spec = binding["template"]
        ports = binding["irreps_ports"]
        _, blocks = check_recipe(spec)
        programs = {name: _extract(block, *ports[name]) for name, block in blocks.items()}
        return spec, programs, True
    if not getattr(core, "recipe_plan", {}).get("optimize"):
        raise ValueError("expected a recipe built with optimize=True or a searchable bound program")
    _, programs = check_recipe(core.recipe_spec)
    for name, block in zip(programs, core.blocks):
        programs[name] = _projection_bindings(programs[name], block)
    return core.recipe_spec, programs, core.recipe_plan["fuse_edges"]


def explain_rewrites(core, *, max_variants=DEFAULT_MAX_VARIANTS, algebra=False, search_strategy=None, verify=False):
    """Inspect a built recipe without lowering, timing or installing alternatives."""
    from ..fusion import plan_layers

    _, programs, fuse_edges = search_inputs(core)
    layers = plan_layers(core)
    strategy = resolve_search_strategy(search_strategy, algebra)
    reference, candidates, truncated = enumerate_rewrites(
        programs,
        fuse_edges=fuse_edges,
        projections=bool(layers.projections) and not layers.boundary_projection,
        reciprocal=algebra and reciprocal_eligible(core, layers.projections, layers.projection_fields),
        max_variants=max_variants,
        algebra=algebra,
        search_strategy=strategy,
    )
    descriptions = [candidate.describe() for candidate in candidates]
    if verify:
        from .preservation import verify_alternatives

        proofs = verify_alternatives(reference, candidates, core=core, layers=layers)
        for description, proof in zip(descriptions, proofs, strict=True):
            description["preservation"] = proof
    return dict(
        strategy=strategy,
        reference=reference.describe(),
        candidates=descriptions,
        truncated=truncated,
    )
