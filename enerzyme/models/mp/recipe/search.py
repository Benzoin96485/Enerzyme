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

    def identity(self):
        # The input types, schedule and block order are fixed within one
        # search. Match the final graph, independent of the path to it.
        blocks = [(name, [vars(op) for op in p.ops], p.returns) for name, p in self.blocks.items()]
        return sha256(json.dumps((blocks, self.grouped), sort_keys=True).encode()).hexdigest()

    def describe(self):
        return dict(
            graph_id=self.identity(),
            operations=[rule for _, rule in self.sites],
            sites=[f"{name}:{rule}" for name, rule in self.sites],
        )

    def successors(self, fuse_edges, projections, algebra):
        grouped = set()
        for name, p in self.blocks.items():
            for rule, edit in matches(p, fuse_edges, algebra=algebra):
                if edit.group_by_rule:
                    if rule not in grouped:
                        grouped.add(rule)
                        yield from self._group_sites(rule, fuse_edges, algebra)
                    continue
                site = (f"{name}.{edit.replacement.name}", rule.name)
                yield Alternative({**self.blocks, name: edit.apply(p)}, (*self.sites, site), self.grouped)
        if projections and not self.grouped:
            yield self.group()

    def _group_sites(self, rule, fuse_edges, algebra, *, grouped=True):
        """Group compatible edits, recomputing liveness after each one."""
        blocks, sites = self.blocks.copy(), list(self.sites)
        changed = []
        for name, program in self.blocks.items():
            while True:
                candidates = matches(program, fuse_edges, algebra=algebra)
                edit = next((e for r, e in candidates if r is rule and e.group_by_rule == grouped), None)
                if edit is None:
                    break
                sites.append((f"{name}.{edit.replacement.name}", rule.name))
                program = edit.apply(program)
            if program is not self.blocks[name]:
                changed.append((name, len(sites)))
                blocks[name] = program
        yield Alternative(blocks, tuple(sites), self.grouped)
        # A full contraction group can exceed the workspace limit even
        # when a substantial subset fits. Offer one prefix without growing
        # an exponential set of schedules or splitting a shared weight.
        if rule.partial_group and len(changed) > 1 and not any(r == rule.name for _, r in self.sites):
            prefix = changed[:len(changed) // 2]
            partial = {**self.blocks, **{k: blocks[k] for k, _ in prefix}}
            yield Alternative(partial, tuple(sites[:prefix[-1][1]]), self.grouped)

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


def enumerate_rewrites(programs, *, fuse_edges, projections, max_variants, algebra=False, search_strategy=None):
    """Include the static plan first, then explore distinct legal alternatives.

    The cap excludes the untouched reference. Probe one extra *distinct* graph
    before marking a search incomplete. For algebraic search start from both
    endpoints so the budget covers changes on top of the static plan too.
    """
    max_variants = variant_limit(max_variants)
    strategy = resolve_search_strategy(search_strategy, algebra)
    reference = Alternative(programs)
    blocks, sites = {}, []
    for name, p in programs.items():
        blocks[name], steps = greedy(p, fuse_edges)
        sites.extend((f"{name}.{edit.replacement.name}", rule.name) for rule, edit in steps)
    default = Alternative(blocks, tuple(sites))
    if projections:
        default = default.group()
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
        for alt in queue.popleft().successors(fuse_edges, projections, algebra):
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


def search_inputs(core):
    """Return the actual programs being timed, excluding native taps and readouts."""
    binding = getattr(core, "block_recipe", {})
    if "stages" in binding:
        from .bind import stage_programs

        programs = stage_programs(binding)
        return {**binding["template"], "schedule": list(programs)}, programs, True
    if "interaction_ports" in binding:
        from .bind import interactions

        programs = interactions(binding, include_embedding=True)
        keys = list(programs)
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
    return core.recipe_spec, programs, core.recipe_plan["fuse_edges"]


def explain_rewrites(core, *, max_variants=DEFAULT_MAX_VARIANTS, algebra=False, search_strategy=None):
    """Inspect a built recipe without lowering, timing or installing alternatives."""
    from ..fusion import plan_layers

    _, programs, fuse_edges = search_inputs(core)
    layers = plan_layers(core)
    strategy = resolve_search_strategy(search_strategy, algebra)
    reference, candidates, truncated = enumerate_rewrites(
        programs,
        fuse_edges=fuse_edges,
        projections=bool(layers.projections) and not layers.boundary_projection,
        max_variants=max_variants,
        algebra=algebra,
        search_strategy=strategy,
    )
    return dict(
        strategy=strategy,
        reference=reference.describe(),
        candidates=[candidate.describe() for candidate in candidates],
        truncated=truncated,
    )
