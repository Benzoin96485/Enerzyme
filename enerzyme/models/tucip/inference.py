"""Frozen cloud interactions with changing or captured pair domains."""

import copy
from contextlib import ExitStack

import torch

from ..layers import EnergyReduceLayer, ForceLayer
from ..mp.replay import EnergyForceReplay
from ..mp.nn.guards import can_inline
from ..mp.ops.sites import split_support
from . import CloudCore, CloudLiftLayer


def _lower(block, program, pairs=None, *, triton):
    from ..mp.recipe.clouds import lower_clouds
    from .kernels import CloudLowering

    if not hasattr(block, "fn") or block.fn.code != lower_clouds(program).code:
        raise ValueError("TUCIP kernels require a live, unmodified recipe graph")
    return lower_clouds(program, fixed=CloudLowering(block, pairs, triton=triton))


def _on_pairs(fn, block, subset, x, v, q, mu, sigma, w, b, mu0, movable, r0, *, rows=None):
    # The subset is the entire domain inside the lowered block. Restore both
    # edge memories once, keeping their input derivatives across dormant steps.
    a, c = w, b
    if subset.active is not None:
        a, c, r0 = (t.index_select(0, subset.active) for t in (w, b, r0))
    args = (x, v, q, mu, sigma, a, c, subset._replace(active=None), mu0, movable, r0)
    if rows is not None:
        out = fn(rows, block, *args)
    else:
        out = block.eager(*args) if fn is None else fn(block, *args)
    return (*out[:5], subset.restore(w, out[5]), subset.restore(b, out[6]))


class _LiveInteraction(torch.nn.Module):
    """Reuse frozen projections and scalar coefficients across fresh pair lists."""

    def __init__(self, block, program, triton, compact):
        super().__init__()
        pairs = [op for op in program.ops if op.kind == "cloud_pairs"]
        if len(pairs) != 1 or (compact and (pairs[0].literal is not True or block.dropout)):
            raise ValueError("missing a common pair domain or a C3 support rule")
        self.triton = triton
        self.compact = compact
        self.fn = _lower(block, program, triton=triton)

    def forward(self, block, ctx, x, v, q, mu, sigma, w, b, graph, mu0, movable, r0):
        from ..mp.recipe.fixed import _runtime_rows

        if graph.active is not None:
            raise ValueError("expected unfiltered cloud candidates")
        if self.compact:
            with torch.no_grad():
                d2 = graph.displacement(mu).square().sum(-1)
                subset = graph.subset(torch.where(d2 < (block.r_max + 1e-4)**2)[0])
            rows = _runtime_rows(block, ctx, subset=subset, triton=self.triton)
        else:
            subset = graph
            rows = _runtime_rows(block, ctx, triton=self.triton)
        if not subset.i.numel():
            return block.fn(block, x, v, q, mu, sigma, w, b, graph, mu0, movable, r0)
        return _on_pairs(self.fn, block, subset, x, v, q, mu, sigma, w, b, mu0, movable, r0, rows=rows)


class _FixedInteraction(torch.nn.Module):
    """Keep one compact graph per shared block and restore dormant edge memory."""

    def __init__(self, block, graph, trajectory, expired, margin, program):
        super().__init__()
        self.cutoff = block.r_max + 1e-4
        self.expired = expired
        self.omitted = None
        self.subset = graph
        if margin is not None:
            self.subset, self.omitted = split_support(
                graph, trajectory, self.cutoff + margin
            )
        if program is not None and self.subset.i.numel():
            self.fn = _lower(block, program, self.subset, triton=True)
        else:
            self.fn = getattr(block, "fn", None)

    @property
    def graph(self):
        return self.subset._replace(active=None)

    def forward(self, block, x, v, q, mu, sigma, w, b, graph, mu0, movable, r0):
        rows = self.subset.active
        if rows is not None:
            with torch.no_grad():
                d2 = self.omitted.displacement(mu).square().sum(-1)
                self.expired.logical_or_((d2 < self.cutoff**2).any())
        return _on_pairs(self.fn, block, self.subset, x, v, q, mu, sigma, w, b, mu0, movable, r0)


class MolecularReplay(EnergyForceReplay):
    """Snapshot one nonperiodic molecule. Refresh the graph eagerly outside the skin.

    Only integer topology is frozen. All radial features, centers and covariances
    are computed at the supplied positions on every call. Recreate this object
    to change species, model weights or the reference for the skin.
    """

    def __init__(self, model, batch, skin=0.4, *, pair_skin=None, kernels=False):
        if (
            not isinstance(model, CloudCore)
            or model.training
            or tuple(map(type, model.pre_sequence)) != (CloudLiftLayer,)
            or tuple(map(type, model.post_sequence)) != (EnergyReduceLayer, ForceLayer)
        ):
            raise ValueError(
                "MolecularReplay requires a conservative TUCIP stack in eval mode"
            )
        if pair_skin is not None and not 0 <= pair_skin < float("inf"):
            raise ValueError("pair_skin must be finite and nonnegative")
        if (kernels or pair_skin is not None) and any(
            not can_inline(m) for m in model.blocks.modules()
        ):
            raise ValueError("Replay specialization requires uninstrumented blocks")
        from ..mp.recipe.clouds import support_mismatch

        if mismatch := support_mismatch(model, getattr(model, "recipe_spec", None), compact=pair_skin is not None):
            raise ValueError(f"Unverified cloud support at {mismatch}")
        pos = batch["Ra"]
        if pos.dtype not in (torch.float32, torch.float64) or not pos.is_cuda:
            raise ValueError("expected float32 or float64 CUDA positions")
        seg, counts = batch.get("batch_seg"), batch.get("N")
        if (
            pos.ndim != 2
            or pos.shape[1] != 3
            or not len(pos)
            or batch["Za"].numel() != len(pos)
            or (seg is not None and (seg.numel() != len(pos) or seg.any()))
            or (
                counts is not None
                and torch.as_tensor(counts).reshape(-1).tolist() != [len(pos)]
            )
        ):
            raise ValueError("MolecularReplay expects one nonempty molecule")
        model.pre_sequence[0]._validate(batch)
        if kernels:
            if (
                pos.dtype != torch.float32
                or torch.is_autocast_enabled("cuda")
                or any(
                    p.dtype != torch.float32 or p.device != pos.device
                    for p in model.parameters()
                )
            ):
                raise ValueError(
                    "TUCIP kernels require FP32 CUDA inference without autocast"
                )
        super().__init__(pos, skin=skin)
        self.model = copy.deepcopy(model).requires_grad_(False)
        if kernels and not hasattr(self.model, "block_recipe"):
            # Bind only the snapshot. The user's native blocks stay untouched.
            from ..mp.recipe.clouds import bind
            from .interaction import CloudBlock

            if any(
                type(b) is not CloudBlock or hasattr(b, "fn") for b in self.model.blocks
            ):
                raise ValueError("Expected standard native cloud blocks")
            bind(self.model)
        # A calibrated policy can select dynamic edge compaction. A captured
        # graph must retain its full, fixed candidate set between replays.
        self.model.layer_plan = None
        z = batch["Za"].detach().clone()
        self.fixed = dict(Za=z, batch_seg=torch.zeros_like(z), N=[len(pos)])
        self.topology, self.centers = self.model.prepare_internal_topology(
            dict(self.fixed, Ra=self.reference), skin=skin
        )
        self.expired = pos.new_zeros((), dtype=torch.bool)
        self.plans = []
        with ExitStack() as stack:
            if kernels or pair_skin is not None:
                from ..mp.recipe.bind import stage_programs

                history = self._trajectory() if pair_skin is not None else {}
                programs = (
                    list(stage_programs(self.model.block_recipe).values())
                    if kernels
                    else None
                )
                # A frozen interaction packs FP32 projections and radial
                # coefficients. Keep the ordinary graph for every block
                # used in a wide interval, including its tied occurrences.
                first, last = getattr(self.model, "_precision_steps", (0, 0))
                wide = set(self.model.schedule[max(0, first - 1) : last])
                for index, block in enumerate(self.model.blocks):
                    plan = _FixedInteraction(
                        block,
                        self.topology[1],
                        history.get(index),
                        self.expired,
                        pair_skin,
                        programs[index] if kernels and index not in wide else None,
                    )
                    self.plans.append(plan)
                    if hasattr(block, "fn"):
                        stack.callback(setattr, block, "fn", block.fn)
                    else:
                        stack.callback(delattr, block, "fn")
                    block.fn = plan
            self._record(self._step)

    @torch.no_grad()
    def _trajectory(self):
        fields = self.model.pre_sequence[0]._forward(
            dict(self.fixed, Ra=self.reference),
            extra_inputs={"_prepared_topology": self.topology},
        )
        ctx = self.model.context(fields)
        state = self.model.embed(fields, ctx)
        history = {}
        for step, index in enumerate(self.model.schedule):
            history.setdefault(index, []).append(state.equi[2])
            if step + 1 < len(self.model.schedule):
                state = self.model.blocks[index](state, ctx)
        return history

    def _step(self):
        extra = {"_prepared_topology": self.topology}
        fields = self.model.pre_sequence[0]._forward(
            dict(self.fixed, Ra=self.positions), extra_inputs=extra
        )
        # mu0 contains every nucleus too. Any missing atom neighbor makes
        # an anchor fail this check, even if the valence drift looks small.
        centers = fields["cloud_lift"][3]
        self.expired.copy_(
            (centers.detach() - self.centers).square().sum(-1).amax()
            >= (self.skin / 2) ** 2
        )
        fields = self.model._forward(fields, extra_inputs=extra)
        return self.model.post_sequence(fields)

    def _evaluate(self, positions):
        self._replay(positions)
        if self.expired:
            with torch.enable_grad():
                out = self.model(
                    dict(self.fixed, Ra=positions.detach().requires_grad_())
                )
            return out["E"].detach(), out["Fa"].detach()
        return self._outputs()
