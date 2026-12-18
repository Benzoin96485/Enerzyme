"""Fixed-shape CUDA Graph execution of moving cloud potentials."""

import copy
from contextlib import ExitStack

import torch

from ..layers import EnergyReduceLayer, ForceLayer
from ..mp.replay import EnergyForceReplay
from ..mp.nn.guards import can_inline
from ..mp.ops.sites import split_support
from . import CloudCore, CloudLiftLayer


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
        # The compact graph is the entire domain inside the block. Restore
        # only once at its outer boundary, using the original row indices.
        self.graph = self.subset._replace(active=None)
        if program is not None and self.graph.i.numel():
            from ..mp.recipe.clouds import lower_clouds
            from .kernels import CloudLowering

            if not hasattr(block, "fn") or block.fn.code != lower_clouds(program).code:
                raise ValueError(
                    "TUCIP kernels require a live, unmodified recipe graph"
                )
            self.fn = lower_clouds(
                program, fixed=CloudLowering(block, self.graph, triton=True)
            )
        else:
            self.fn = getattr(block, "fn", None)

    def forward(self, block, x, v, q, mu, sigma, w, b, graph, mu0, movable, r0):
        rows = self.subset.active
        if rows is not None:
            with torch.no_grad():
                d2 = self.omitted.displacement(mu).square().sum(-1)
                self.expired.logical_or_((d2 < self.cutoff**2).any())
            we, be, r0 = (t.index_select(0, rows) for t in (w, b, r0))
        else:
            we, be = w, b
        args = (x, v, q, mu, sigma, we, be, self.graph, mu0, movable, r0)
        out = block.eager(*args) if self.fn is None else self.fn(block, *args)
        return (
            *out[:5],
            self.subset.restore(w, out[5]),
            self.subset.restore(b, out[6]),
        )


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
