"""Tunable Unbound Clouds for Interatomic Potentials (Polat et al., 2026).

Adapted from github.com/KurbanIntelligenceLab/TUCIP at 2a088b80 (MIT).
"""

import torch

from ..layers.gradient import ForceLayer
from ..mp.core import ComposableCore
from ..mp.graph import GraphRequires
from .embedding import CloudEmbed, CloudLiftLayer
from .interaction import CloudBlock
from .options import CloudOptions
from .readout import CloudReadout, molecular_pairs


DEFAULT_BUILD_PARAMS = {
    "dim_embedding": 196,
    "num_rbf": 32,
    "cutoff_sr": 5.5,
    "max_Za": 99,
}
DEFAULT_LAYER_PARAMS = [{"name": "Core"}, {"name": "EnergyReduce"}, {"name": "Force"}]


def _stack(core, layers):
    index = layers.index(core)
    for layer in layers[:index]:
        core.pre_sequence.insert(-1, layer)
    for layer in layers[index + 1 :]:
        if not (isinstance(layer, ForceLayer) and core.head.direct_forces):
            core.post_sequence.append(layer)


class CloudCore(ComposableCore):
    def _freeze_rows(self, *, triton, compact):
        from ..mp.recipe.bind import stage_programs
        from ..mp.recipe.clouds import support_mismatch
        from .inference import _LiveInteraction

        param = next(self.parameters())
        if (getattr(self, "_precision_steps", (0, 0)) != (0, 0)
                or param.dtype not in (torch.float32, torch.float64)
                or (triton and (not param.is_cuda or param.dtype != torch.float32))
                or any(p.device != param.device or p.dtype != param.dtype for p in self.parameters())):
            raise ValueError("use uniform FP32 or FP64 tensors, FP32 CUDA for Triton")
        mismatch = support_mismatch(self, self.recipe_spec, compact=compact)
        if mismatch:
            raise ValueError(f"Unverified cloud support at {mismatch}")
        self._compact_rows = compact
        programs = stage_programs(self.block_recipe)
        for block, program in zip(self.blocks, programs.values(), strict=True):
            block._live_rows = _LiveInteraction(block, program, triton, compact).eval()

    def prepare_internal_topology(self, inputs, *, skin=None):
        """Choose discrete indices outside torch.func.vjp. Never cache live geometry."""
        if len(self.pre_sequence) != 1:
            return None
        lift = self.pre_sequence[-1]
        fields = {k: inputs.get(lift._name_mapping[k]) for k in lift.fields}
        atom, graph, group, centers = lift.topology(fields, skin=skin)
        roles = self.head.roles
        lr = None
        if self.head.long_range and skin is None:
            lr = tuple(
                molecular_pairs(group, roles if self.head.exclude_intra_atom_lr else 1)
            )
        core = ()
        if self.head.covalent_core:
            pairs = molecular_pairs(group[::roles])
            if skin is None:
                core = tuple(pairs)
            else:
                # The atomic species in a snapshot are fixed. Stream tiles and
                # retain only pairs that could enter repulsive support.
                rc = self.head.rcov_table[fields["Za"].long().reshape(-1)]
                pos = fields["Ra"]
                nearby = []
                for i, j in pairs:
                    radius = self.head.core_alpha_sr * (rc[i] + rc[j])
                    keep = (pos[i] - pos[j]).square().sum(-1) < (radius + skin).square()
                    nearby.append((i[keep], j[keep]))
                core = tuple(nearby)
        topology = (atom, graph, lr, core)
        return topology if skin is None else (topology, centers)

    def context(self, inputs):
        if hasattr(self, "_compact_rows"):
            from ..mp.recipe.clouds import support_mismatch

            if support_mismatch(self, self.recipe_spec, compact=self._compact_rows):
                raise ValueError("rebuild the snapshot after changing cloud support")
        if inputs.get("cloud_lift") is None:
            # Bare get_output and calibration probes can bypass the layer stack.
            inputs = self.pre_sequence[-1](inputs)
        return self.embed.context(inputs)

    def load_tucip_state_dict(self, weights):
        """Import a bare upstream TUCIP state dict, including normalization buffers."""

        def key(name):
            if name.startswith("blocks."):
                return name
            if name.startswith(("initializer.", "edge_init_rbf.")):
                return f"pre_sequence.{len(self.pre_sequence)-1}." + name
            if name.startswith("edge_init."):
                return "embed." + name
            return "head." + name

        return self.load_state_dict(
            {key(k): v for k, v in weights.items()}, strict=True
        )


def build_clouds(options, schedule=None):
    count = options.num_layers if schedule is None else len(set(schedule))
    lift = CloudLiftLayer(options)
    # CPU Inductor in PyTorch 2.13 can change the coordinate VJP even
    # when the energy matches eager, including in evaluation mode.
    cpu_backends = {
        ("cpu", dtype): "aot_eager" for dtype in (torch.float32, torch.float64)
    }
    core = CloudCore(
        CloudEmbed(options),
        [CloudBlock(**options.for_component(CloudBlock)) for _ in range(count)],
        CloudReadout(**options.for_component(CloudReadout)),
        GraphRequires(edge_set="internal"),
        builder=_stack,
        schedule=schedule,
        node_field="Ra",
        architecture="tucip",
        dim_embedding=options.hidden_dim,
        num_rbf=options.num_radial,
        cutoff_sr=options.r_max,
        options=options,
        is_parity=True,
        _force_training_backends=cpu_backends,
        _joint_cpu_force_inference=True,
        _force_inference_backends=cpu_backends.copy(),
        _temporary_inputs=("cloud_lift", "cloud_window"),
    )
    core.pre_sequence.append(lift)
    return core


def tucip(dim_embedding=196, num_rbf=32, cutoff_sr=5.5, max_Za=99, **params):
    """The Core.params keys follow upstream TUCIP. max_Za is inclusive."""
    params.setdefault("hidden_dim", dim_embedding)
    params.setdefault("num_radial", num_rbf)
    params.setdefault("r_max", cutoff_sr)
    params.setdefault("max_z", max_Za + 1)
    return build_clouds(CloudOptions(**params))
