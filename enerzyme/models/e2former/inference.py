"""CUDA Graph replay for fixed E2Former-V3 candidate lists."""

import torch

from .. import layers
from ..mp.ops import batch_size_from_counts
from ..mp.replay import EnergyForceReplay


class FixedGraph(EnergyForceReplay):
    """Capture an eval stack for repeated energy and force calls.

    Supply a complete candidate list, including periodic images and a skin
    covering the intended trajectory segment. Rebuild on changes to that
    list, offsets, weights, composition, roles, charges or spins. All pairs
    stay in the graph, so a move across the physical cutoff needs no rebuild.
    Only positions may change between calls. Results own their storage.
    """

    def __init__(self, model, batch):
        pre = (layers.DistanceLayer, layers.RangeSeparationLayer, layers.GaussianRBFLayer,
               layers.RandomAtomEmbedding, layers.ChargeSpinEmbeddingLayer,
               layers.ChargeSpinEmbeddingLayer, layers.GatherAtomEmbedding)
        post = (layers.RoleReadout, layers.EnergyReduceLayer, layers.ForceLayer)
        if (model.training or getattr(model, "architecture", None) not in ("e2former_v3", "e2former_v3_flash")
                or tuple(map(type, model.pre_sequence)) != pre
                or tuple(map(type, model.post_sequence)) != post):
            raise ValueError("FixedGraph requires the default E2Former-V3 stack in eval mode")
        super().__init__(batch["Ra"])
        self.model = model
        with torch.cuda.device(self.positions.device), torch.enable_grad():
            self._capture(batch)

    def _capture(self, batch):
        model = self.model
        distance, ranges, basis = model.pre_sequence[:3]
        with torch.no_grad():
            static = {key: value.detach().clone() if torch.is_tensor(value) else value
                      for key, value in batch.items() if key in
                      ("Za", "idx_i", "idx_j", "offsets", "batch_seg", "N", "Q", "S", "hoh_o_mask")}
            # EnergyReduce would otherwise infer the batch size with a device
            # sync during capture for callers passing just Ra, Za and the pairs.
            if batch_size_from_counts(static.get("N")) is None:
                batch_seg = static.get("batch_seg")
                static["N"] = ([len(static["Za"])] if batch_seg is None
                               else torch.bincount(batch_seg).tolist())
            static = model.pre_sequence[3:](static)
            i, j = static["idx_i"].long(), static["idx_j"].long()
            roles = model.embed.topology(static, i, j)
            self.fixed = static, i, j, roles

        def step():
            geometry = distance.get_output(self.positions, i, j, static.get("offsets"))
            d = geometry["Dij"]
            # Keeping out-of-range candidates is exact for both attention
            # normalizations and Eq. 6 because their envelopes vanish.
            cutoff = ranges.cutoff_fn(d, ranges.cutoff_sr, ranges.cuton)
            features = model.get_output(
                atom_embedding=static["atom_embedding"], _role_topology=roles,
                idx_i_sr=i, idx_j_sr=j, vij_sr=geometry["vij"], cutoff_values_sr=cutoff,
                rbf=basis.get_rbf(d, cutoff),
            )
            return model.post_sequence(dict(**static, **features, Ra=self.positions))

        self._record(step)
