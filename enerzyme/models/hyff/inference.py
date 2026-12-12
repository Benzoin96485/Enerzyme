"""CUDA Graph replay of the standard HyFF stack on a fixed candidate list."""

import torch

from .. import layers
from ..mp.nn.element_experts import element_groups


class FixedGraph:
    """Capture one frozen Cartesian system for repeated energy and force calls.

    The caller provides *all* candidate pairs for the trajectory segment.
    The smooth switches are recomputed on every replay. Rebuild the graph
    when the neighbor list, offsets, species, charge, spin or weights change.
    Each layer uses a buffer of ``skin`` angstroms. Beyond half that
    displacement from the original positions, use the normal dynamic path
    on the caller's fixed candidate list. Outputs may be retained across steps.
    """

    def __init__(self, model, batch, skin=0.4):
        pre = (layers.DistanceLayer, layers.RangeSeparationLayer, layers.AtomicStateEmbeddingLayer)
        post = (layers.NormalizedEnergyReadout, layers.EnergyReduceLayer, layers.ForceLayer)
        if (
            model.training
            or getattr(model, "architecture", None) != "hyff"
            or not hasattr(model.embed, "lookup")
            or tuple(map(type, model.pre_sequence)) != pre
            or tuple(map(type, model.post_sequence)) != post
        ):
            raise ValueError("FixedGraph requires the default Cartesian HyFF stack in eval mode")
        if not batch["Ra"].is_cuda:
            raise ValueError("FixedGraph requires CUDA positions")
        if not 0 < skin < float("inf"):
            raise ValueError("skin must be finite and positive")
        self.skin = skin
        self.model = model
        self.positions = batch["Ra"].detach().clone().requires_grad_()
        with torch.cuda.device(self.positions.device), torch.enable_grad():
            self._capture(batch)

    def _capture(self, batch):
        model = self.model
        with torch.no_grad():
            z = batch["Za"].long().clone()
            batch_seg = batch.get("batch_seg")
            if batch_seg is not None and batch_seg.any():
                raise ValueError("FixedGraph expects a single system")
            fixed = dict(Za=z, batch_seg=torch.zeros_like(z), N=[len(z)], Q=batch.get("Q"), S=batch.get("S"))
            self.inputs = model.pre_sequence[-1](fixed)
            self.inputs["_element_groups"] = element_groups(model.embed.lookup.index_select(0, z))
            self.i, self.j = batch["idx_i"].long().clone(), batch["idx_j"].long().clone()
            offsets = batch.get("offsets")
            self.offsets = None if offsets is None else offsets.detach().clone()
            self.reference = self.positions.detach().clone()
            dist = model.calculate_distance.get_output(self.reference, self.i, self.j, self.offsets)["Dij"]
            self.inputs["_layer_indices"] = {
                r: torch.where(dist < r + self.skin)[0] for r in set(model.layer_cutoffs)
            }
            self.fallback = dict(fixed, idx_i=self.i, idx_j=self.j, offsets=self.offsets)
            for field in ("Q", "S"):
                if self.fallback[field] is not None:
                    self.fallback[field] = self.fallback[field].clone()

        def step():
            geom = model.calculate_distance.get_output(self.positions, self.i, self.j, self.offsets)
            features = model.get_output(
                **self.inputs, idx_i_sr=self.i, idx_j_sr=self.j, vij_sr=geom["vij"], Dij_sr=geom["Dij"]
            )
            result = model.post_sequence(dict(**self.inputs, **features, Ra=self.positions))
            return result["E"].detach(), result["Fa"].detach()

        stream = torch.cuda.Stream(device=self.positions.device)
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.energy, self.forces = step()

    def __call__(self, positions):
        if (
            positions.shape != self.positions.shape
            or positions.device != self.positions.device
            or positions.dtype != self.positions.dtype
        ):
            raise ValueError("Expected the captured position shape, device and dtype")
        with torch.no_grad(), torch.cuda.device(self.positions.device):
            if (positions - self.reference).square().sum(-1).amax() >= (0.5 * self.skin) ** 2:
                with torch.enable_grad():
                    result = self.model(dict(self.fallback, Ra=positions.detach().requires_grad_()))
                return result["E"].detach(), result["Fa"].detach()
            self.positions.copy_(positions)
            self.graph.replay()
            return self.energy.clone(), self.forces.clone()
