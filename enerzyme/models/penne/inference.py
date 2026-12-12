"""CUDA Graph replay for a frozen, isolated virtual-site force field."""

import copy
import math

import torch

from .. import layers


class MolecularReplay:
    """Capture one isolated molecule for repeated energy/force evaluations.

    A buffered radius graph is built at capture time. Coordinates are the
    only changing input. The evaluator owns a snapshot of the weights,
    species and charges. Recreate it after changing any of those. If the skin
    expires, compute a fresh molecular graph. If a short captured SCF fails,
    retry using the full eager iteration budget.
    """

    def __init__(self, model, batch, skin=0.5, scf_steps=4):
        pre = (layers.DistanceLayer, layers.RangeSeparationLayer, layers.RandomAtomEmbedding,
               layers.VirtualSiteEmbeddingLayer)
        post = (layers.VirtualSiteReadoutLayer, layers.DrudeEnergyLayer,
                layers.SoftenedDispersionEnergyLayer, layers.EnergyReduceLayer, layers.ForceLayer)
        if (model.training or getattr(model, "architecture", None) != "penne"
                or tuple(map(type, model.pre_sequence)) != pre or tuple(map(type, model.post_sequence)) != post):
            raise ValueError("MolecularReplay requires the default PENNe stack in eval mode")
        pos = batch["Ra"]
        if not pos.is_cuda or pos.dtype not in (torch.float32, torch.float64):
            raise ValueError("MolecularReplay needs float32 or float64 CUDA positions")
        if ((batch.get("cell") is not None and batch.get("pbc") is None)
                or any(batch.get(k) is not None and batch[k].any() for k in ("pbc", "batch_seg", "offsets"))):
            raise ValueError("MolecularReplay expects one isolated structure")
        if not 0 < skin < math.inf or scf_steps < 1:
            raise ValueError("Positive skin and scf_steps required")
        self.model = copy.deepcopy(model).requires_grad_(False)
        self.skin = skin
        self.reference = pos.detach().clone()
        self.positions = self.reference.clone().requires_grad_()
        self.fixed = {k: batch[k].detach().clone() for k in ("Za", "Q", "Q_init_a") if batch.get(k) is not None}
        self.fixed.update(batch_seg=torch.zeros_like(self.fixed["Za"]), N=[len(pos)])
        from ...tasks.md_pairs import MolecularNeighborList
        self.neighbors = MolecularNeighborList(model.cutoff_sr, skin)
        self.i, self.j = self.neighbors(self.reference)
        with torch.cuda.device(pos.device), torch.enable_grad():
            self._capture(scf_steps)

    def _capture(self, steps):
        model = self.model
        layers = model.pre_sequence
        features = layers[3](layers[2](self.fixed))
        z = self.fixed["Za"]
        dist = (self.reference[self.i] - self.reference[self.j]).norm(dim=-1)
        groups = {}
        for block in model.blocks:
            indices = (dist < block.cutoff + self.skin).nonzero().flatten()
            mask = z[self.i[indices]] == 1
            routes = (mask.nonzero().flatten(), (~mask).nonzero().flatten()) if block.routed else mask
            groups[block.cutoff] = indices, routes
        self.done = z.new_ones((), dtype=torch.bool)
        drude = model.post_sequence[1]
        original = drude.scf_steps
        drude.replay_converged = self.done
        drude.scf_steps = min(steps, original)

        def step():
            geom = model.calculate_distance.get_output(self.positions, self.i, self.j)
            latents = model.get_output(**features, idx_i_sr=self.i, idx_j_sr=self.j, _site_edges=groups,
                                        vij_sr=geom["vij"], Dij_sr=geom["Dij"])
            out = model.post_sequence(dict(**features, **latents, Ra=self.positions))
            return out["E"].detach(), out["Fa"].detach()

        stream = torch.cuda.Stream(device=z.device)
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        # Retain all static graph inputs for the lifetime of the recording.
        self._buffers = features, groups
        with torch.cuda.graph(self.graph, stream=stream):
            self.energy, self.forces = step()
        drude.scf_steps = original
        drude.replay_converged = None

    def __call__(self, positions):
        if (positions.shape != self.positions.shape or positions.dtype != self.positions.dtype
                or positions.device != self.positions.device):
            raise ValueError("Expected the captured position shape, device and dtype")
        with torch.cuda.device(positions.device), torch.no_grad():
            moved = (positions - self.reference).square().sum(-1).amax() >= (0.5 * self.skin)**2
            self.positions.copy_(positions)
            self.graph.replay()
            if self.done & ~moved:
                return self.energy.clone(), self.forces.clone()
            i, j = self.i, self.j
            if moved:
                i, j = self.neighbors(positions)
            with torch.enable_grad():
                out = self.model(dict(**self.fixed, idx_i=i, idx_j=j, Ra=positions.detach().requires_grad_()))
            return out["E"].detach(), out["Fa"].detach()
