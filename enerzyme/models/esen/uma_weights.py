"""Map the UMA-s-1.2.1 release onto an Enerzyme eSEN core for OMol MD."""
from collections import defaultdict
from hashlib import sha256
from importlib.util import find_spec
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ..mp.nn.linear_experts import LinearExperts
from ..presets.uma import uma_omol


class _Release:
    """Data container for the published checkpoint's serialized dataclass."""


def _read_release(path):
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode

    # Verify the exact release before allowlisting its legacy metadata types.
    digest = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != "b2673b85037b075674c25f55c34ffe1ff1e15db924be977b10a184765df0d5ce":
        raise ValueError("Checkpoint SHA-256 does not match the public UMA-s-1.2.1 release")
    types = [(_Release, "fairchem.core.units.mlip_unit.api.inference.MLIPInferenceCheckpoint"),
             defaultdict, Any, list, int, dict, DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode]
    with torch.serialization.safe_globals(types):
        obj = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(obj, _Release) or obj.model_config.get("model_id") != "UMA-S-1.2.1":
        raise ValueError("Expected the public UMA-S-1.2.1 checkpoint")
    return obj


class UMARouter(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.composition = nn.Embedding.from_pretrained(weights["composition_embedding.weight"])
        self.charge = nn.Embedding.from_pretrained(weights["charge_embedding.rand_emb.weight"])
        self.spin = nn.Embedding.from_pretrained(weights["spin_embedding.rand_emb.weight"])
        self.register_buffer("dataset", weights["dataset_embedding.dataset_emb_dict.omol.weight"][0])
        self.mix = nn.Linear(384, 128)
        self.routing = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 128),
                                     nn.SiLU(), nn.Linear(128, 64), nn.SiLU())
        for module, prefix in ((self.mix, "mix_csd."), (self.routing, "routing_mlp.")):
            module.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})

    def forward(self, counts, charge, multiplicity):
        csd = torch.cat((self.charge.weight[charge + 100], self.spin.weight[multiplicity], self.dataset))
        condition = F.silu(self.mix(csd))
        composition = (counts.to(condition) / counts.sum()) @ self.composition.weight
        # The published router adds a floor to every expert after softmax.
        return condition, self.routing(torch.cat((composition, condition))).softmax(-1) + 0.005


class MolecularUMA(nn.Module):
    cutoff = 6.0

    def __init__(self, path, tile_edges):
        super().__init__()
        release = _read_release(path)
        ema = {k.removeprefix("module."): v for k, v in release.ema_state_dict.items()}
        backbone = {k.removeprefix("backbone."): v for k, v in ema.items() if k.startswith("backbone.")}
        self.router = UMARouter(backbone).float()
        self.core = uma_omol(tile_edges).float()
        self.banks = nn.ModuleList()
        self.destinations = []
        prefix = "output_heads.energyandforcehead.head.energy_block."
        datasets = release.model_config["backbone"]["dataset_mapping"]
        head_index = sorted(set(datasets.values())).index(datasets["omol"])
        with torch.no_grad():
            for name, param in self.core.named_parameters():
                if name.startswith("head.mlp."):
                    key = prefix + name.removeprefix("head.mlp.")
                    value = ema[key + "s"][head_index] if key.endswith(".weight") else ema[key]
                else:
                    key = (name.replace("embed.sphere.", "sphere_embedding.")
                           .replace("embed.degree.", "edge_degree_embedding.")
                           .replace("embed.source.", "source_embedding.").replace("embed.target.", "target_embedding.")
                           .replace(".module.", ".").replace(".atom_wise.linear_", ".atom_wise.so3_linear_")
                           .removeprefix("head."))
                    if key + "s" in backbone:
                        self.banks.append(LinearExperts(backbone[key + "s"]))
                        self.destinations.append(name)
                        continue
                    value = backbone[key]
                param.copy_(value.reshape_as(param))
        task = next(t for t in release.tasks_config if t["name"] == "omol_energy")
        self.scale = float(task["normalizer"]["rmsd"])
        self.register_buffer("references", torch.tensor(
            task["element_references"]["element_references"]["_args_"][0], dtype=torch.float64))
        self.radial_tables = True
        self._prepared = None
        self.register_buffer("condition", torch.zeros(128, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def prepare(self, counts, charge, multiplicity):
        versions = tuple((id(p), p._version) for p in self.parameters())
        key = (tuple(counts.tolist()), charge, multiplicity, self.condition.device,
               self.core.embed.packed, self.radial_tables)
        if self._prepared == (key, versions):
            return
        condition, coefficients = self.router(counts, charge, multiplicity)
        self.condition.copy_(condition)
        for name, bank in zip(self.destinations, self.banks):
            self.core.get_parameter(name).copy_(bank.merged_weight(coefficients))

        if self.core.embed.packed:
            self._prepare_edge_plans(counts)
        self._prepared = (key, tuple((id(p), p._version) for p in self.parameters()))

    def _prepare_edge_plans(self, counts):
        from .uma_edges import PackedConvolution
        from .uma_radial import radial_table

        embed = self.core.embed
        device = self.condition.device
        elements = counts.nonzero().flatten().to(device)
        embed.element_types = embed.degree_table = None
        plans = []
        for block in self.core.blocks:
            block.module.packed_plan = PackedConvolution(block.module.edge_wise, torch.float16)
            plans.append(block.module.packed_plan)

        # Reserve room for fitting one pair in FP64 plus all five FP32 tables.
        table_bytes = len(elements)**2 * 256 * 4 * 4 * (384 + 4 * 1536)
        available = (torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)
                     - torch.cuda.memory_allocated(device))
        if (not self.radial_tables or len(elements) > 8 or torch.version.hip is not None
                or torch.cuda.get_device_capability(device)[0] != 9 or find_spec("triton") is None
                or table_bytes + 512 * 2**20 >= available):
            return
        try:
            tables = [radial_table(radial, embed, elements)
                      for radial in (embed.degree.rad_func, *(plan.radial for plan in plans))]
        except torch.cuda.OutOfMemoryError:
            return
        embed.degree_table = tables[0]
        for plan, table in zip(plans, tables[1:]):
            plan.table = table
        embed.element_types = torch.zeros(100, device=device, dtype=torch.long)
        embed.element_types[elements] = torch.arange(len(elements), device=device)
        embed.num_types = len(elements)

    def forward(self, numbers, pos, src, dst, charge):
        if self._prepared is None:
            raise RuntimeError("Prepare the UMA experts for the molecular composition and electronic state first")
        numbers, src, dst = numbers.resolve_neg(), src.resolve_neg(), dst.resolve_neg()
        result = self.core.get_output(Za=numbers, Q=charge, condition=self.condition,
                                      idx_i_sr=dst, idx_j_sr=src, vij_sr=pos[src] - pos[dst])
        return result["Ea"].double().sum() * self.scale + self.references[numbers].sum()
