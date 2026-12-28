"""ASE calculators using the native Enerzyme pretrained molecular presets."""

from importlib.util import find_spec

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Hartree
from scipy.spatial import cKDTree
from torch.nn.modules import module as nn_module

from ..models.layers.compiled_grad import has_module_hooks


# On H200 the extra graph setup is amortized on larger short-range graphs.
MIN_PAIRED_EDGES = 190_000


class _MolecularNeighborCalculator(Calculator):
    """Electronic-state invalidation and nonperiodic Verlet neighbor lists."""
    Hartree_in_E = Hartree

    def __init__(self, neighbor_list_skin):
        super().__init__()
        self.electronic_state = None
        if not np.isfinite(neighbor_list_skin) or neighbor_list_skin < 0:
            raise ValueError("neighbor_list_skin must be finite and nonnegative")
        self.neighbor_list_skin = float(neighbor_list_skin)
        self._neighbor_cache = None

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        if self.electronic_state != self.state(atoms):
            changes.append("electronic_state")
        return changes

    def _short_edges(self, xyz, pos):
        skin = self.neighbor_list_skin
        cutoff = self.model.cutoff
        key = (cutoff, skin, xyz.shape, pos.device)
        cache = self._neighbor_cache
        rebuild = cache is None or cache[0] != key or skin == 0
        if not rebuild:
            displacement = xyz - cache[1]
            rebuild = not np.all(np.einsum("ij,ij->i", displacement, displacement) < (skin / 2) ** 2)
        if rebuild:
            pairs = cKDTree(xyz).query_pairs(cutoff + skin, output_type="ndarray")
            send, recv = np.concatenate((pairs, pairs[:, ::-1]), axis=0).T
            order = np.argsort(recv, kind="stable")
            send, recv = (torch.as_tensor(v[order], device=pos.device) for v in (send, recv))
            self._neighbor_cache = (key, xyz.copy(), (send, recv)) if skin else None
        else:
            send, recv = cache[2]
        if skin:
            # Match the CPU tree's float64 geometric cutoff in every precision mode.
            with torch.no_grad():
                geometry = (pos if pos.dtype == torch.float64 else
                            torch.as_tensor(xyz, device=pos.device, dtype=torch.float64))
                inside = (geometry[send] - geometry[recv]).square().sum(-1) <= cutoff**2
                return send[inside], recv[inside]
        return send, recv


class NativeMolecularCalculator(_MolecularNeighborCalculator):
    implemented_properties = ["energy", "free_energy", "forces", "charges"]

    def __init__(self, model, device, dtype, mixed, neighbor_list_skin=0.0, attention_mode=None,
                 attention_tables=False, paired_attention=False, grouped_interaction=False):
        super().__init__(neighbor_list_skin)
        self.model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.position_dtype = torch.float64 if mixed else dtype
        self.default_dtype = "mixed" if mixed else dtype
        self.attention_mode = attention_mode
        self._store_failed_edges = None
        self.attention_tables = attention_tables
        self._table_cache = None
        self.paired_attention = paired_attention
        self.grouped_interaction = grouped_interaction
        self._grouped_failed_edges = None

    @staticmethod
    def state(atoms):
        return float(atoms.info.get("charge", 0)), float(
            atoms.info.get("multiplicity", atoms.info.get("spin", 1))
        ) - 1

    def _can_pair(self, tables, nodes, edges):
        # Compact graph and feature offsets use signed 32-bit indices.
        # At most 256 features per node or undirected pair.
        return (self.paired_attention and tables is not None
                and MIN_PAIRED_EDGES <= edges < 2**24 and nodes < 2**23)

    def _store_attention(self, edges, *, paired=False):
        if self.attention_mode != "auto":
            return self.attention_mode == "store"
        if self.device.type != "cuda" or (self._store_failed_edges is not None
                                          and edges >= self._store_failed_edges):
            return False
        # Paired execution stores two filter streams per undirected pair
        # and reduces messages directly into nodes. Reserve four full
        # feature rows per directed edge per layer for these filters,
        # their pullbacks and temporaries. This is a scheduling estimate,
        # so the allocation-failure retry still applies.
        rows_per_edge = 4 if paired else 16
        bytes_per_edge = (rows_per_edge * len(self.model.layers) * self.model.embedding.embedding_dim
                          * self.model.embedding.weight.element_size())
        free, _ = torch.cuda.mem_get_info(self.device)
        reusable = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        return edges * bytes_per_edge + 2**30 < 0.8 * (free + reusable)

    def _frozen_unobserved(self):
        return (not self.model.training and not any(p.requires_grad for p in self.model.parameters())
                and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
                         or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks
                         or has_module_hooks(self.model)))

    def _attention_tables(self, z):
        if (not self.attention_tables or self.device.type != "cuda" or len(z) < 256
                or self.model.embedding.weight.dtype != torch.float32 or torch.is_autocast_enabled()
                or not self._frozen_unobserved()):
            return None
        numbers = self.atoms.numbers
        # A weight reload, a different atom ordering or an electronic-state
        # change requires rebuilding the frozen element-pair responses.
        versions = tuple((id(t), t._version) for t in (*self.model.parameters(), *self.model.buffers()))
        key = (numbers.tobytes(), self.electronic_state, self.model.cutoff, z.device, versions)
        if self._table_cache is None or self._table_cache[0] != key:
            from ..models.so3krates.tauri_tables import build_attention_tables
            elements, first, types = np.unique(numbers, return_index=True, return_inverse=True)
            table = None
            if (len(elements) <= 16 and elements[0] >= 1 and elements[-1] <= len(self.model.dispersion_c6)
                    and self.model.rmin.min() >= 0 and self.model.rmin.max() + 0.05 < self.model.cutoff):
                try:
                    table = build_attention_tables(
                        self.model, z, *self.electronic_state, torch.as_tensor(first, device=z.device),
                        torch.as_tensor(types, device=z.device),
                    )
                except torch.cuda.OutOfMemoryError:
                    # Building the table is optional even on a crowded device.
                    pass
            self._table_cache = (key, table)
        return self._table_cache[1]

    def _use_grouped(self, edges):
        if (not self.grouped_interaction or self.device.type != "cuda"
                or self.position_dtype != torch.float64 or not 100_000 <= edges < 2**25
                or torch.is_autocast_enabled()
                or (self._grouped_failed_edges is not None and edges >= self._grouped_failed_edges)):
            return False
        if (torch.version.hip or torch.cuda.get_device_capability(self.device)[0] != 9
                or find_spec("triton") is None or not self._frozen_unobserved()):
            return False
        species = np.unique(self.atoms.numbers).size
        # Both the moments and the scalar product use 32-bit tile offsets.
        rows = min(len(self.atoms), self.model.grouped_rows)
        return species <= 8 and rows * max(16 * 65 * species, 16 * 512) < 2**31

    def _energy_forces(self, z, pos, send, recv, store, grouped=False, *, tables=None):
        kwargs = {} if self.attention_mode is None else {
            "checkpoint_attention": not store, "attention_tables": tables
        }
        if store and self._can_pair(tables, len(z), len(send)):
            from ..models.so3krates.tauri_attention import PairLayout
            kwargs["pair_layout"] = PairLayout.from_reciprocal_edges(send, recv, len(z))
        if grouped:
            kwargs["grouped"] = True
        energy, q = self.model(z, pos, send, recv, *self.electronic_state, **kwargs)
        return energy, q, -torch.autograd.grad(energy, pos)[0]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if np.any(self.atoms.pbc):
            raise ValueError("This pretrained preset requires a nonperiodic molecule")
        z = torch.as_tensor(self.atoms.numbers, device=self.device)
        xyz = self.atoms.positions
        self.electronic_state = self.state(self.atoms)
        with torch.enable_grad():
            pos = torch.tensor(xyz, device=self.device, dtype=self.position_dtype, requires_grad=True)
            send, recv = self._short_edges(xyz, pos)
            tables = self._attention_tables(z) if self.attention_mode is not None else None
            paired = self._can_pair(tables, len(z), len(send))
            store = self._store_attention(len(send), paired=paired)
            grouped = self._use_grouped(send.numel())
            retry = False
            try:
                energy, q, forces = self._energy_forces(z, pos, send, recv, store, grouped, tables=tables)
            except torch.cuda.OutOfMemoryError:
                if grouped:
                    self._grouped_failed_edges = send.numel()
                elif self.attention_mode == "auto" and store:
                    self._store_failed_edges = send.numel()
                else:
                    raise
                retry = True
            if retry:
                # Leave the exception scope before retrying to release the failed graph.
                energy, q, forces = self._energy_forces(z, pos, send, recv, False, tables=tables)
        self.results = dict(
            energy=energy.item(),
            free_energy=energy.item(),
            forces=forces.detach().cpu().numpy(),
            charges=q.detach().cpu().numpy(),
        )


class UMAMolecularCalculator(_MolecularNeighborCalculator):
    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, checkpoint, device, skin, tile_edges, precision, radial_tables):
        from ..models.esen.uma_weights import MolecularUMA

        if isinstance(tile_edges, bool) or not isinstance(tile_edges, int) or tile_edges < 1:
            raise ValueError("tile_edges must be a positive integer")
        if precision not in ("mixed", "float32"):
            raise ValueError("UMA precision must be mixed or float32")
        model = MolecularUMA(checkpoint, tile_edges)
        # Keep archived banks on the host. Only the merged linears run during MD.
        super().__init__(skin)
        self.model = model.eval().requires_grad_(False)
        self.model.radial_tables = radial_tables
        self.default_dtype = precision
        self.device = torch.device(device)
        self.model.core.to(self.device)
        self.model.core.embed.packed = self.device.type == "cuda" and precision == "mixed"
        self.model.condition = self.model.condition.to(self.device)
        self.model.references = self.model.references.to(self.device)

    @staticmethod
    def state(atoms):
        q = float(atoms.info.get("charge", 0))
        m = float(atoms.info.get("multiplicity", atoms.info.get("spin", 1)))
        if not q.is_integer() or not -100 <= q <= 100 or not m.is_integer() or not 1 <= m <= 100:
            raise ValueError("UMA requires integer charge in [-100, 100] and multiplicity in [1, 100]")
        return int(q), int(m)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        if atoms.pbc.any() or len(atoms) == 0 or atoms.numbers.min() < 1 or atoms.numbers.max() >= 100:
            raise ValueError("UMA OMol expects a nonempty, nonperiodic molecule with Z in [1, 99]")
        state = self.state(atoms)
        counts = np.bincount(atoms.numbers, minlength=100)
        self.model.prepare(torch.from_numpy(counts), *state)
        self.electronic_state = state
        with torch.enable_grad():
            pos = torch.tensor(atoms.positions, dtype=torch.float32, device=self.device, requires_grad=True)
            numbers = torch.as_tensor(atoms.numbers, device=self.device)
            src, dst = self._short_edges(atoms.positions, pos)
            if dst.numel() and torch.bincount(dst).max().item() > 300:
                raise ValueError("UMA OMol neighbor count exceeds the supported release limit of 300")
            energy = self.model(numbers, pos, src, dst, state[0])
            force = -torch.autograd.grad(energy + pos.sum() * 0., pos)[0]
        value = float(energy.detach())
        self.results = {"energy": value, "free_energy": value, "forces": force.detach().cpu().numpy()}


def pretrained_calculator(
    model,
    checkpoint,
    device="cuda",
    default_dtype="float64",
    precision="mixed",
    atoms_per_block=None,
    lr_cutoff=100.0,
    neighbor_list_skin=None,
    attention_mode=None,
    attention_tables=None,
    paired_attention=None,
    grouped_interaction=None,
    tile_edges=None,
    radial_tables=None,
    electrostatics_backend=None,
):
    """Load a native public molecular model by its release name."""
    if electrostatics_backend is not None and model not in ("mace-polar-1-m", "mace-polar-1-l"):
        raise ValueError("electrostatics_backend applies only to MACE-POLAR-1-M and L")
    if model in ("uma-s-1p2p1", "uma-s-1.2.1"):
        unsupported = (attention_mode, attention_tables, paired_attention, grouped_interaction, atoms_per_block)
        if any(v is not None for v in unsupported):
            raise ValueError("UMA uses tile_edges to configure its edge budget")
        if radial_tables is not None and not isinstance(radial_tables, bool):
            raise ValueError("radial_tables must be a boolean")
        if tile_edges is None:
            tile_edges = 131072 if precision == "mixed" and torch.device(device).type == "cuda" else 8192
        skin = 0.4 if neighbor_list_skin is None else neighbor_list_skin
        return UMAMolecularCalculator(checkpoint, device, skin, tile_edges, precision, radial_tables is not False)
    if tile_edges is not None or radial_tables is not None:
        raise ValueError("tile_edges and radial_tables apply only to UMA")
    rows = 64 if atoms_per_block is None else atoms_per_block
    if model in ("so3lr-tauri-s-2606", "so3lr-tauri-m-2606", "so3lr-tauri-l-2606"):
        from ..models.so3krates.tauri import Tauri

        if grouped_interaction is not None:
            raise ValueError("grouped_interaction applies only to MACE-POLAR-1-S")
        if paired_attention is None:
            paired_attention = True
        if not isinstance(paired_attention, bool):
            raise ValueError("paired_attention must be a boolean")
        if attention_tables is None:
            attention_tables = True
        if not isinstance(attention_tables, bool):
            raise ValueError("attention_tables must be a boolean")
        if attention_mode is None:
            attention_mode = "auto"
        if attention_mode not in ("auto", "recompute", "store"):
            raise ValueError("attention_mode must be auto, recompute or store")
        if neighbor_list_skin is None:
            neighbor_list_skin = 0.4
        network = Tauri(checkpoint, lr_cutoff, rows, model)
        attention_tables = attention_tables and network.tabulated_layout
        dtype_name = "float32" if precision == "mixed" else precision
        mixed = precision == "mixed"
    elif model in ("mace-polar-1-s", "mace-polar-1-m", "mace-polar-1-l"):
        from ..models.mace.polar_1s import Polar1

        if any(option is not None for option in (attention_mode, attention_tables, paired_attention)):
            raise ValueError("attention_mode, attention_tables and paired_attention apply only to SO3LR-Tauri")
        if neighbor_list_skin is None:
            neighbor_list_skin = 0.0
        if grouped_interaction is None:
            grouped_interaction = True
        if not isinstance(grouped_interaction, bool):
            raise ValueError("grouped_interaction must be a boolean")
        grouped_interaction = grouped_interaction and model == "mace-polar-1-s"
        network = Polar1(checkpoint, rows, 512 if atoms_per_block is None else rows, model,
                         electrostatics_backend="displaced" if electrostatics_backend is None else electrostatics_backend)
        dtype_name, mixed = default_dtype, False
    else:
        raise ValueError(f"Unknown model {model!r}")
    if dtype_name not in ("float64", "float32"):
        raise ValueError(f"Unsupported precision {dtype_name!r}")
    return NativeMolecularCalculator(network, device, getattr(torch, dtype_name), mixed,
                                     neighbor_list_skin, attention_mode, attention_tables,
                                     paired_attention, grouped_interaction)
