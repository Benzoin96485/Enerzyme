"""Matched-weight optional references for the fixed-graph benchmark.

Run in a dedicated process with the pinned upstream sources on PYTHONPATH.
The Enerzyme package never imports this module. Only the graph builder and
unused dependency imports are replaced in the nonperiodic comparison.
"""

import importlib
from importlib.util import find_spec
import sys
from copy import copy, deepcopy
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from enerzyme.models.pipeline import build_model
from enerzyme.models.presets import default_params

NAMES = ("schnet", "painn", "equiformer")
FIXED_GRAPH_MODELS = NAMES + ("xpainn", "gemnet-t")


def namespace(name):
    # Load only the inference modules. Package initializers import unrelated trainers.
    if name not in sys.modules:
        package = ModuleType(name)
        path = find_spec(name)
        if path is None:
            raise ImportError(f"Expose {name} on PYTHONPATH")
        package.__path__ = path.submodule_search_locations
        package.__spec__ = path
        sys.modules[name] = package
    return sys.modules[name]


def spk_model(name):
    namespace("schnetpack")
    namespace("schnetpack.representation")
    namespace("schnetpack.atomistic")
    import schnetpack.nn as snn
    from schnetpack.representation.schnet import SchNet
    from schnetpack.representation.painn import PaiNN
    from schnetpack.atomistic.atomwise import Atomwise
    from schnetpack.atomistic.distances import PairwiseDistances

    if name == "schnet":
        rep = SchNet(128, 4, snn.GaussianRBF(128, 5.0), snn.CosineCutoff(5.0), max_z=95)
        activation = snn.shifted_softplus
    else:
        rep = PaiNN(128, 3, snn.BesselRBF(20, 5.0), snn.CosineCutoff(5.0), max_z=95)
        activation = torch.nn.functional.silu
    return nn.Sequential(PairwiseDistances(), rep, Atomwise(n_in=128, activation=activation))


def build(name, backend="recipe"):
    if name == "gemnet-t":
        from .gemnet_reference import build as build_gemnet

        return build_gemnet(backend)
    params, layers = deepcopy(default_params(name))
    params.update(block_backend=backend)
    if name == "schnet":
        layers = layers[:4] + layers[-2:]
    if name == "equiformer":
        params["max_Za"] = 63
        layers[3]["params"]["output_mode"] = "direct"
        scale = layers[3]["params"]["avg_num_nodes"] ** -0.5
        # Upstream ScaledScatter divides the summed energies by sqrt(N_avg).
        fixed = dict(
            name="AtomicAffine",
            params=dict(
                shifts={"Ea": dict(values=0.0, learnable=False)},
                scales={"Ea": dict(values=scale, learnable=False)},
            ),
        )
        layers = layers[:4] + [fixed] + layers[-2:]
    return build_model(name, layers, params, verbose=0)


def missing(*args, **kwargs):
    raise RuntimeError("Unexpected optional upstream branch")


def equiformer_model():
    namespace("nets")
    importlib.import_module("torch_geometric.utils")  # Import PyG before binding the supplied graph.
    # Only the exp RBF branch runs. Neighbors are supplied to all routes.
    cluster = ModuleType("torch_cluster")
    cluster.radius_graph = missing
    radial = ModuleType("ocpmodels.models.gemnet.layers.radial_basis")
    radial.RadialBasis = missing
    with patch.dict(sys.modules, {"torch_cluster": cluster, radial.__name__: radial}):
        mod = importlib.import_module("nets.graph_attention_transformer_md17")
    params, layers = default_params("equiformer")
    options = deepcopy(layers[3]["params"])
    for k in ("avg_degree", "avg_num_nodes", "output_mode"):
        options.pop(k)
    return mod.GraphAttentionTransformerMD17(
        irreps_in="64x0e",
        irreps_node_attr="1x0e",
        max_radius=5.0,
        number_of_basis=16,
        basis_type="exp",
        irreps_pre_attn=None,
        rescale_degree=False,
        norm_layer="layer",
        **options,
    )


def read_frames(data):
    """Reject changing boxes and partial periodicity in these fixed-cell comparisons."""
    x = data["R"] if "R" in data else data["r"]
    z, cell = data["z"], data.get("cell")
    if (z.ndim != 1 or not len(z) or z.dtype.kind not in "iu" or (z <= 0).any()
            or x.ndim != 3 or x.shape[1:] != (len(z), 3) or not np.isfinite(x).all()):
        raise ValueError("Expected atomic numbers z and finite coordinates [frames, atoms, 3].")
    flags = np.asarray(data.get("pbc", cell is not None))
    if (flags.shape not in ((), (3,)) or flags.dtype.kind not in "biu"
            or not (flags == int(cell is not None)).all() or cell is not None and cell.shape != (3, 3)):
        raise ValueError("Use an isolated molecule or a single fully periodic row cell.")
    return z, x, cell


def graph(z, positions, *, cell=None, dtype=torch.float32, device="cpu", cutoff=5.):
    from enerzyme.data.neighbor_list import cutoff_neighbor_list

    x = torch.as_tensor(positions, dtype=dtype, device=device)
    numbers = torch.as_tensor(z, dtype=torch.long, device=device)
    i, j, shifts = cutoff_neighbor_list(x.cpu().double().numpy(), cutoff, cell, cell is not None)
    batch = dict(Ra=x, Za=numbers, batch_seg=torch.zeros_like(numbers), N=[len(x)],
                 idx_i=torch.as_tensor(i, device=device), idx_j=torch.as_tensor(j, device=device))
    if cell is not None:
        batch["offsets"] = torch.as_tensor(shifts, device=device, dtype=dtype)
    return batch


def _force_forward(module, keep_graph, **bindings):
    """Use a private function namespace. Never replace torch.autograd globally."""
    from inspect import unwrap
    from types import FunctionType, SimpleNamespace

    f = unwrap(type(module).forward)
    env = dict(f.__globals__, **bindings)
    if not keep_graph:

        def grad(*args, **kwargs):
            kwargs["create_graph"] = False
            if kwargs.get("retain_graph"):
                kwargs["retain_graph"] = False
            return torch.autograd.grad(*args, **kwargs)

        env["torch"] = SimpleNamespace(**dict(vars(torch), autograd=SimpleNamespace(grad=grad)))
    return FunctionType(f.__code__, env, f.__name__, f.__defaults__, f.__closure__)


def prepare(name, model, batch, training=False, *, api=False):
    """Supply a common discrete graph. Coordinate-dependent geometry stays inside the timed step."""
    if name == "gemnet-t":
        from .gemnet_reference import prepare as prepare_gemnet

        return prepare_gemnet(model, batch, training, api=api)
    z = batch["Za"]
    i, j = batch["idx_i"], batch["idx_j"]
    seg = batch["batch_seg"]
    if name == "xpainn":
        from torch_geometric.data import Data

        # XequiNet's NegGradOut requests both retain_graph and create_graph.
        # A private view keeps the publisher API callable in the same trial.
        if not (training or api):
            view = copy(model)
            view._modules = model._modules.copy()
            view.out = copy(model.out)
            view.out.forward = _force_forward(model.out, False).__get__(view.out)
            model = view
        data = Data(at_no=z, batch=seg, edge_index=torch.stack((i, j)), shifts=batch.get("offsets"))

        def evaluate(x):
            data.pos = x
            # The official forward creates its spherical state with torch.zeros
            # and no dtype. Calling .double() on the parameters alone is insufficient.
            previous = torch.get_default_dtype()
            if x.dtype == previous:
                energy, forces = model(data)
            else:
                try:
                    torch.set_default_dtype(x.dtype)
                    energy, forces = model(data)
                finally:
                    torch.set_default_dtype(previous)
            return energy.squeeze(-1), forces

        return evaluate
    if name == "equiformer":
        forward = _force_forward(model, training or api, radius_graph=lambda *a, **kw: (j, i))
        if "offsets" not in batch:
            return lambda x: forward(model, z, x, seg)
        offsets = batch["offsets"]

        def with_images(x):
            # The MD17 forward has exactly two position gathers. Shift only
            # sender images and keep gradients on the original coordinates.
            # Patch a temporary view only, never torch or the caller's tensor.
            pos = x.view_as(x)
            gather = pos.index_select
            roles = []

            def shifted(dim, ids):
                roles.append(ids is j)
                if dim != 0 or (ids is not i and ids is not j):
                    raise RuntimeError("Unexpected upstream position gather.")
                return gather(dim, ids) + offsets if ids is j else gather(dim, ids)

            pos.index_select = shifted
            try:
                result = forward(model, z, pos, seg)
                if roles != [True, False]:
                    raise RuntimeError("Upstream edge geometry changed.")
                return result
            finally:
                del pos.index_select

        return with_images
    import schnetpack.properties as sp

    args = {
        sp.Z: z,
        sp.idx_i: i,
        sp.idx_j: j,
        sp.idx_m: seg,
        sp.n_atoms: torch.as_tensor(batch["N"], device=z.device),
        sp.offsets: batch.get("offsets", batch["Ra"].new_zeros(len(i), 3)),
    }

    def evaluate(x):
        e = model({**args, sp.R: x})["y"]
        return e, -torch.autograd.grad(e.sum(), x, create_graph=training)[0]

    return evaluate


def reference(name):
    if name == "gemnet-t":
        import os
        from .gemnet_reference import reference as gemnet_reference

        root = os.environ.get("GEMNET_PYTORCH_ROOT")
        if not root:
            raise ValueError("Set GEMNET_PYTORCH_ROOT to a local checkout of TUM-DAML/gemnet_pytorch.")
        return gemnet_reference(root)
    if name == "xpainn":
        from xequinet.nn.model import XPaiNN
        from xequinet.utils.config import NetConfig

        params, layers = default_params(name)
        options = next(layer["params"] for layer in layers if layer["name"] == "Core")
        return XPaiNN(NetConfig(cutoff=params["cutoff_sr"], **options))
    if name not in NAMES:
        raise ValueError(name)
    if name == "equiformer":
        return equiformer_model()
    return spk_model(name)


def upstream_key(name, key):
    if name == "xpainn":
        if key.startswith("blocks."):
            _, index, role, suffix = key.split(".", 3)
            return f"{role}.{index}.{suffix}"
        return key.replace("pre_sequence.2.embedding.", "embed.").replace("head.output.", "out.")
    if name == "equiformer":
        return (
            key.replace("pre_sequence.3.embed.", "atom_embed.")
            .replace("embed.degree.", "edge_deg_embed.")
            .replace(".module.", ".")
            .replace("head.norm.", "norm.")
            .replace("head.readout.", "head.")
        )
    if key.startswith("pre_sequence."):
        return "1.embedding.weight"
    if key.startswith("post_sequence."):
        return key.replace("post_sequence.0.head.", "2.outnet.")
    if key.startswith("head."):
        return key.replace("head.readout.", "2.outnet.").replace("outnet.2.", "outnet.1.")
    if key.startswith("embed."):
        return key.replace("embed.", "1.")
    _, index, stage, part = key.split(".", 3)
    if name == "painn":
        module = "interactions" if stage == "message" else "mixing"
        return f"1.{module}.{index}.{part}"
    tail = (
        part.replace("filter.", "filter_network.")
        .replace("pre.", "in2f.")
        .replace("net.", "f2out.")
        .replace(".2.", ".1.")
    )
    return f"1.interactions.{index}.{tail}"


def mapping(name, ref, ours):
    src = dict(ref.named_parameters())
    pairs = {k: upstream_key(name, k) for k, p in ours.named_parameters() if p.requires_grad}
    if set(pairs.values()) != set(src) or len(pairs) != len(src):
        raise ValueError(f"Incomplete parameter map: {set(pairs.values()) ^ set(src)}")
    return pairs


def gradient_map(name, ref, ours):
    pairs = mapping(name, ref, ours)

    def pullback(grads):
        out = {}
        for k, g in grads.items():
            if name == "schnet" and k.startswith("head.readout.2.") and g is not None:
                if torch.count_nonzero(g[1:]):
                    raise ValueError("nonzero unused charge gradient")
                g = g[:1]
            out[pairs[k]] = g
        return out

    return pullback


def _cast_one_hot(module, args):
    return (args[0].to(next(module.parameters()).dtype),)


def transfer(name, ref, ours):
    if name == "gemnet-t":
        from .gemnet_reference import transfer as transfer_gemnet

        return transfer_gemnet(ref, ours)
    if name == "xpainn":
        # Include the element table, fixed tensor products and masks.
        source = ref.state_dict()
        keys = {key: upstream_key(name, key) for key in ours.state_dict()}
        if len(keys) != len(source) or set(keys.values()) != set(source):
            raise ValueError("Incomplete XequiNet state map")
        ours.load_state_dict({key: source[src] for key, src in keys.items()}, strict=True)
        return gradient_map(name, ref, ours)
    pairs = mapping(name, ref, ours)
    src = dict(ref.named_parameters())
    with torch.no_grad():
        if name == "equiformer" and next(ref.parameters()).dtype == torch.float64:
            # The reference hard-codes .float() for exact one-hot indicators.
            module = ref.atom_embed.atom_type_lin
            if _cast_one_hot not in module._forward_pre_hooks.values():
                module.register_forward_pre_hook(_cast_one_hot)
        # Frequencies and decay coefficients can differ by an ulp even
        # with identical hyperparameters. Copy the actual checkpoint buffers.
        basis = ours.pre_sequence[2]
        if name == "painn":
            basis.bessel_weights.copy_(ref[1].radial_basis.freqs)
        elif name == "schnet":
            basis.center.copy_(ref[1].radial_basis.offsets)
            widths = ref[1].radial_basis.widths
            if not torch.equal(widths, widths[0].expand_as(widths)):
                raise ValueError("Expected one common Gaussian width.")
            # Evaluate in the target dtype, just as the upstream RBF does.
            basis.coeff.copy_(-.5 / widths[0].square())
            basis.width.copy_(-basis.coeff)
        else:
            source = ref.rbf
            ours.post_sequence[0].scales["Ea"].fill_(ref.scale_scatter.avg_aggregate_num ** -.5)
            basis.means.copy_(source.means)
            basis.betas.copy_(source.betas)
        for k, p in ours.named_parameters():
            if not p.requires_grad:
                continue
            q = src[pairs[k]]
            if name == "schnet" and k.startswith("head.readout.2."):
                q = torch.cat([q, torch.zeros_like(q)])
            if p.shape != q.shape:
                raise ValueError((k, p.shape, q.shape))
            p.copy_(q)
    return gradient_map(name, ref, ours)
