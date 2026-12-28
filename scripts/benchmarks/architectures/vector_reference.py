"""Same-graph ET / Microsoft ViSNet controls for the UNO benchmarks."""
from contextlib import contextmanager
from copy import copy
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch import nn

from enerzyme.models.pipeline import build_model
from enerzyme.models.presets import default_params
from .references import _force_forward, missing


@contextmanager
def _graph_import(name, **attrs):
    # Bind just the optional import for a dedicated, single-thread benchmark process.
    stub = ModuleType(name)
    vars(stub).update(attrs)
    sys.modules.setdefault(name, stub)
    try:
        yield
    finally:
        if sys.modules.get(name) is stub:
            del sys.modules[name]


@contextmanager
def _default(dtype):
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(old)


def gated_head(l2):
    return dict(name="EquivariantScalar", params={"include_l2": l2, "keep_terminal_gate": True})


def build(name, backend="recipe", *, release=None):
    if name not in ("et", "visnet"):
        raise ValueError(name)
    params, layers = default_params(name)
    params["block_backend"] = backend
    if name == "visnet":
        params["max_Za"] = 99  # upstream max_z is a table length
    elif release is not None:
        # The trained network is sensitive to very small changes in the
        # distance and cosine arguments. Keep the regularized contact limit.
        params.update(max_Za=99, distance_reduction="vector_norm", cutoff_fn="cosine_multiply_first")
        core, = (x for x in layers if x["name"] == "Core")
        core["params"].update(neighbor_embedding=False, vector_cutoff=False)
        reducer, = (x for x in layers if x["name"] == "EnergyReduce")
        reducer["params"] = release
    head, = (i for i, layer in enumerate(layers) if layer["name"] == "SimpleReadout")
    layers[head] = gated_head(name == "visnet")
    return build_model(name, layers, params, verbose=0)


@_default(torch.float32)
def reference(name):
    if name == "visnet":
        import torch_geometric.nn  # noqa: F401  PyG checks optional packages before binding the graph.
        with _graph_import("torch_cluster", radius_graph=missing):
            from visnet.models.visnet_block import ViSNetBlock
            from visnet.models.output_modules import EquivariantScalar

        rep = ViSNetBlock(vertex_type="none")
    elif name == "et":
        with _graph_import("torchmdnet.extensions", get_neighbor_pairs_kernel=missing,
                           is_current_stream_capturing=torch.cuda.is_current_stream_capturing):
            from torchmdnet.models.torchmd_et import TorchMD_ET
            from torchmdnet.models.output_modules import EquivariantScalar

        rep = TorchMD_ET(max_z=95, num_rbf=32, trainable_rbf=False, vector_cutoff=True)
    else:
        raise ValueError(name)
    return nn.ModuleList([rep, EquivariantScalar(rep.hidden_channels)])


def _group(name, k):
    if k.startswith("pre_sequence.2."):
        return ("0.distance_expansion." + k.split(".")[-1],)
    if k in ("post_sequence.1.atomic_scale", "post_sequence.1.molecular_shift"):
        return (k.split(".")[-1],)
    if k.startswith("post_sequence."):
        _, _, _, layer, module, *tail = k.split(".")
        stem = f"1.output_network.{layer}."
        if module == "mix_vectors":
            return (stem + "vec1_proj.weight", stem + "vec2_proj.weight")
        mlp = "update_net.layers." if name == "et" else "update_net."
        if module != "scalar_net" or len(tail) != 2:
            raise ValueError(k)
        pos = {"0": "0", "1": "2"}[tail[0]]
        return (f"{stem}{mlp}{pos}.{tail[1]}",)
    key = (k.replace("pre_sequence.3.", "0.")
            .replace("embed.neighborhood.", "0.neighbor_embedding.")
            .replace("embed.edge_embedding.", "0.edge_embedding.")
            .replace(".species.", ".")
            .replace("blocks.", "0.attention_layers." if name == "et" else "0.vis_mp_layers.")
            .replace(".module.", ".")
            .replace("head.", "0."))
    return (key,)


def complete(grads):
    # The publisher's last vector cotangent is zero but still connected.
    if not grads or any(g is None for g in grads.values()):
        raise ValueError("Incomplete vector parameter gradients.")
    return grads


def transfer(name, ref, net):
    """Before freezing, map every trainable tensor and the fixed radial basis."""
    src = {k: v for k, v in ref.named_parameters() if v.requires_grad}
    dst = {k: v for k, v in net.named_parameters() if v.requires_grad}
    groups = {k: _group(name, k) for k in dst}
    mapped = [j for names in groups.values() for j in names]
    if not src or sorted(mapped) != sorted(src):
        raise ValueError(f"incomplete map: {set(mapped) ^ set(src)}")
    buffers = dict(ref.named_buffers())
    with torch.no_grad():
        for k, v in net.named_buffers():
            (source,) = _group(name, k)
            u = buffers.pop(source)
            if v.shape != u.shape or v.dtype != u.dtype:
                raise ValueError((k, source, v.shape, u.shape))
            v.copy_(u)
        if buffers:
            raise ValueError(f"unmapped buffers: {list(buffers)}")
        for k, v in dst.items():
            names = groups[k]
            u = torch.cat([src[j] for j in names]) if len(names) > 1 else src[names[0]]
            if v.shape != u.shape or v.dtype != u.dtype:
                raise ValueError((k, v.shape, v.dtype, u.shape, u.dtype))
            v.copy_(u)
    sizes = {j: src[j].size(0) for names in groups.values() if len(names) > 1 for j in names}

    def pullback(grads):
        if grads.keys() != groups.keys():
            raise ValueError(f"incomplete gradients: {grads.keys() ^ groups.keys()}")
        out = {}
        for k, g in complete(grads).items():
            names = groups[k]
            if len(names) == 1:
                out[names[0]] = g
            else:
                out.update(zip(names, g.split([sizes[j] for j in names]), strict=True))
        return out
    return pullback


def fixed_graph(name, batch):
    """Check the actual cutoff and give different neighbor backends one order."""
    from enerzyme.models.layers.geometry import radial_distance

    x, i, j = (batch[k] for k in ("Ra", "idx_i", "idx_j"))
    shifts = batch.get("offsets")
    if shifts is not None and name != "et":
        raise ValueError("Microsoft ViSNet requires an isolated molecule.")
    # Both upstream blocks identify ordinary self rows by endpoint identity.
    # A periodic image of the same atom would also skip normalization.
    if (i == j).any():
        raise ValueError("Use a graph without self images. Both models add their own self loops.")
    delta = x[j] - x[i]
    if shifts is not None:
        delta = delta + shifts
    # The upstream 3D norm is singular at a coincident pair. In addition,
    # one last bit at the cutoff can change membership in the internal
    # range filter even when both implementations receive the same rows.
    raw = torch.linalg.vector_norm(delta, dim=-1)
    inside = (raw > 0) & (raw < 5.) & (radial_distance(delta) < 5.)
    if name == "et":
        inside &= radial_distance(delta, "vector_norm") < 5.
    if not inside.all():
        raise ValueError("Both models require nonsingular edges strictly inside 5 Å.")
    keys = (i, j) if shifts is None else (i, j, *shifts.T)
    order = np.lexsort(tuple(v.cpu().numpy() for v in reversed(keys)))
    row = torch.as_tensor(order, device=x.device)
    return {**batch, **{k: batch[k][row] for k in ("idx_i", "idx_j", "offsets") if k in batch}}


class _ETGeometry(nn.Module):
    def __init__(self, edges, offsets, n):
        super().__init__()
        self.edges = edges
        self.offsets = None if offsets is None else nn.functional.pad(offsets, (0, 0, 0, n))

    def forward(self, pos, batch, box):
        j, i = self.edges
        delta = pos[j] - pos[i]
        if self.offsets is not None:
            delta = delta + self.offsets
        # Upstream normalizes in place. Do not differentiate the norm at self rows.
        r = torch.linalg.vector_norm(delta[:-len(pos)].clone(), dim=-1)
        return self.edges, nn.functional.pad(r, (0, len(pos))), delta


def prepare(name, ref, data, training):
    """Bind one fixed graph. Each closure shares the reference's parameters."""
    if "cell" in data or ("offsets" in data and name != "et"):
        raise ValueError("Only ET accepts explicit image offsets.")
    if name not in ("visnet", "et") or ref.training != training:
        raise ValueError("set ref.train(training) before calling prepare")
    z, seg = data["Za"], data["batch_seg"]
    if name == "visnet" and training and (torch.bincount(data["idx_i"], minlength=len(z)) == 0).any():
        raise ValueError("Isolated atoms give nonfinite force-loss gradients in Microsoft's vector norm.")
    loops = torch.arange(len(z), device=z.device)
    edges = torch.cat((torch.stack((data["idx_j"], data["idx_i"])), loops.expand(2, -1)), dim=1)
    published = name == "et" and hasattr(ref, "representation_model")
    rep, head = (ref.representation_model, ref.output_model) if published else ref
    # Bind the supplied topology locally, retaining a previous frame's closure.
    rep = copy(rep)
    rep._modules = rep._modules.copy()
    if name == "et":
        rep.distance = _ETGeometry(edges, data.get("offsets"), len(z))
        if published:
            if "offsets" in data or (torch.bincount(data["idx_i"], minlength=len(z)) + 1 > 32).any():
                raise ValueError("Use isolated molecules with at most 32 neighbors including self.")
            model = copy(ref)
            model._modules = ref._modules.copy()
            model.representation_model = rep

            def step(x):
                e, f = model(z, x, seg)
                return e.reshape(-1), f
            return step

        def energy(x):
            a = head.pre_reduce(*rep(z, x, seg))
            return head.post_reduce(head.reduce(a, seg))
    else:
        from torch_scatter import scatter

        dist = copy(rep.distance)
        bound = _force_forward(dist, True, radius_graph=lambda *a, **kw: edges)
        dist.forward = bound.__get__(dist)
        rep.distance = dist
        count = len(data["N"])

        def energy(x):
            s, v = rep(SimpleNamespace(z=z, pos=x, batch=seg))
            a = head.pre_reduce(s, v, z, x, seg)
            return head.post_reduce(scatter(a, seg, dim=0, dim_size=count))

    def evaluate(x):
        # AI2BMD constructs floating scratch buffers using the default dtype.
        if name == "visnet" and x.dtype != torch.get_default_dtype():
            with _default(x.dtype):
                e = energy(x)
        else:
            e = energy(x)
        return e.reshape(-1), -torch.autograd.grad(e.sum(), x, create_graph=training)[0]
    return evaluate
