"""Turn a gather followed immediately by an angular sum into a batched product.

The key is the ordered edge pair, not the neighbor atom. Two periodic
images can share an atom and still occupy different columns.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
import math
import operator

import torch
from torch import fx

from ..backend_precision import full_precision_matmul
from ..equivariant.product_sum import decline_product
from ..graph import receiver_csr
from .directional import _contract


def _safe(x, degree):
    # Avoid 0 * inf on excluded pairs, or overflow in a reordered sum.
    with torch.no_grad():
        limit = math.sqrt(torch.finfo(x.dtype).max / (2 * degree))
        low, high = torch.aminmax(x)
        return bool(((low >= -limit) & (high <= limit)).item())


def _packed_contract(layer, messages, angular, radial, target, orders, channels, packed):
    from ...gemnet.layers import BilinearAggregate

    basis, slot = packed
    # An overridden reduction can inspect or modify individual tuple rows.
    # Preserve its original input even if replaced after calibration.
    if (type(layer) is not BilinearAggregate or messages.shape != (slot.numel(), channels)
            or layer.emb_in != channels or layer.weight.shape[0] != channels
            or radial.shape != (slot.numel(), orders * layer.weight.shape[1])
            or messages.dtype != basis.dtype or not _safe(messages, basis.shape[-1])):
        decline_product()
    return layer(messages, None, target, angular, radial.unflatten(1, (-1, orders)), radial.shape[0], packed=packed)


@dataclass(frozen=True)
class AngleTable:
    angular: int
    source: int | None
    target: int
    receiver: int | str | None
    orders: int
    channels: int
    calls: int = 1

    def workspace(self, nodes, edges, paths, size):
        # pack_triplet_angles bounds N*K*K by 4*(T+E), even for a changed
        # degree distribution. Count both dense operands and the output,
        # the selected rows, CSR, scatter indices and the uniqueness check.
        slots = math.isqrt(nodes * 4 * (edges + paths))
        # Tied steps reuse the angle matrix, but each step can retain its
        # own packed messages, batched product and selected output rows.
        matrix = 4 * (edges + paths) * self.orders
        per_call = self.channels * (slots * (self.orders + 1) + edges * self.orders)
        indices = 8 * (3 * nodes + 8 * edges + 5 * paths) + 4 * (edges + paths)
        return size * (matrix + self.calls * per_call) + indices

    def prepare(self, ctx, extra, incoming=None):
        from ...gemnet.layers import pack_triplet_angles

        angular, target = extra[self.angular], extra[self.target]
        source = incoming if self.source is None else extra[self.source]
        receiver = ctx.receiver
        if isinstance(self.receiver, int):
            receiver = extra[self.receiver]
        elif self.receiver is not None:
            receiver = ctx.cache["recipe_input", self.receiver]
        key = ("angle_matrix", receiver, target, source, angular)
        if key in ctx.cache:
            return ctx.cache[key]
        if (not target.numel() or not receiver.numel() or angular.shape != (target.numel(), self.orders)
                or angular.dtype not in (torch.float32, torch.float64)
                or (angular.dtype == torch.float32 and not full_precision_matmul())):
            decline_product()
        csr = receiver_csr(receiver, ctx.num_nodes)
        packed = pack_triplet_angles(angular, target, source, receiver, csr, validate=True)
        if packed is None or not _safe(angular, packed[0].shape[-1]):
            decline_product()
        ctx.cache[key] = packed
        return packed


def _match(fn, view, name):
    """Only fuse direct typed ports, on a single homogeneous receiver graph."""
    names = fn.meta.get("enerzyme_extra_inputs", ())

    def port(x, key):
        return (key in names and isinstance(x, fx.Node) and x.op == "call_function"
                and x.target is operator.getitem and x.args == (extra, names.index(key)))

    graph = deepcopy(fn.graph)
    extra = next((n for n in graph.nodes if n.op == "placeholder" and n.target == "extra"), None)
    if extra is None:
        return
    for node in graph.nodes:
        if node.op != "call_function" or node.target is not _contract:
            continue
        layer, gather, angular, radial, target, orders = node.args
        if (gather.op != "call_method" or gather.target != "index_select" or gather.args[1] != 0
                or len(gather.users) != 1):
            continue
        rows = gather.args[2]
        if view is None:
            if (rows.op != "placeholder" or rows.target != "incoming" or not port(angular, "angular")
                    or not port(target, "triplet_target")):
                continue
            source = receiver = None
            angle = "angular"
        else:
            angle = name + "_angular"
            if (not port(rows, name + "_source") or not port(target, name + "_target")
                    or not port(angular, angle)):
                continue
            source = names.index(name + "_source")
            receiver = view["target"] + "_receiver"
            if receiver in names:
                receiver = names.index(receiver)
        with graph.inserting_before(node):
            matrix = graph.call_function(operator.getitem, (extra, -1))
        node.target = _packed_contract
        node.args = layer, gather.args[0], angular, radial, target, orders, node.meta["message_channels"], matrix
        graph.erase_node(gather)
        graph.lint()
        table = AngleTable(names.index(angle), source, target.args[1], receiver, orders, node.meta["message_channels"])
        return fx.GraphModule(fn, graph), table, node.name


def angle_choice(reference, spec, calls):
    """Schedule one shared table. Keep the untouched graph as a separate control."""
    views = [(k, v) for k, v in spec.get("angle_views", {}).items() if v["source"] == v["target"]]
    if not spec.get("angle_views") and spec.get("triplets", {}).get("kind") == "receiver":
        views.append((None, None))
    if len(views) != 1:
        return
    name, view = views[0]
    code, sites = [], []
    rule = "angular_bmm"
    for index, (block, count) in enumerate(zip(reference.blocks, calls, strict=True)):
        match = _match(block.fn, view, name)
        if match is None:
            code.append(block)
            continue
        fn, table, site = match
        code.append(replace(block, fn=fn, angle_table=replace(table, calls=count)))
        sites.append(f"block{index}.{site}:{rule}")
    if sites:
        identity = sha256((reference.key["graph_id"] + "/" + rule + "/v1").encode()).hexdigest()
        # A selected or mirrored view can have a different degree even
        # at the root edge count. Only an unrestricted subset may borrow
        # the root width, and only when it contains every input row.
        edge = spec["edge_views"][view["target"]] if view else {}
        full = not edge.get("mirror") and "limit" not in edge
        return replace(reference, blocks=tuple(code), atomic_products=True, edge_kernel=full,
                       key=dict(graph_id=identity, operations=[rule], sites=sites))
