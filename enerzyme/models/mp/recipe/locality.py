"""Check receiver locality, then recompute one full neighborhood tile at a time."""

from copy import copy

import torch
from torch import nn

from ... import layers as L
from ...layers.gradient import _terminal_force
from ..basis.envelope import PolynomialEnvelope
from ..core import ComposableCore
from ..fusion import LayerPlan
from ..graph import receiver_csr, receiver_tile_ranges
from ..nn.recompute import tile_checkpoint
from .ir import check_recipe
from .model_symmetry import _standard, analyze_model
from .preservation import analyze_rewrites, require_rewrites
from .symmetry import require_symmetry


# Only rowwise operators with no implicit dependence on other rows.
_ROW = set("""
    linear linear_no_bias silu add mul scale
    split split_widths concat irreps_harmonics irreps_unpack weighted_channels
    channel_product
""".split())


def _need(ok, why):
    if not ok:
        raise ValueError(f"Cannot tile local energies ({why}).")


def _local_schedule(spec, pair):
    """Node carried across steps is either raw or depends on its own incoming edges.

    Every edge value belongs to its own receiver. Only a raw node can be
    gathered as a sender. A receiver gather may read a reduced node.
    """
    state, programs = check_recipe(spec)
    _need(set(spec) <= {"schema", "edge_convention", "vectors", "channels", "num_rbf",
                       "cutoff", "blocks", "schedule", "embedding_inputs", "state",
                       "output_state", "output_field"}
         and spec["edge_convention"] == "receiver_i" and not spec["vectors"], "unsupported core options")
    _need(spec.get("embedding_inputs", {}) == ({"edge_embedding": "C"} if pair else {}),
         "unsupported inputs")
    output = state[spec.get("output_state", "x")]
    _need(output.domain == ("edge" if pair else "node") and output.irrep == "0e"
         and spec.get("output_field", "atom_feature") == ("edge_feature" if pair else "atom_feature"),
         "unexpected head")
    dependent = set()
    for step, name in enumerate(spec["schedule"]):
        p = programs[name]
        _need(p.cutoff is None and p.sphere is None
             and p.fixed_inputs == (("edge_embedding",) if pair else ())
             and all(x.domain in {"node", "edge"} for x in p.ports.values()), "external input / graph")
        for op in p.ops:
            src = {p.ports[x].domain for x in op.inputs}
            dst = {p.ports[x].domain for x in op.outputs}
            bad = f"unproved at step {step} {name}.{op.outputs[0]} ({op.kind})"
            if op.kind in ("sender", "receiver"):
                _need(src == {"node"} and dst == {"edge"}, bad)
                _need(op.kind == "receiver" or dependent.isdisjoint(op.inputs), bad + ": reads aggregated sender")
            elif op.kind == "sum_receiver":
                _need(src == {"edge"} and dst == {"node"}, bad)
                dependent.update(op.outputs)
            elif op.kind == "softmax_receiver":
                _need(src == dst == {"edge"}, bad)
            else:
                _need(op.kind in _ROW and len(src | dst) == 1, bad)
                if not dependent.isdisjoint(op.inputs):
                    dependent.update(op.outputs)
        dependent = {key for key, value in zip(state, p.returns, strict=True) if value in dependent}


def require_center_local(model):
    """Reject a pipeline unless every atomic energy uses only its own receiver edges.

    Check the declared operators, source pipeline and actual lowering together.
    The evidence applies to the current standard modules and static plan.
    """
    _need(isinstance(model, ComposableCore) and _terminal_force(model) is not None,
          "expected a static recipe ending in Force")
    pre, post, g = model.pre_sequence, model.post_sequence, model.requires
    plan = getattr(model, "layer_plan", None)
    _need(plan is None or type(plan) is LayerPlan and not plan.pairs and plan.policy is None
          and plan.receiver_plan is None, "use a static layer plan without dynamic policies or other tiling")
    _need(not getattr(model, "_precision_radial", False)
         and getattr(model, "_precision_after_geometry", None) is None
         and getattr(model, "precision_input_dtype", None) is None, "mixed precision regions")
    _need(len(pre) == 4, "unsupported preprocessing")
    pair = type(pre[-1]) is L.PairChemicalRadialLayer
    basis = pre[2]
    radial = (type(basis) is L.GaussianRBFLayer and basis.flavor == "SchNet" or
              type(basis) is L.BesselRBFLayer and basis.flavor == "nequip" and basis.cutoff_fn is None
              and type(basis.envelope) is PolynomialEnvelope)
    _need(tuple(map(type, pre[:2])) == (L.DistanceLayer, L.RangeSeparationLayer)
          and type(pre[-1]) is (L.PairChemicalRadialLayer if pair else L.RandomAtomEmbedding)
          and not pre[1].include_self and pre[1].cutoff_fn is None
          and radial and not basis.apply_cutoff_fn, "unsupported preprocessing")
    readers = (L.EdgeReadout, L.EdgeEnergyReduceLayer) if pair else (L.SimpleReadout,)
    _need(tuple(map(type, post[:-2])) in (readers, readers + (L.AtomicAffineLayer,))
         and type(post[-2]) is L.EnergyReduceLayer
         and post[0].shallow_ensemble_size == 1
         and post[0].ordered_output_fields == (["Eij"] if pair else ["Ea"])
         and post[-2]._input_fields == {"Ea", "batch_seg", "N", "Za"}
         and post[-2].accumulation_precision == "native" and not post[-2].include_affines,
         "unsupported postprocessing")
    _need(g.edge_set == "sr" and g.edge_convention == "receiver_i" and not g.path_triplets
         and not g.topology and not g.optional_fields and set(g.fields) <= {"edge_embedding"},
         "unsupported graph")
    for layer in [*pre, model, *post]:
        remap = {k: v for k, v in layer._name_mapping.items() if k != v}
        want = ({"Dij": "Dij_lr", "vij": "vij_lr"} if layer is pre[0] else
                {"idx_i_lr": "idx_i", "idx_j_lr": "idx_j"} if layer is pre[1] else {})
        _need(remap == want and not any(getattr(layer, flag, False) for flag in
             ("train_only", "eval_only", "test_only", "test_exclude")), "remapping or conditional execution")
    for m in model.modules():
        _need(_standard(m) and not isinstance(m, (nn.modules.batchnorm._BatchNorm,
             nn.modules.dropout._DropoutNd, nn.Softmax)), "custom, stochastic or batch-dependent module")
        if isinstance(m, nn.Embedding):
            _need(m.max_norm is None and not m.scale_grad_by_freq and not m.sparse,
                 "embedding renormalization or frequency-dependent / sparse gradient")
    _need(not any(b.requires_grad for b in model.buffers()), "trainable buffer")
    _need(not any(p._backward_hooks or getattr(p, "_post_accumulate_grad_hooks", None)
                 for p in model.parameters()), "per-tile parameter hooks")
    binding = getattr(model, "block_recipe", None)
    if binding is not None:
        # A single program must include all pair updates and the full seed.
        # The binding and live owners are checked against source below.
        spec = binding["template"]
        _need(pair and spec["schedule"] == [binding.get("interaction_program")]
              and "interaction_ports" in binding, "incomplete pair program")
    else:
        spec = getattr(model, "recipe_spec", None)
        _need(spec, "missing typed recipe")
    _local_schedule(spec, pair)
    source = copy(model)
    source.layer_plan = None  # Check the source separately from its lowering.
    report = analyze_model(source)
    _need(not report.get("unsupported") and {"E", "Fa"} <= report["outputs"].keys(),
         report.get("unsupported") or "unverified source pipeline")
    require_symmetry(report, "rotation", "inversion", "translation", "permutation")
    require_rewrites(analyze_rewrites(model, layers=plan))


def _validate_batch(batch):
    required = {"Ra", "Za", "idx_i", "idx_j", "batch_seg", "N"}
    _need(isinstance(batch, dict) and required <= batch.keys() <= required | {"offsets", "cell", "Q", "S"},
          "pass only raw graph fields with Cartesian offsets")
    x, i, j = batch["Ra"], batch["idx_i"], batch["idx_j"]
    offsets = batch.get("offsets")
    _need("cell" not in batch or "offsets" in batch, "a cell alone cannot determine edge offsets")
    _need(all(torch.is_tensor(v) for v in (x, i, j, batch["Za"], batch["batch_seg"]))
          and x.ndim == 2 and x.shape[1] == 3 and len(x) > 0 and x.dtype in (torch.float32, torch.float64)
          and i.shape == j.shape and i.ndim == 1 and i.dtype == j.dtype == torch.long
          and batch["Za"].shape == batch["batch_seg"].shape == (len(x),)
          and all(t.device == x.device for t in batch.values() if torch.is_tensor(t))
          and ("offsets" not in batch or torch.is_tensor(offsets)
               and offsets.dtype == x.dtype and offsets.shape == (len(i), 3)),
          "incompatible raw graph fields")
    # The checkpoint takes independent partial derivatives. A hook can
    # modify the native Force VJP, and a live image expression can hide
    # an additional path from the energy to the same coordinates.
    _need(not x._backward_hooks, "coordinate gradient hook")
    _need(offsets is None or not offsets.requires_grad, "use constant image offsets")
    if i.numel():
        valid = (i >= 0) & (i < len(x)) & (j >= 0) & (j < len(x))
        _need(valid.all().item(), "edge indices outside the atom table")
    _need(not torch.is_autocast_enabled(x.device.type) and not x.is_inference()
          and not (x.is_cuda and torch.cuda.is_current_stream_capturing()), "use eager full precision")


def local_energy_forces(model, batch, *, tile_edges):
    """Compute differentiable atom energies, totals and forces in whole neighborhoods.

    Use a training model with an audited short-range recipe and a static
    layer plan. Pass raw graph fields with fixed offsets. Keep parameters, buffers,
    training mode, input tensors and the plan unchanged through backward.
    A single receiver with more than ``tile_edges`` neighbors stays intact.
    Unsupported graphs raise ValueError before training. This is a separate
    execution interface because only Ea, E and Fa are returned.
    """
    _need(type(tile_edges) is int and tile_edges > 0, "use a positive tile_edges budget")
    _need(not torch.compiler.is_compiling() and torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
          and model.training and not getattr(model, "_is_replica", False), "use eager training with gradients")
    _validate_batch(batch)
    require_center_local(model)
    plan = getattr(model, "layer_plan", None)
    reduce = model.post_sequence[-2]
    readout_position = len(model.post_sequence) - 2

    def partial(data):
        fields, start, stop = data
        if not model.training or getattr(model, "layer_plan", None) is not plan:
            raise RuntimeError("Local energy execution changed during recomputation.")

        def select(state):
            # A view pins the entire per-atom table for every tile until
            # concatenation. Retain only the chosen receivers.
            return state["Ea"][start:stop].clone()

        # tile_checkpoint calls us first without recording the tape. Record
        # the mixed derivatives only when replaying this tile in backward.
        keep = torch.is_grad_enabled()
        with torch.enable_grad():
            ea = model(fields, _readout=(reduce, readout_position, select))
            x = fields["Ra"]
            g = torch.autograd.grad(ea.sum(), x, create_graph=keep, allow_unused=True)[0] if ea.requires_grad else None
        # Every neighbor receives a force, including atoms outside this tile.
        return ea, -g if g is not None else torch.zeros_like(x)

    evaluate = tile_checkpoint(partial, model)
    x = batch["Ra"]
    if not x.requires_grad:
        x = x.detach().requires_grad_()
    _, ptr, order = receiver_csr(batch["idx_i"], len(x))
    ptr = ptr.tolist()
    atoms = []
    forces = 0
    for start, stop in receiver_tile_ranges(ptr, tile_edges):
        rows = order[ptr[start]:ptr[stop]]
        fields = dict(batch, Ra=x)
        for name in ("idx_i", "idx_j", "offsets"):
            if name in fields:
                fields[name] = fields[name].index_select(0, rows)
        ea, force = evaluate((fields, start, stop))
        atoms.append(ea)
        forces = forces + force
    # A loss sees the global E and F. Squaring per-tile forces instead
    # would drop cross terms between neighborhoods sharing atoms.
    result = reduce(dict(batch, Ea=torch.cat(atoms)))
    return dict(Ea=result["Ea"], E=result["E"], Fa=forces)
