"""Source obligations for original-edge harmonics and packed copy lengths."""

from e3nn import o3
import torch
from torch import nn

from ..equivariant.e3nn.moments import SmoothLength, valid_smoothing
from .irreps import _layout
from .moments import ShiftedLayerNorm


ASSUMPTION = (
    "Use the XequiNet XEmbedding contract (23b902de), co-transformed original directed edges "
    "and offsets, and the same cyclic y,z,x basis for the entire packed tower. The external "
    "implementation must implement the stated contracts. No dense or tiled MD shortcuts."
)


def _expect(condition, message):
    if not condition:
        raise ValueError(message)


def provider(layer, spec):
    """Review the angular basis, endpoints and scalar providers together."""
    from e3nn.o3._spherical_harmonics import _spherical_harmonics
    from xequinet.nn.o3layer import Int2c1eEmbedding
    from xequinet.nn.rbf import (CosineCutoff, ExponentialBernstein, ExponentialCutoff,
                                 GaussianSmearing, PolynomialCutoff, SphericalBesselj0)
    from xequinet.nn.xpainn import XEmbedding

    embedding = layer.embedding
    harmonics = embedding.sph_harm
    layout = embedding.edge_irreps
    _expect(type(embedding) is XEmbedding and type(embedding.node_lin) is nn.Linear
            and type(embedding.int2c1e) is Int2c1eEmbedding
            and type(embedding.cutoff_fn) in (CosineCutoff, PolynomialCutoff, ExponentialCutoff)
            and type(embedding.rbf) in (GaussianSmearing, SphericalBesselj0, ExponentialBernstein)
            and embedding.node_lin.out_features == spec["channels"] == embedding.node_dim
            and layer.num_rbf == spec["num_rbf"], "Unexpected XequiNet species or radial embedding.")
    function = harmonics.sph_func
    canonical = function is _spherical_harmonics
    if isinstance(function, torch.jit.ScriptFunction):
        # Scripting the same function twice can yield distinct Python handles.
        reference = torch.jit.script(_spherical_harmonics)
        canonical = (function.qualified_name == reference.qualified_name
                     and function.code == reference.code)
    _expect(all(k == v for k, v in layer._name_mapping.items()) and type(harmonics) is o3.SphericalHarmonics
            and canonical and harmonics._lmax == layout.lmax
            and harmonics._is_range_lmax == (harmonics._ls_list == list(range(layout.lmax + 1)))
            and harmonics.normalize and harmonics.normalization == "component"
            and harmonics.irreps_in == o3.Irreps("1o")
            and harmonics.irreps_out.simplify() == layout.simplify()
            and all(ir.p == (-1) ** ir.l for _, ir in layout)
            and harmonics._ls_list == [ir.l for m, ir in layout for _ in range(m)]
            and layout.simplify() == o3.Irreps(spec["embedding_inputs"]["edge_harmonics"]["irreps"]).simplify(),
            "The XequiNet spherical harmonics must use the declared natural-parity layout.")


def full_edges(core, spec, programs):
    # The cyclic change of axes conjugates every irrep by the same rotation.
    # It cancels at scalar outputs. A second, laboratory-frame angular input
    # or an exposed vector output would require an explicit change of basis.
    _expect(core.requires.edge_set == spec.get("edge_set") == "lr"
            and core.requires.edge_convention == spec["edge_convention"] == "receiver_i"
            and all(k == v for k, v in core._name_mapping.items())
            and spec.get("window_input") == "edge_envelope_weight" and not spec["vectors"]
            and set(spec.get("embedding_inputs", ())) == {"edge_harmonics"}
            and not spec.get("output_features") and spec.get("output_state", "x") == "x"
            and not core.requires.topology and not core.requires.rotations and not core.requires.harmonics
            and all(set(p.fixed_inputs) <= {"edge_harmonics", "window"} for p in programs.values()),
            "The full-edge contract requires scalar readout and a single angular basis.")


def _norm(norm, layout, smoothing):
    _expect(type(norm) is o3.Norm and norm.squared == (smoothing is not None)
            and norm.irreps_in == layout.simplify()
            and (smoothing is None or valid_smoothing(smoothing)), "Unexpected packed norm layout or smoothing.")


def _scalars(index, layout):
    expected = [k for (_, ir), sl in zip(layout, layout.slices()) if ir.is_scalar()
                for k in range(sl.start, sl.stop)]
    _expect(index.dtype == torch.long and not index.is_meta and index.detach().cpu().tolist() == expected,
            "Packed normalization may center only the declared even scalars.")


def inline(op, program, module):
    """Guard against editing the post-lowering normalization or scalar indices."""
    layout = _layout(program.ports[op.inputs[0]])
    radius = op.literal.get("smoothing")
    if op.kind == "irreps_norm":
        _norm(module, layout, radius)
        return
    _expect(type(module) is ShiftedLayerNorm and module.smoothing == radius
            and module.offset == op.literal.get("offset", 0.)
            and module.component_shift == op.literal.get("component_shift", 0.),
            "The packed layer normalization differs from its source shifts.")
    _norm(module.norm, layout, radius if not module.offset else None)
    _scalars(module.scalar_index, layout)


def named(core, spec):
    """Check the historical optional adapter without running an external model."""
    from e3nn.nn import BatchNorm
    from xequinet.nn.o3layer import EquivariantDot, EquivariantLayerNorm, Invariant
    from xequinet.nn.output import NegGradOut
    from xequinet.nn.xpainn import XPainnMessage, XPainnUpdate

    from ...layers import ForceLayer, XPaiNNEmbeddingLayer
    from ...presets.xpainn import XPaiNNCore, XPaiNNBlock, XPaiNNHead, XPaiNNEmbed, _SmoothLayerNorm
    from .bind_xpainn import _ACTIVATIONS, _shift

    _expect(type(core) is XPaiNNCore and type(core.embed) is XPaiNNEmbed
            and type(core.head) is XPaiNNHead and type(core.head.output) is NegGradOut
            and core.gradient_output and tuple(map(type, core.post_sequence)) == (ForceLayer,)
            and [m for m in core.pre_sequence if type(m) is XPaiNNEmbeddingLayer] == [core.embed._provider]
            and len(core.blocks) == len(spec["schedule"]) and core.schedule == list(range(len(core.blocks))),
            "Expected the scalar XPaiNN energy pipeline and one final coordinate gradient.")
    head = core.head.output.out_mlp
    _expect(type(head) is nn.Sequential and len(head) == 3 and type(head[0]) is type(head[2]) is nn.Linear
            and type(head[1]) in (*_ACTIVATIONS, nn.Identity) and head[2].out_features == 1,
            "Expected an atomwise scalar XPaiNN output MLP.")
    layout = core.embed.embedding.edge_irreps

    def length(norm, options):
        _expect((type(norm) is Invariant and not norm.squared or type(norm) is SmoothLength)
                and _shift(norm) == options, "The packed length differs from the declared shifts.")
        _norm(norm.invariant, layout, options.get("smoothing"))

    for key, block in zip(spec["schedule"], core.blocks, strict=True):
        message, update = block.message, block.update
        _expect(type(block) is XPaiNNBlock and type(message) is XPainnMessage and type(update) is XPainnUpdate
                and type(update.equidot) is EquivariantDot and type(update.dot_lin) is nn.Linear
                and type(update.update_U) is type(update.update_V) is o3.Linear
                and all(m.irreps_in == m.irreps_out == layout for m in (update.update_U, update.update_V)),
                "Unverified XPaiNN moment projections.")
        ops = {op[0]: op[-1] for op in spec["blocks"][key]["ops"] if isinstance(op[0], str)}
        length(update.invariant, ops["length"])
        for name, owner in (("message", message), ("update", update)):
            _expect(owner.edge_irreps == layout and type(owner.rsh_conv) is o3.ElementwiseTensorProduct,
                    "The gate must preserve complete irrep copies.")
            kind, norm = type(owner.norm), owner.o3norm
            if kind is nn.LayerNorm:
                options = ops[name + "_moments"]
                expected = _SmoothLayerNorm if "smoothing" in options else EquivariantLayerNorm
                _expect(type(norm) is expected, "The angular normalization differs from the scalar path.")
                if expected is _SmoothLayerNorm:
                    _expect(norm.invariant.offset == 0., "Expected unshifted squares for the smooth RMS.")
                _scalars(norm.scalar_index, layout)
                length(norm.invariant, options)
            else:
                _expect((kind is nn.BatchNorm1d and type(norm) is BatchNorm and norm.irreps == layout)
                        or (kind is nn.Identity and type(norm) is nn.Identity), "Unsupported packed normalization.")
