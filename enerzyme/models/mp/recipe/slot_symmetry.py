"""Check the live geometry, slot layouts and masked attention of BiKNN programs."""

from e3nn import o3
from torch import nn

from ...allscaip.equivariant_input import EquivariantInputBlock, _irreps_mid_from_sh
from ...allscaip.graph_preprocess import AllScAIPGraphHParams
from ...allscaip.neighborhood_attention import DirectionalAttention
from ...allscaip.node_attention import NodeAttention, RadialAttention
from ...allscaip.smearing import SiLUSmearing
from .residual import ChannelScale
from .sparse_symmetry import _check, _linear, _tensor_product


def geometry_contract(layer):
    params, smearing = layer.params, layer.distance_map
    if type(params) is not AllScAIPGraphHParams or params.use_padding or params.pbc:
        return False
    if params.distance_function == "silu":
        return (type(smearing) is SiLUSmearing and type(smearing.act) is nn.SiLU
                and _linear(smearing.fc1, 2, params.edge_distance_expansion_size))
    return smearing is None and params.distance_function in ("gaussian", "sigmoid", "linear_sigmoid")


def _angular(layer, op, pipeline):
    width, degree, copies = op.literal
    harmonics = o3.Irreps.spherical_harmonics(degree)
    layout = _irreps_mid_from_sh(degree, copies)
    _check(type(layer) is o3.FullyConnectedTensorProduct and layer.internal_weights, op.name)
    _tensor_product(layer, (o3.Irreps(f"{width}x0e"), harmonics, layout),
                    [(0, d, d, "uvw", True) for d in range(degree + 1)], op.name)
    if pipeline.named is not None:
        source = pipeline.core.embed.input_block
        _check(type(source) is EquivariantInputBlock
               and source.scalar_blocks == tuple((mul, ir.dim) for mul, ir in layout), op.name + " degree split")


def _attention(layer, op, inline):
    opt = op.literal
    width, heads = opt["hidden_size"], opt["attn_num_heads"]
    methods = {"qkv_projection", "scaled_dot_product_attention", "get_node_attention_mask",
               "_tiled_attention", "apply_frequency_embedding"}
    _check(not methods.intersection(vars(layer)) and layer.attn_num_heads == heads
           and layer.attn_dropout == opt["atten_dropout"]
           and all(_linear(projection, width, width) for projection in (
               layer.attn_in_proj_q, layer.attn_in_proj_k, layer.attn_in_proj_v, layer.attn_out_proj)), op.name)
    if op.kind == "slot_attention":
        repeats = opt["freequency_list"]
        size = sum(n * (2 * degree + 1) for degree, n in enumerate(repeats))
        _check(type(layer) is DirectionalAttention and layer.reverse == opt["reverse"]
               and layer.repeating_dimensions_list == list(repeats) and layer.rep_dim_len == len(repeats)
               and layer.padding_size == -size % 8, op.name + " harmonic layout")
    else:
        # Named bindings call the radial part of NodeAttention. The skip
        # and normalization have separate instructions in the source.
        _check(type(layer) is (RadialAttention if inline else NodeAttention) and layer.num_heads == heads
               and layer.use_sincx_mask == opt["use_sincx_mask"]
               and (layer.radial_weight.shape == (heads, opt["attn_num_freq"])
                    if layer.use_sincx_mask else layer.radial_weight is None), op.name + " radial bias")


def check(program, pipeline, name, index):
    inline = pipeline.named is None
    for op in program.ops:
        if op.kind == "learned_scale":
            weight = pipeline.bound_operand(name, index, op, parameter=True)
            if inline:
                _check(type(weight) is ChannelScale, op.name)
                weight = weight.weight
            _check(type(weight) is nn.Parameter and weight.shape == (), op.name + " scalar")
        elif op.kind == "slot_invariants":
            _angular(pipeline.bound_operand(name, index, op), op, pipeline)
        elif op.kind in ("slot_attention", "sinc_attention"):
            _attention(pipeline.bound_operand(name, index, op), op, inline)
