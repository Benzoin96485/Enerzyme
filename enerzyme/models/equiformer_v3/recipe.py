"""Bridge for validating the bundled attention program inside EquiformerV3."""

from pathlib import Path

from torch import nn

from ..mp.recipe import build_recipe, load_recipe


class RecipeAttention(nn.Module):
    """Compile the default graph-attention sublayer and copy its complete state.

    The surrounding TransBlock still supplies the normalization, edge frames,
    envelope, residual and feed-forward paths. Convert before creating the
    optimizer, since this constructs a new set of parameters.
    """

    def __init__(self, layer, *, optimize=True, fuse_edges=True):
        super().__init__()
        if (
            (layer.lmax, layer.mmax, layer.num_heads, layer.attn_value_channels) != (2, 2, 4, 16)
            or layer.activation != "sep-merge_gates2_swiglu"
            or list(layer.grid_resolution_list) != [8, 8]
            or not layer.use_rad_l_parametrization
            or layer.use_add_merge
            or not layer.use_atom_edge_embedding
            or not layer.use_attn_renorm
            or layer.softcap is not None
            or layer.eps != 1e-16
            or any(isinstance(m, nn.Dropout) and m.p for m in layer.modules())
        ):
            raise ValueError("RecipeAttention requires the default EquiformerV3 attention settings")
        spec = load_recipe(Path(__file__).parents[2] / "config/recipes/equivariant_attention.yaml")
        program = build_recipe(spec, optimize=optimize, fuse_edges=fuse_edges)
        self.fn = program.blocks[0].fn.to(layer.alpha_dot)
        self.spec = program.recipe_spec
        self.plan = program.recipe_plan
        # Check all buffers too, including grid transforms and degree indices.
        state = layer.state_dict()
        mapping = {self.native_name(k): k for k in self.state_dict()}
        if state.keys() != mapping.keys():
            raise ValueError(f"unmatched attention keys {state.keys() ^ mapping.keys()}")
        self.load_state_dict({mapping[name]: value for name, value in state.items()}, strict=True)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(layer.get_parameter(self.native_name(name)).requires_grad)
        self.train(layer.training)

    @staticmethod
    def native_name(name):
        name = name.removeprefix("fn.op_")
        if name == "alpha_dot.weight":
            return "alpha_dot"
        if name == "gated.expand_index":
            return "rad_func.expand_index"
        return name

    def forward(
        self,
        x,
        source_atomic_numbers,
        target_atomic_numbers,
        edge_distance,
        edge_index,
        edge_envelope_weight=None,
        rotation=None,
    ):
        if rotation is None or edge_envelope_weight is None:
            raise ValueError("RecipeAttention requires the edge rotation and envelope")
        _, projected = self.fn(
            edge_distance,
            edge_envelope_weight,
            x[:, 0],
            None,
            (x,),
            None,
            edge_index[1],
            edge_index[0],
            x.shape[0],
            None,
            None,
            edge_index.shape[1],
            None,
            None,
            source_atomic_numbers,
            target_atomic_numbers,
            rotation.wigner,
            rotation.wigner_inv,
        )
        return projected
