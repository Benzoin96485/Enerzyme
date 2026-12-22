"""Explicit native-to-recipe parameter maps for both frame networks."""


def copy_frame_layers(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(name)) for name, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    environment = recipe.blocks[0].fn
    copy(native.embed.radial.net[0], environment.op_basis)
    copy(native.embed.radial.net[2], environment.op_filter)
    copy(native.embed.lse.structure.mix[0], environment.op_projected)
    copy(native.embed.lse.lin, environment.op_pair.lin)
    for index, block in enumerate(native.blocks, 1):
        fn = recipe.blocks[index].fn
        embed = block.message.embed
        if hasattr(fn, "op_normalized"):
            copy(embed.norm, fn.op_normalized)
        copy(embed.x_proj[0], fn.op_node_hidden)
        copy(embed.x_proj[2], fn.op_node_proj)
        copy(embed.rbf_proj, fn.op_rbf_proj)
        copy(embed.dir_proj[0], fn.op_edge_hidden)
        copy(embed.dir_proj[2], fn.op_edge_proj)
        transition = block.transition
        copy(transition.vec_proj, fn.op_projection)
        copy(transition.mix[0], fn.op_mix)
        copy(transition.mix[2], fn.op_mixed)
        if transition.frame_reduce is not None:
            copy(transition.frame_reduce, fn.op_length)
    return pairs
