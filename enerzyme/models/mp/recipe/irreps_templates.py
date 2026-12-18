"""Shared angular inputs and radial projections for flat irrep interactions."""

from torch import nn

from .lower import lower


def make_spec(core, cutoff, blocks, *, channels, state, output_state, **options):
    """A standalone program carries each distinct flat layout in a typed slot."""
    if cutoff is None:
        from ...presets import default_params

        cutoff = default_params(core.architecture)[0]["cutoff_sr"]
    return dict(
        schema=2,
        vectors=False,
        edge_convention=core.requires.edge_convention,
        cutoff=cutoff,
        num_rbf=core.num_rbf,
        channels=channels,
        blocks=blocks,
        schedule=list(blocks),
        state=state,
        output_state=output_state,
        **options,
    )


def harmonics(layout):
    from e3nn import o3

    if layout == o3.Irreps.spherical_harmonics(layout.lmax, p=-1):
        return ["sh", "irreps_harmonics", layout.lmax] if layout.lmax else ["sh", "ones", "rbf"]
    if layout == o3.Irreps.spherical_harmonics(layout.lmax, p=1):
        return ["sh", "irreps_so3_harmonics", layout.lmax]
    raise ValueError("recipe requires consecutive spherical harmonics with natural parity or all even labels")


def radial(ops, paths, profile, path):
    """Expose the first affine to grouping, even for variable-depth profiles."""
    source = "rbf"
    hidden = 0
    for i, layer in enumerate(profile.net):
        if isinstance(layer, nn.Linear):
            hidden += 1
            label = "weights" if i == len(profile.net) - 1 else f"r{hidden}"
            ops.append([label, "linear", source, dict(width=layer.out_features, init="torch")])
        elif isinstance(layer, nn.LayerNorm):
            label = f"rn{hidden}"
            ops.append([label, "layer_norm", source])
        elif isinstance(layer, nn.SiLU):
            label = f"a{hidden}"
            ops.append([label, "silu", source])
        else:
            raise ValueError(f"unsupported radial layer {type(layer).__name__}")
        paths[label] = f"{path}.net.{i}"
        source = label
    if profile.offset is not None:
        # A standalone linear owns both the final weight and bias. Presets
        # with a separate offset bind it just before the tensor product.
        paths["offset"] = path + ".offset"


def lower_products(program, inputs, paths):
    # A scalar x Y_l rewrite consumes just its own weight-free tensor product.
    if any(op.kind == "scalar_tp_sum" for op in program.ops):
        live = {op.name for op in program.ops}
        paths = {k: v for k, v in paths.items() if not k.endswith("message") or k in live}
    return lower(program, inputs, True, bindings=paths, functional_activations=True)
