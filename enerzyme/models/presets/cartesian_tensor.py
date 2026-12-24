"""Cartesian tensor and atomic cluster expansion presets."""

from __future__ import annotations

from typing import List, Literal, Optional, Sequence, Union

from ..mp.core import ComposableCore
from ..mp.graph import GraphRequires, HarmonicsRequest
from ..mp.head import FeatureHead


def camp(
    dim_embedding: int = 33,
    max_Za: int = 94,
    cutoff_sr: float = 5.0,
    preset: Optional[str] = "water",
    max_v: Optional[int] = None,
    num_layers: Optional[int] = None,
    max_chebyshev_degree: Optional[int] = None,
    envelope_p: Optional[int] = None,
    radial_mlp_hidden_layers: Optional[Sequence[int]] = None,
    avg_num_neighbors: Optional[float] = None,
    output_mlp_hidden_layers: Optional[Sequence[int]] = None,
    atomic_numbers: Optional[Sequence[int]] = None,
    built_layers=None,
) -> ComposableCore:
    """Atomic and hyper moments of projected edge gates, with scalar taps."""
    from ..camp.moment import CAMPEmbed, CAMPLayer, channel_mixes
    from ..camp.presets import resolve_camp_preset
    from ..camp.radial import legacy_radial_keys
    from ..camp.rules import atomic_paths
    from ..layers.camp_radial import CAMPRadialLayer
    from ..mp.radial_stack import build_radial_stack, producer, register_radial_inputs

    spec = resolve_camp_preset(
        preset,
        max_v=max_v,
        num_layers=num_layers,
        max_chebyshev_degree=max_chebyshev_degree,
        envelope_p=envelope_p,
        radial_mlp_hidden_layers=radial_mlp_hidden_layers,
        avg_num_neighbors=avg_num_neighbors,
        output_mlp_hidden_layers=output_mlp_hidden_layers,
    )
    if int(dim_embedding) < 1:
        raise ValueError(f"dim_embedding must be >= 1, got {dim_embedding}")
    if float(cutoff_sr) <= 0:
        raise ValueError(f"cutoff_sr must be positive, got {cutoff_sr}")
    if int(spec["max_v"]) < 0 or int(spec["max_v"]) > 6:
        raise ValueError(f"max_v must lie in 0..6, got {spec['max_v']}")
    if int(spec["num_layers"]) < 1:
        raise ValueError(f"num_layers must be >= 1, got {spec['num_layers']}")
    if int(spec["max_chebyshev_degree"]) < 0:
        raise ValueError(
            f"max_chebyshev_degree must be >= 0, got {spec['max_chebyshev_degree']}"
        )
    if int(spec["envelope_p"]) < 1:
        raise ValueError(f"envelope_p must be >= 1, got {spec['envelope_p']}")
    if float(spec["avg_num_neighbors"]) <= 0:
        raise ValueError(
            f"avg_num_neighbors must be positive, got {spec['avg_num_neighbors']}"
        )
    width = int(dim_embedding)
    rank = int(spec["max_v"])
    depth = int(spec["num_layers"])
    degree = int(spec["max_chebyshev_degree"])
    incoming = [0] + [rank] * (depth - 1)
    counts = tuple(sum(len(atomic_paths(rank, limit, out)) for out in range(rank + 1)) for limit in incoming)
    num_rbf = width * sum(counts)
    radial = producer(built_layers, "rbf")
    if radial is None:
        radial = CAMPRadialLayer(width, max_Za, cutoff_sr)
    pair_tables = isinstance(radial, CAMPRadialLayer)
    if pair_tables:
        if not radial.banks:
            radial.bind_paths(
                counts, degree=degree, envelope_p=spec["envelope_p"],
                hidden=spec["radial_mlp_hidden_layers"], atomic_numbers=atomic_numbers,
            )
        if radial.path_counts != counts or radial.dim_embedding != width or radial.max_Za != max_Za:
            raise ValueError("CAMPRadial path counts, dim_embedding and max_Za must match the CAMP Core")
        atomic_numbers = radial.atomic_numbers
        degree = radial.max_chebyshev_degree
        spec["envelope_p"] = radial.envelope_p
    if getattr(radial, "num_rbf", num_rbf) != num_rbf or getattr(radial, "cutoff_sr", cutoff_sr) != cutoff_sr:
        raise ValueError(f"CAMP needs num_rbf={num_rbf} and cutoff_sr={cutoff_sr} from its radial layer")
    blocks = []
    offset = 0
    for index, count in enumerate(counts):
        # Preserve the initialization order of older stacks and seeded fits.
        pre_mix = channel_mixes(width, incoming[index])
        if pair_tables:
            radial.add_projection(index)
        blocks.append(CAMPLayer(
            n_channels=width, max_v=rank, pre_mix=pre_mix,
            radial_offset=offset, radial_width=count * width,
            max_out_rank=0 if index == depth - 1 else rank,
            residual=index > 0, avg_num_neighbors=spec["avg_num_neighbors"],
        ))
        offset += count * width
    core = ComposableCore(
        CAMPEmbed(width, rank, num_rbf), blocks, FeatureHead("layers"),
        GraphRequires(distances=False, optional_cutoff_values=False),
        builder=build_radial_stack, num_rbf=num_rbf,
        preset=preset, is_camp_core=True, _cpu_force_training_option="cpp.simdlen",
        dim_embedding=width, max_Za=max_Za,
        n_species=max_Za + 1 if atomic_numbers is None else len(atomic_numbers),
        cutoff_sr=cutoff_sr, max_v=rank, num_layers=depth,
        max_chebyshev_degree=degree, envelope_p=spec["envelope_p"], avg_num_neighbors=spec["avg_num_neighbors"],
        output_mlp_hidden_layers=spec["output_mlp_hidden_layers"],
        atomic_numbers=None if atomic_numbers is None else list(atomic_numbers),
        dim_feature_out=width, num_output_blocks=depth, feature_irreps=f"{width}x0e",
        positional_fields=('atom_embedding', 'Za', 'Dij_sr', 'vij_sr', 'idx_i_sr', 'idx_j_sr', 'rbf'),
    )
    legacy = legacy_radial_keys(radial.banks, blocks) if pair_tables else {}
    return register_radial_inputs(core, radial, legacy)


def cace(
    dim_embedding: int = 3,
    cutoff_sr: float = 5.5,
    num_rbf: int = 6,
    preset: Optional[str] = "water",
    lmax: Optional[int] = None,
    max_nu: Optional[int] = None,
    n_radial: Optional[int] = None,
    num_message_passing: Optional[int] = None,
    messages: Optional[str] = None,
    envelope_p: Optional[int] = None,
    avg_num_neighbors: Optional[float] = None,
    readout_hidden: Optional[tuple] = None,
    shared_channels: Optional[bool] = None,
    shared_l: Optional[bool] = None,
    separate_receiver: Optional[bool] = None,
    bchi_layers: Optional[int] = None,
) -> ComposableCore:
    """Cartesian densities, shared invariant contraction and concatenated scalars."""
    from ..cace.blocks import CACEEmbed, CACEBlock
    from ..cace.interaction import parse_messages
    from ..cace.presets import resolve_cace_preset

    spec = resolve_cace_preset(
        preset,
        lmax=lmax,
        max_nu=max_nu,
        n_radial=n_radial,
        num_message_passing=num_message_passing,
        messages=messages,
        envelope_p=envelope_p,
        avg_num_neighbors=avg_num_neighbors,
        readout_hidden=readout_hidden,
        shared_channels=shared_channels,
        shared_l=shared_l,
        separate_receiver=separate_receiver,
        bchi_layers=bchi_layers,
    )
    if int(dim_embedding) < 1:
        raise ValueError(f"dim_embedding must be >= 1, got {dim_embedding}")
    if float(cutoff_sr) <= 0:
        raise ValueError(f"cutoff_sr must be positive, got {cutoff_sr}")
    if int(num_rbf) < 1:
        raise ValueError(f"num_rbf must be >= 1, got {num_rbf}")
    if int(spec["lmax"]) < 0:
        raise ValueError(f"lmax must be >= 0, got {spec['lmax']}")
    if int(spec["n_radial"]) < 1:
        raise ValueError(f"n_radial must be >= 1, got {spec['n_radial']}")
    if int(spec["num_message_passing"]) < 0:
        raise ValueError(
            f"num_message_passing must be >= 0, got {spec['num_message_passing']}"
        )
    if float(spec["avg_num_neighbors"]) <= 0:
        raise ValueError(
            f"avg_num_neighbors must be positive, got {spec['avg_num_neighbors']}"
        )
    if int(spec["envelope_p"]) < 1:
        raise ValueError(f"envelope_p must be >= 1, got {spec['envelope_p']}")
    preset = None if preset is None else str(preset)
    dim_embedding = int(dim_embedding)
    cutoff_sr = float(cutoff_sr)
    num_rbf = int(num_rbf)
    lmax = int(spec["lmax"])
    max_nu = int(spec["max_nu"])
    n_radial = int(spec["n_radial"])
    num_message_passing = int(spec["num_message_passing"])
    messages = parse_messages(spec["messages"])
    envelope_p = int(spec["envelope_p"])
    avg_num_neighbors = float(spec["avg_num_neighbors"])
    readout_hidden = tuple(spec["readout_hidden"])
    shared_channels = bool(spec["shared_channels"])
    shared_l = bool(spec["shared_l"])
    separate_receiver = bool(spec["separate_receiver"])
    bchi_layers = int(spec["bchi_layers"])
    n_channels = dim_embedding * dim_embedding
    norm = avg_num_neighbors ** -0.5

    embed = CACEEmbed(dim_embedding, cutoff_sr, num_rbf, lmax, max_nu, n_radial, envelope_p, separate_receiver)
    n_invariants = embed.n_invariants
    blocks = [
        CACEBlock(
            messages, n_raw=num_rbf, n_radial=n_radial, n_angular=embed.n_angular, n_channels=n_channels,
            n_invariants=n_invariants, lmax=lmax, shells=embed.angular.shells, l_index=embed.angular.l_index,
            cutoff=cutoff_sr, norm=norm, shared_channels=shared_channels, shared_l=shared_l, bchi_layers=bchi_layers,
            mix=embed.mix, symmetrizer=embed.symmetrizer,
        )
        for _ in range(num_message_passing)
    ]
    width = (num_message_passing + 1) * n_radial * n_invariants * n_channels
    return ComposableCore(
        embed, blocks, FeatureHead("concat", include_embedding=True), GraphRequires(),
        # Vectorized CPU kernels can corrupt memory in the density derivatives.
        architecture="cace", is_cace_core=True,
        _cpu_force_training_option="cpp.simdlen", _cpu_force_inference_option="cpp.simdlen",
        _joint_cpu_force_inference=True, _joint_cuda_force_inference=True,
        dim_feature_out=width, feature_irreps=f"{width}x0e",
        preset=preset, dim_embedding=dim_embedding, cutoff_sr=cutoff_sr,
        num_rbf=num_rbf, lmax=lmax, max_nu=max_nu,
        n_radial=n_radial, num_message_passing=num_message_passing, messages=messages,
        envelope_p=envelope_p, avg_num_neighbors=avg_num_neighbors, readout_hidden=readout_hidden,
        shared_channels=shared_channels, shared_l=shared_l, separate_receiver=separate_receiver,
        bchi_layers=bchi_layers, n_channels=n_channels, n_invariants=n_invariants,
        positional_fields=('atom_embedding', 'rbf', 'Dij_sr', 'vij_sr', 'idx_i_sr', 'idx_j_sr', 'cutoff_values_sr'),
    )


def grace(
    max_Za: int = 94,
    dim_embedding: int = 128,
    cutoff_sr: float = 6.0,
    preset: Optional[str] = "1L",
    avg_n_neigh: float = 1.0,
    rms_epsilon: float = 1e-6,
    built_layers=None,
) -> ComposableCore:
    """Recursive ACE order blocks with species-dependent density projection."""
    from ..grace.blocks import GRACEBlock, GRACEEmbed, GRACEDensityHead
    from ..mp.radial_stack import build_radial_stack, producer, register_radial_inputs
    from ..grace.coupling import DensityProjection
    from ..grace.presets import resolve_grace_preset
    from ..layers.grace_radial import GRACERadialLayer, projection_widths

    name, config = resolve_grace_preset(preset)
    if dim_embedding < 1:
        raise ValueError(f"dim_embedding must be >= 1, got {dim_embedding}")
    if cutoff_sr <= 0:
        raise ValueError(f"cutoff_sr must be positive, got {cutoff_sr}")
    if avg_n_neigh <= 0:
        raise ValueError(f"avg_n_neigh must be positive, got {avg_n_neigh}")
    preset = name
    max_Za = int(max_Za)
    dim_embedding = int(dim_embedding)
    cutoff_sr = float(cutoff_sr)
    readout_head = str(config["readout"])
    readout_hidden = int(config["readout_hidden"])
    readout_activation = str(config["radial_activation"])
    recommended_embedding = int(config["embedding_size"])
    recommended_cutoff = float(config["cutoff"])
    fs_terms = config["fs_terms"]
    rms_epsilon = float(rms_epsilon)
    layer_specs = list(config["layers"])
    if readout_head == "linear_mlp":
        n_densities = int(config["n_mlp_dens"]) + 1
    elif readout_head == "finnis_sinclair":
        n_densities = len(fs_terms)
    else:
        raise ValueError(f"Unknown readout {readout_head!r} in preset {name}")
    if n_densities < 1:
        raise ValueError("GRACE must emit at least one density")
    num_layers = len(layer_specs)
    order_channels = [
        [order.channels for order in spec["orders"]] for spec in layer_specs
    ]
    order_lmax = [
        [order.lmax for order in spec["orders"]] for spec in layer_specs
    ]
    indicator_lmax = [spec["indicator_lmax"] for spec in layer_specs]
    dim_feature_out = n_densities
    feature_irreps = f"{n_densities}x0e"

    widths = projection_widths(config)
    radial = producer(built_layers, "rbf")
    if radial is None:
        radial = GRACERadialLayer(cutoff_sr)
    if isinstance(radial, GRACERadialLayer) and not radial.networks:
        radial.bind_preset(config)
    if (getattr(radial, "widths", widths) != widths or getattr(radial, "num_rbf", sum(widths)) != sum(widths)
            or getattr(radial, "cutoff_sr", cutoff_sr) != cutoff_sr):
        raise ValueError("GRACERadial projection widths and cutoff must match the GRACE Core")
    radial_offset = 0
    built = []
    for index, spec in enumerate(layer_specs):
        incoming = None
        if index > 0:
            incoming = layer_specs[index - 1]["indicator_lmax"]
            if incoming is None:
                raise ValueError(
                    f"GRACE layer {index - 1} must set indicator_lmax to feed the next layer"
                )
            incoming = int(incoming)
        outgoing_channels = None
        outgoing_lmax = None
        if index + 1 < len(layer_specs):
            if spec["indicator_lmax"] is None:
                raise ValueError(
                    f"GRACE layer {index} must set indicator_lmax to feed the next layer"
                )
            outgoing_lmax = int(spec["indicator_lmax"])
            outgoing_channels = int(layer_specs[index + 1]["orders"][0].channels)
        if isinstance(radial, GRACERadialLayer):
            radial.add_projection(index)
        built.append(
            GRACEBlock(
                spec["orders"],
                radial_offset=radial_offset,
                embedding_dim=dim_embedding,
                incoming_lmax=incoming,
                outgoing_lmax=outgoing_lmax,
                indicator_channels=int(spec["indicator_channels"]),
                indicator_out=outgoing_channels,
                n_species=max_Za + 1,
                epsilon=rms_epsilon,
            )
        )
        radial_offset += widths[index]
    flat_channels = [
        channels for layer_channels in order_channels for channels in layer_channels
    ]
    density = DensityProjection(
        flat_channels, n_densities, max_Za + 1
    )
    max_l = max(layer.lmax for layer in built)
    core = ComposableCore(
        GRACEEmbed(dim_embedding, avg_n_neigh, max_l, sum(widths)), built, GRACEDensityHead(density),
        GraphRequires(distances=False, optional_cutoff_values=False, harmonics=(HarmonicsRequest(max_l),)),
        builder=build_radial_stack, num_rbf=sum(widths),
        is_grace_core=True, num_blocks=1, _cpu_force_training_option="cpp.simdlen",
        _cpu_force_inference_option="cpp.simdlen",
        preset=preset, max_Za=max_Za, dim_embedding=dim_embedding,
        cutoff_sr=cutoff_sr,
        basis_type=getattr(radial, "basis", type(radial).__name__), n_rad_base=getattr(radial, "n_basis", None),
        cutoff_order=getattr(radial, "cutoff_order", None), radial_hidden=getattr(radial, "hidden", None),
        radial_activation=getattr(radial, "activation", None),
        readout_head=readout_head, readout_hidden=readout_hidden, readout_activation=readout_activation,
        recommended_embedding=recommended_embedding, recommended_cutoff=recommended_cutoff, fs_terms=fs_terms,
        rms_epsilon=rms_epsilon, n_densities=n_densities, num_layers=num_layers,
        order_channels=order_channels, order_lmax=order_lmax, indicator_lmax=indicator_lmax,
        dim_feature_out=dim_feature_out, feature_irreps=feature_irreps, max_l=max_l,
        positional_fields=('atom_embedding', 'Za', 'Dij_sr', 'vij_sr', 'idx_i_sr', 'idx_j_sr', 'rbf'),
    )
    legacy = {
        f"blocks.{i}.radial.network.{key}": f"networks.{i}.{key}"
        for i, network in enumerate(getattr(radial, "networks", ())) for key in network.state_dict()
    }
    return register_radial_inputs(core, radial, legacy)


def facto(
    max_Za: int = 94,
    cutoff_sr: float = 6.0,
    r_short: float = 1.0,
    preset: Optional[str] = "S",
    scalar_dim: Optional[int] = None,
    num_groups: Optional[int] = None,
    tensor_channels: Optional[Sequence[int]] = None,
    num_radial: Optional[int] = None,
    num_blocks: Optional[int] = None,
    tensor_transport: Optional[bool] = None,
    residual_scale: Optional[float] = None,
    rms_epsilon: float = 1e-6,
    built_layers=None,
) -> ComposableCore:
    """Hierarchical atom-centered tensor updates with matching isolated-atom taps."""
    from ..facto.blocks import FACTOBlock, FACTOEmbed, FACTOHead
    from ..facto.defaults import resolve_facto_config, _validate_config
    from ..facto.interaction import RESIDUAL_SCALE
    from ..layers.gaussian_filters import FACTORadialLayer
    from ..mp.radial_stack import build_radial_stack, producer, register_radial_inputs

    config = resolve_facto_config(
        preset,
        scalar_dim=scalar_dim,
        num_groups=num_groups,
        tensor_channels=tensor_channels,
        num_radial=num_radial,
        num_blocks=num_blocks,
        tensor_transport=tensor_transport,
    )
    _validate_config(config, cutoff_sr, r_short)
    max_Za = int(max_Za)
    cutoff_sr = float(cutoff_sr)
    r_short = float(r_short)
    preset = None if preset is None else str(preset)
    scalar_dim = int(config["scalar_dim"])
    num_groups = int(config["num_groups"])
    tensor_channels = tuple(config["tensor_channels"])
    num_radial = int(config["num_radial"])
    num_blocks = int(config["num_blocks"])
    tensor_transport = bool(config["tensor_transport"])
    residual_scale = (
        RESIDUAL_SCALE if residual_scale is None else float(residual_scale)
    )
    rms_epsilon = float(rms_epsilon)
    lmax = len(tensor_channels)
    num_output_blocks = num_blocks
    dim_feature_out = scalar_dim
    feature_irreps = f"{scalar_dim}x0e"

    embed = FACTOEmbed(max_Za, scalar_dim, tensor_channels)
    radial = producer(built_layers, "rbf")
    if radial is None:
        radial = FACTORadialLayer(cutoff_sr)
    if not isinstance(radial, FACTORadialLayer) or radial.cutoff_sr != cutoff_sr:
        raise ValueError("FACTO needs FACTORadial at the Core cutoff")
    # Preserve the seeded order of the elemental, radial and block weights.
    radial.bind(scalar_dim, tensor_channels, num_radial, r_short)
    blocks = [
        FACTOBlock(
            scalar_dim, tensor_channels, num_groups, update_tensors=index + 1 < num_blocks,
            tensor_transport=tensor_transport, residual_scale=residual_scale, rms_epsilon=rms_epsilon,
        )
        for index in range(num_blocks)
    ]
    core = ComposableCore(
        embed, blocks, FACTOHead(),
        GraphRequires(distances=False, optional_cutoff_values=False, fields=("edge_envelope_weight",)),
        builder=build_radial_stack, num_rbf=radial.num_rbf,
        node_field="Za", emits_isolated_atom_feature=True,
        max_Za=max_Za, cutoff_sr=cutoff_sr, r_short=r_short,
        preset=preset, scalar_dim=scalar_dim, num_groups=num_groups,
        tensor_channels=tensor_channels, num_radial=num_radial, num_blocks=num_blocks,
        tensor_transport=tensor_transport, residual_scale=residual_scale, rms_epsilon=rms_epsilon,
        lmax=lmax, num_output_blocks=num_output_blocks, dim_feature_out=dim_feature_out,
        feature_irreps=feature_irreps,
        positional_fields=('Za', 'Dij_sr', 'vij_sr', 'idx_i_sr', 'idx_j_sr', 'rbf', 'edge_envelope_weight'),
    )
    legacy = {f"embed.geometry.{k}": f"filters.{k}" for k in radial.filters.state_dict()}
    return register_radial_inputs(core, radial, legacy, window=radial)


def reann(
    dim_embedding: int = 32,
    max_Za: int = 94,
    cutoff_sr: float = 5.0,
    lmax: int = 2,
    nwave: Optional[int] = None,
    n_orbit: Optional[int] = None,
    num_iterations: int = 1,
    nblock: int = 1,
    hidden_dims: Sequence[int] = (128, 128),
    activation: str = "relu_like",
    layer_norm: bool = True,
    dropout: float = 0.0,
    elemental: bool = False,
    atomic_numbers: Optional[Sequence[int]] = None,
    coeff_init: float = 0.1,
    num_rbf: Optional[int] = None,
    built_layers=None,
) -> ComposableCore:
    return _orbital_core(
        dim_embedding, max_Za, cutoff_sr, lmax, nwave, n_orbit, num_iterations,
        nblock, hidden_dims, activation, layer_norm, dropout, elemental, atomic_numbers, coeff_init,
        built_layers=built_layers, num_rbf=num_rbf, pass_orbitals=False,
    )


def equireann(
    dim_embedding: int = 32,
    max_Za: int = 94,
    cutoff_sr: float = 6.0,
    lmax: int = 2,
    nwave: Optional[int] = None,
    n_orbit: Optional[int] = None,
    num_iterations: int = 2,
    nblock: int = 1,
    hidden_dims: Sequence[int] = (32, 32),
    activation: str = "tanh_like",
    layer_norm: bool = False,
    dropout: float = 0.0,
    elemental: bool = False,
    atomic_numbers: Optional[Sequence[int]] = None,
    coeff_init: float = 0.1,
    num_rbf: Optional[int] = None,
    built_layers=None,
) -> ComposableCore:
    return _orbital_core(
        dim_embedding, max_Za, cutoff_sr, lmax, nwave, n_orbit, num_iterations,
        nblock, hidden_dims, activation, layer_norm, dropout, elemental, atomic_numbers, coeff_init,
        built_layers=built_layers, num_rbf=num_rbf, pass_orbitals=True,
    )


def _orbital_core(
    dim_embedding, max_Za, cutoff_sr, lmax, nwave, n_orbit, num_iterations, nblock, hidden_dims,
    activation, layer_norm, dropout, elemental, atomic_numbers, coeff_init, *, built_layers, num_rbf, pass_orbitals,
):
    from functools import partial
    from ..mp.radial_stack import build_radial_stack, register_radial_inputs
    from ..reann.blocks import OrbitalEmbed, OrbitalUpdate, orbital_inputs
    from ..reann.density import default_n_orbit
    from ..reann.network import REANNMLP, resolve_reann_activation

    if int(dim_embedding) < 1:
        raise ValueError(f"dim_embedding must be >= 1, got {dim_embedding}")
    if int(max_Za) < 1:
        raise ValueError(f"max_Za must be >= 1, got {max_Za}")
    if float(cutoff_sr) <= 0.0:
        raise ValueError(f"cutoff_sr must be positive, got {cutoff_sr}")
    if int(lmax) < 0 or int(lmax) > 6:
        raise ValueError(f"lmax must lie in 0..6, got {lmax}")
    nwave, radial, window = orbital_inputs(
        built_layers, int(max_Za), float(cutoff_sr), nwave,
        num_rbf if num_rbf is not None else (20 if pass_orbitals else 8),
    )
    if int(nwave) < 1:
        raise ValueError(f"nwave must be >= 1, got {nwave}")
    if int(num_iterations) < 0:
        raise ValueError(f"num_iterations must be >= 0, got {num_iterations}")
    if int(nblock) < 0:
        raise ValueError(f"nblock must be >= 0, got {nblock}")
    orbit = default_n_orbit(int(nwave), int(lmax)) if n_orbit is None else int(n_orbit)
    if orbit < 1:
        raise ValueError(f"n_orbit must be >= 1, got {orbit}")
    if elemental:
        if not atomic_numbers:
            raise ValueError(
                "elemental=True requires atomic_numbers, the species that own a network"
            )
        numbers = [int(number) for number in atomic_numbers]
        if any(number < 0 or number > int(max_Za) for number in numbers):
            raise ValueError(
                f"atomic_numbers must lie in 0..max_Za ({max_Za}), got {numbers}"
            )
    else:
        numbers = None
    dim_embedding = int(dim_embedding)
    max_Za = int(max_Za)
    cutoff_sr = float(cutoff_sr)
    lmax = int(lmax)
    nwave = int(nwave)
    n_orbit = orbit
    num_iterations = int(num_iterations)
    nblock = int(nblock)
    hidden_dims = tuple(int(width) for width in hidden_dims)
    activation = resolve_reann_activation(activation)
    layer_norm = bool(layer_norm)
    dropout = float(dropout)
    elemental = bool(elemental)
    atomic_numbers = None if numbers is None else tuple(numbers)
    coeff_init = float(coeff_init)
    dim_feature_out = n_orbit
    feature_irreps = f"{n_orbit}x0e"
    embed = OrbitalEmbed(dim_embedding, lmax, nwave, n_orbit, coeff_init, radial)
    network = partial(REANNMLP, n_in=n_orbit, n_out=nwave, hidden_dims=hidden_dims,
                      nblock=nblock, activation=activation, layer_norm=layer_norm, dropout=dropout)
    blocks = [
        OrbitalUpdate(nwave, atomic_numbers, network, i + 1 if pass_orbitals else None)
        for i in range(num_iterations)
    ]
    if pass_orbitals:
        embed.enable_orbital_messages(num_iterations)
    core = ComposableCore(
        embed, blocks, FeatureHead(), GraphRequires(distances=False, optional_cutoff_values=False),
        builder=build_radial_stack, num_rbf=nwave,
        dim_embedding=dim_embedding, max_Za=max_Za, cutoff_sr=cutoff_sr,
        lmax=lmax, nwave=nwave, n_orbit=n_orbit,
        num_iterations=num_iterations, nblock=nblock, hidden_dims=hidden_dims,
        activation=activation, layer_norm=layer_norm, dropout=dropout,
        elemental=elemental, atomic_numbers=atomic_numbers, coeff_init=coeff_init,
        dim_feature_out=dim_feature_out, feature_irreps=feature_irreps,
        positional_fields=('atom_embedding', 'Za', 'idx_i_sr', 'idx_j_sr', 'vij_sr', 'Dij_sr'),
    )
    legacy = {f"embed.{key}": key for key in ("rs", "inta") if hasattr(radial, key)}
    return register_radial_inputs(core, radial, legacy, window)


def dpa4c(
    dim_embedding: int,
    channels: Optional[int] = None,
    lmax: int = 2,
    radial_modes: Optional[int] = None,
    n_radial: Optional[int] = None,
    basis_type: Optional[str] = None,
    cutoff_sr: float = 6.0,
    built_layers=None,
) -> ComposableCore:
    from ..dpa4c.blocks import DPA4CBlock, DPA4CHead, DescriptorCore, build_descriptor_stack
    from ..layers.dpa4c_radial import DPA4CRadialLayer
    from ..mp.core import FieldEmbed
    from ..mp.radial_stack import producer, register_radial_inputs

    radial = producer(built_layers, "rbf")
    if radial is None:
        radial = DPA4CRadialLayer(dim_embedding, cutoff_sr, n_radial, basis_type, radial_modes)
    elif not isinstance(radial, DPA4CRadialLayer) or (
        radial.channels != dim_embedding or abs(radial.cutoff_sr - cutoff_sr) > 1e-8
    ):
        raise ValueError("DPA4C requires a DPA4CRadial layer matching the Core radial settings")
    else:
        radial.bind(n_radial, basis_type, radial_modes)
    block = DPA4CBlock(dim_embedding, channels, lmax, radial.radial_modes)
    head = DPA4CHead(block.dim_feature_out, block.channels)
    core = DescriptorCore(
        FieldEmbed(), [block], head,
        GraphRequires(
            distances=False, fields=("edge_envelope_weight",), optional_cutoff_values=False,
            optional_fields=("smooth_edge_direction",),
        ),
        builder=build_descriptor_stack, architecture="dpa4c", dim_embedding=dim_embedding, channels=block.channels, lmax=lmax,
        radial_modes=radial.radial_modes, n_radial=radial.n_radial, num_rbf=radial.num_rbf,
        cutoff_sr=radial.cutoff_sr, degree_channels=block.degree_channels,
        dim_feature_out=block.dim_feature_out, feature_irreps=block.feature_irreps,
        delegates={
            "pair_film": "blocks.0.pair_film",
            "fit_output_calibration": "head.fit_output_calibration",
            "reset_output_calibration": "head.reset_output_calibration",
            "calib_scale": "head.calib_scale", "calib_mean": "head.calib_mean",
        },
        positional_fields=("atom_embedding", "idx_i_sr", "idx_j_sr", "vij_sr"),
    )
    legacy = {f"blocks.0.{key}": key for key in radial.state_dict()}
    return register_radial_inputs(core, radial, legacy, window=radial)


def _tensornet(dim_embedding, num_rbf, cutoff_sr, num_interactions, equivariance_group,
               include_self, charge_scale, q_dim, charge_balance="legacy"):
    from ..mp.core import DelegatingCore
    from ..tensornet.blocks import (
        TensorNetEmbed, TensorNetBlock, TensorNetHead, build_tensornet, build_tensornet2,
        normalize_equivariance_group,
    )
    from ..tensornet.charge import TensorChargeHead
    from ..tensornet.interaction import TensorNetInteraction, TensorNet2Interaction

    width, basis_size, depth = int(dim_embedding), int(num_rbf), int(num_interactions)
    if depth < 0:
        raise ValueError(f"num_interactions must be >= 0, got {num_interactions}")
    if width < 1:
        raise ValueError(f"dim_embedding must be >= 1, got {dim_embedding}")
    if basis_size < 1:
        raise ValueError(f"num_rbf must be >= 1, got {num_rbf}")
    if float(cutoff_sr) <= 0:
        raise ValueError(f"cutoff_sr must be positive, got {cutoff_sr}")
    group = normalize_equivariance_group(equivariance_group)
    embed = TensorNetEmbed(width, basis_size, cutoff_sr, include_self, charge_scale)
    charged = q_dim is not None
    attributes = {}
    if charged:
        if int(q_dim) < 1:
            raise ValueError(f"q_dim must be >= 1, got {q_dim}")
        q_dim = int(q_dim)
        head = TensorNetHead(width, charged)
        interactions = [TensorNet2Interaction(width, basis_size, q_dim, group) for _ in range(depth)]
        embed.charge_head = TensorChargeHead(width, q_dim, charge_balance)
        blocks = [
            TensorNetBlock(interaction, TensorChargeHead(width, q_dim, charge_balance))
            for interaction in interactions
        ]
        attributes.update(q_dim=q_dim, num_charge_blocks=depth + 1, charge_channels_dim=(depth + 1) * q_dim)
    else:
        blocks = [TensorNetBlock(TensorNetInteraction(width, basis_size, group)) for _ in range(depth)]
        head = TensorNetHead(width, charged)
    return DelegatingCore(
        embed, blocks, head, GraphRequires(optional_fields=("Q", "batch_seg", "idx_added_self_sr")),
        architecture="tensornet2" if charged else "tensornet",
        builder=build_tensornet2 if charged else build_tensornet,
        dim_embedding=width, num_rbf=basis_size, cutoff_sr=float(cutoff_sr), num_interactions=depth,
        equivariance_group=group, dim_feature_out=width, feature_irreps=f"{width}x0e",
        vector_feature_layout="cartesian_n3f", tensor_feature_layout="cartesian_n33f",
        delegates={
            "include_self": "embed.include_self", "charge_scale": "embed.charge_scale",
            "_radial_holder": "embed._radial_holder", "resolve_total_charge": "embed.resolve_total_charge",
        },
        positional_fields=("atom_embedding", "rbf", "idx_i_sr", "idx_j_sr", "vij_sr", "Dij_sr",
                           "cutoff_values_sr", "Q", "batch_seg"),
        **attributes,
    )


def tensornet(dim_embedding: int = 128, num_rbf: int = 32, cutoff_sr: float = 4.5,
              num_interactions: int = 2, equivariance_group: str = "O(3)",
              charge_scale: float = 0.1, include_self: bool = True) -> ComposableCore:
    """Normalized rank-two tensor updates conditioned on the molecular charge."""
    return _tensornet(dim_embedding, num_rbf, cutoff_sr, num_interactions, equivariance_group,
                      include_self, charge_scale, None)


def tensornet2(dim_embedding: int = 128, num_rbf: int = 32, cutoff_sr: float = 4.5,
               num_interactions: int = 2, equivariance_group: str = "O(3)",
               include_self: bool = True, q_dim: int = 16,
               charge_balance: Literal["legacy", "damped", "uniform_prior"] = "legacy") -> ComposableCore:
    """Charge-conditioned tensor interactions with equilibrated per-layer charge taps."""
    return _tensornet(dim_embedding, num_rbf, cutoff_sr, num_interactions, equivariance_group,
                      include_self, 0.0, q_dim, charge_balance)


def tace(
    max_Za: int,
    dim_embedding: int,
    num_rbf: int,
    num_channel: int = 48,
    num_layers: int = 2,
    Lmax: int = 2,
    lmax: int = 3,
    correlation: Union[int, List[int]] = 2,
    avg_num_neighbors: float = 8.0,
    tensor_basis: Literal["spherical", "cartesian"] = "spherical",
    parity: bool = False,
    edge_embedding: str = "nonlinear",
    edge_update: str = "element2",
    scatter_norm: str = "avg_num_neighbors",
    resnet_type: str = "BB",
    resnet_linear_type: str = "aware",
    use_first_resnet: bool = False,
    nonlinear: str = "sigmoid_gate",
    radial_mlp: Optional[List[int]] = None,
    radial_bias: bool = False,
    l1l2: Optional[str] = None,
    agnostic_product: bool = False,
    bias: bool = True,
) -> ComposableCore:
    """Spherical CG tensor products or irreducible Cartesian tensor contractions."""
    from e3nn.o3 import Irreps
    from ..mp.equivariant.e3nn import scalar_0e_dim
    from ..tace.blocks import TACEEmbed, SphericalTACEBlock
    from ..tace.interaction import EDGE_UPDATE, CgtpACE, CgtpInteraction

    if radial_mlp is None:
        radial_mlp = [64, 64, 64]
    if isinstance(correlation, int):
        correlation = [correlation] * num_layers
    else:
        correlation = list(correlation)
        if len(correlation) != num_layers:
            raise ValueError(
                f"correlation list length ({len(correlation)}) must equal "
                f"num_layers ({num_layers}); got {correlation!r}"
            )


    num_elements = max_Za + 1
    common = dict(num_elements=num_elements, num_layers=num_layers, num_channel=num_channel, Lmax=Lmax, lmax=lmax)
    if tensor_basis == "cartesian":
        from ..tace.cartesian.core_blocks import CartesianTACEBlock, CartesianTACEHead, CartesianTACEHarmonics

        harmonics = CartesianTACEHarmonics(lmax)
    elif tensor_basis == "spherical":
        harmonics = None
    else:
        raise ValueError(f"Unknown tensor_basis={tensor_basis}")
    embed = TACEEmbed(num_elements, dim_embedding, num_channel, num_rbf, edge_embedding, lmax, harmonics)
    blocks = []
    if tensor_basis == "spherical":
        target = (Irreps.spherical_harmonics(Lmax) if parity
                  else Irreps([(1, (degree, (-1) ** degree)) for degree in range(Lmax + 1)]))
        irreps_in = Irreps([(num_channel, (0, 1))])
        for layer, order in enumerate(correlation):
            update = EDGE_UPDATE[edge_update](
                num_elements=num_elements, num_channel=num_channel, edge_embedding_channel=embed.edge_embedding.out_dim,
                bias=False,
            )
            interaction = CgtpInteraction(
                **common, layer=layer, irreps_in=irreps_in, edge_feats_channel=update.out_dim,
                avg_num_neighbors=avg_num_neighbors, radial_mlp=radial_mlp, radial_bias=radial_bias,
                scatter_norm=scatter_norm, nonlinear=nonlinear, l1l2=l1l2, resnet_type=resnet_type,
                resnet_linear_type=resnet_linear_type, use_first_resnet=use_first_resnet,
                parity=parity, bias=bias, target_irreps=target, correlation=order,
            )
            product = CgtpACE(
                **common, layer=layer, irreps_in=interaction.irreps_out, correlation=order,
                target_irreps=target, l1l2=l1l2, parity=parity, bias=bias, agnostic=agnostic_product,
            )
            if hasattr(interaction, "resnetBB") and interaction.irreps_sc != product.irreps_out:
                raise ValueError(
                    f"TACE BB residual irreps mismatch at layer {layer}: "
                    f"skip={interaction.irreps_sc} product={product.irreps_out}"
                )
            blocks.append(SphericalTACEBlock(update, interaction, product))
            irreps_in = product.irreps_out
        feature_irreps = str(irreps_in)
        head = FeatureHead(source="equi")
    else:
        for layer, order in enumerate(correlation):
            blocks.append(CartesianTACEBlock(
                **common, layer=layer, correlation=order, avg_num_neighbors=avg_num_neighbors,
                edge_embedding_channel=embed.edge_embedding.out_dim, edge_update=edge_update,
                scatter_norm=scatter_norm, radial_mlp=radial_mlp, radial_bias=radial_bias,
                use_first_resnet=use_first_resnet, resnet_type=resnet_type,
                resnet_linear_type=resnet_linear_type, l1l2=l1l2, bias=bias,
            ))
        feature_irreps = f"{num_channel}x0e"
        head = CartesianTACEHead()
    return ComposableCore(
        embed, blocks, head, GraphRequires(distances=False), tensor_basis=tensor_basis, max_Za=max_Za, architecture="tace",
        **common, parity=parity, num_rbf=num_rbf, dim_embedding=dim_embedding,
        feature_irreps=feature_irreps, dim_feature_out=scalar_0e_dim(feature_irreps),
        positional_fields=("Za", "vij_sr", "idx_i_sr", "idx_j_sr", "rbf", "atom_embedding",
                           "charge_embedding", "spin_embedding", "cutoff_values_sr"),
    )
