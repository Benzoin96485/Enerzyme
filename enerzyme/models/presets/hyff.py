"""HyFF Cartesian and spherical message-passing presets."""

from __future__ import annotations

from dataclasses import replace

from ..hyff import VARIANTS
from ..layers.gaussian_filters import HyFFRadialLayer
from ..mp.core import ComposableCore
from ..mp.graph import EdgeSelectionRequest, GraphRequires
from ..mp.head import FeatureHead
from ..mp.radial_stack import build_radial_stack, producer, register_radial_inputs


def hyff(
    preset: str = "presto",
    dim_embedding: int | None = None,
    cutoff_sr: float | None = None,
    max_Za: int = 83,
    num_rbf: int | None = None,
    tensor_channels: int | None = None,
    edge_channels: int | None = None,
    mlp_hidden: int | None = None,
    radial_hidden: int | None = None,
    chemical_width: int | None = None,
    atomic_numbers=None,
    layer_cutoffs=None,
    prune_edges: bool = True,
    lmax: int = 5,
    mmax: int = 2,
    ffn_channels: int = 256,
    built_layers=None,
) -> ComposableCore:
    """Build a feature-only network. Use hyff.build_params for paper widths."""
    if preset not in VARIANTS:
        raise ValueError(f"Unknown HyFF preset {preset!r}. Choose from {tuple(VARIANTS)}")
    spec = VARIANTS[preset]
    if dim_embedding is None:
        dim_embedding = spec.hidden
    if cutoff_sr is None:
        cutoff_sr = max(spec.cutoffs)
    flash, pro = spec.family == "flash", spec.family == "pro"
    count = (48 if flash else 24 if pro else 32) if num_rbf is None else num_rbf
    cutoffs = spec.cutoffs if layer_cutoffs is None else tuple(layer_cutoffs)
    if len(cutoffs) != len(spec.cutoffs) or any(
        not width < r <= cutoff_sr for r, width in zip(cutoffs, spec.switches)
    ):
        raise ValueError("HyFF needs one layer cutoff per block, above its switch width and within cutoff_sr")
    if spec.family == "efm" and min(cutoffs) < cutoffs[0]:
        raise ValueError("The first cutoff sets the EFM radius and must be the smallest")
    spec = replace(
        spec,
        hidden=dim_embedding,
        cutoffs=cutoffs,
        tensor=spec.tensor if tensor_channels is None else tensor_channels,
        edge=spec.edge if edge_channels is None else edge_channels,
        mlp=spec.mlp if mlp_hidden is None else mlp_hidden,
        radial=spec.radial if radial_hidden is None else radial_hidden,
    )
    if min(spec.hidden, spec.tensor, spec.edge, spec.mlp, spec.radial, max_Za) < 1 or count < 2:
        raise ValueError("HyFF widths and max_Za must be positive, num_rbf must be at least two")
    c3 = preset.startswith("mat-")
    fields = ["Za"]
    head = FeatureHead("layers")
    width = dim_embedding
    if pro:
        from ..hyff.pro import ProInput, ProBlock

        if not 0 <= mmax <= lmax <= 5 or ffn_channels < 1:
            raise ValueError("HyFF Pro requires 0 <= mmax <= lmax <= 5 and positive ffn_channels")
        if atomic_numbers is not None:
            raise ValueError("atomic_numbers selects Cartesian experts and is not used by Pro")
        fields.append("electronic_state")
        embed = ProInput(spec, lmax, mmax)
        blocks = [ProBlock(spec, count, i, lmax, mmax, ffn_channels, c3) for i in range(len(cutoffs))]
    else:
        from ..hyff.cartesian import CartesianBlock, CartesianInput, ThinShell, FlashHead

        numbers = tuple(range(1, max_Za + 1)) if atomic_numbers is None else tuple(atomic_numbers)
        if (
            not numbers
            or len(set(numbers)) != len(numbers)
            or any(type(z) is not int or not 1 <= z <= max_Za for z in numbers)
        ):
            raise ValueError("atomic_numbers must be distinct atomic numbers in 1..max_Za")
        electronic = flash or preset == "largo"
        if electronic:
            fields.extend(("graph_state", "batch_seg"))
        if flash:
            fields.append("element_embedding")
        chem = chemical_width or dim_embedding
        embed = CartesianInput(dim_embedding, spec.family, chem, numbers, max_Za)
        blocks = [
            CartesianBlock(spec, i, count, len(numbers), chem, c3, electronic, prune_edges)
            for i in range(len(cutoffs) - int(flash))
        ]
        if flash:
            blocks.append(ThinShell(spec, count, c3))
            head = FlashHead()
            width += chem + 2
    radial = producer(built_layers, "rbf")
    if radial is None:
        radial = HyFFRadialLayer(cutoff_sr)
    if isinstance(radial, HyFFRadialLayer):
        radial.bind(count, spec.family, max(cutoffs))
    if getattr(radial, "num_rbf", None) != count or getattr(radial, "cutoff_sr", cutoff_sr) != cutoff_sr:
        raise ValueError("HyFF radial width and cutoff must match the Core")
    topology = ()
    if not pro and prune_edges:
        radii = {block.cutoff for block in blocks if getattr(block, "prune", False)}
        if spec.family == "efm":
            radii.add(cutoffs[0])
        topology = tuple(EdgeSelectionRequest(r) for r in sorted(radii))
    core = ComposableCore(
        embed,
        blocks,
        head,
        GraphRequires(optional_cutoff_values=False, fields=tuple(fields), topology=topology),
        builder=build_radial_stack,
        num_rbf=count,
        architecture="hyff",
        _joint_cpu_force_inference=not pro,
        is_parity=True,
        preset=preset,
        dim_embedding=dim_embedding,
        max_Za=max_Za,
        cutoff_sr=cutoff_sr,
        layer_cutoffs=cutoffs,
        num_output_blocks=1 if flash else len(blocks),
        dim_feature_out=width,
        feature_irreps=f"{width}x0e",
    )
    legacy = {"embed.basis.offset": "basis.offset"} if isinstance(radial, HyFFRadialLayer) else {}
    return register_radial_inputs(core, radial, legacy)
