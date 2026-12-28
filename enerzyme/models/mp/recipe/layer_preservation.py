"""Check proposed field reuse and physical pair schedules on a resolved stack."""

from .. import fusion
from ..dataflow import layer_flow
from ..nn.guards import can_inline
from .algebra_preservation import _require, _same
from .lowering_preservation import _match, _shape, projection_groups


def _window(core, layers):
    pos = layers.window_source
    _require(pos is not None and 0 <= pos < len(core.pre_sequence) and layers.window_consumers,
             "Missing window source or consumers.")
    owner = core.pre_sequence[pos]
    _require(type(owner) is fusion.RangeSeparationLayer and fusion._plain(owner, "_select_edges")
             and fusion._active(core, owner) and owner.cutoff_fn is not None
             and core.requires.distances and core.requires.edge_set == "sr", "Invalid short-range window provider.")
    distance, value = fusion._fields(owner, ("Dij_sr", "cutoff_values_sr"))
    writes = layer_flow(core.pre_sequence).last
    _require(distance == core._name_mapping["Dij_sr"] and distance != value
             and writes[distance] == writes[value] == pos, "A window or distance was overwritten.")
    signature = owner.cutoff_fn, owner.cutoff_sr, owner.cuton
    eligible = {"embed", *(f"blocks.{i}" for i in core.schedule)}
    for path in layers.window_consumers:
        reader = core.get_submodule(path)
        _require(path in eligible and can_inline(reader) and "radial_window" not in vars(reader)
                 and reader.radial_window() == signature, "Different window function, cutoff or consumer.")
    return dict(source=pos, distance=distance, window=value, consumers=list(layers.window_consumers))


def _prefix(core, layers):
    # The first prefix is evaluated before entering the Core. The second
    # must receive those same rows through the private embedding argument.
    from ...dpa4.embedding import FocusEmbed
    from ...layers.dpa4_radial import DPA4ProjectionLayer

    paths, = layers.projections
    pair = fusion._boundary_group(core)
    pre, embed = core.pre_sequence[-1], core.embed
    _require(type(pre) is DPA4ProjectionLayer and type(embed) is FocusEmbed and pair is not None
             and layers.projection_fields == ("rbf",) and len(paths) == 2
             and all("boundary_radial_projection" not in vars(m) for m in (pre, embed)),
             "Unverified pre-Core projection boundary.")
    left, right = pair
    _require(left is pre.radial_feat_mlp.net[0] and right is embed.env_embed.rbf_proj[0]
             and tuple(core.get_submodule(p) for p in paths) == pair
             and pre.num_rbf == embed.n_radial == left.in_features == right.in_features
             and all(layer.weight.shape == _shape(layer) and
                     (layer.bias is None or layer.bias.shape == (layer.out_features,)) for layer in pair),
             "Pre-Core projection rows, input field or owners differ.")
    return dict(field=pre._name_mapping["rbf"], owners=list(paths),
                widths=[layer.out_features for layer in pair])


def _pairs(core, layers):
    post = core.post_sequence
    _require(_same(layers.pairs, tuple(a for a, _ in layers.pair_spans)), "Different pair entry points.")
    previous, spans = -1, []
    for start, end in layers.pair_spans:
        _require(previous < start < end < len(post), "Overlapping or invalid pair span.")
        previous = end
        left, right = post[start], post[end]
        match = fusion._pair_order(left, right)
        _require(match and not fusion._span_barrier(post, start, end), "Different pair fields or dependent stage.")
        electro, dispersion = match
        _require(electro._switch is dispersion._switch is fusion.CUTOFF_REGISTER["smooth"]
                 and fusion._plain(electro, "get_E_ele_a", "_get_E_ele_a_so3lr", "_erf_shifts", "_erf_potential")
                 and fusion._plain(dispersion, "get_E_disp_a", "_atomic_parameters", "_mixing", "_pair_energy",
                                   "_gamma_from_root"), "Different pair switch, kernel or hook.")
        axes = fusion._fields(electro, ("idx_i", "idx_j", "Dij_lr"))
        _require(len(set(axes)) == 3, "Aliased endpoints or pair distance.")
        spans.append(dict(start=start, end=end, axes=list(axes), common_tail="max(cutoff_lr)"))
    return spans


def _receivers(core, layers):
    """Replay the cut on the checked target, including its parameter bindings."""
    from .receivers import Call, ReceiverPlan, Region

    actual = layers.receiver_plan
    _require(type(actual) is ReceiverPlan and not layers.projections and layers.recipe_search is None,
             "Incompatible receiver plan.")
    expected = ReceiverPlan(core, actual.limit, actual.retain)
    _require(vars(actual).keys() == vars(expected).keys(), "Overridden receiver plan.")
    _require(actual.radial == expected.radial, "Different deferred radial provider.")
    for (path, left), (key, right) in zip(actual.regions, expected.regions, strict=True):
        _require(path == key and type(left) is Region and vars(left).keys() == vars(right).keys() and all(
            _same(getattr(left, k), getattr(right, k)) for k in ("roles", "taps", "extra", "edge_extra", "initial")
        ), "Different receiver endpoints, transfer slots or node taps.")
        for name in ("before", "body", "after"):
            a, b = getattr(left, name), getattr(right, name)
            _require(type(a) is Call and vars(a).keys() == vars(b).keys() and _same(a.fields, b.fields),
                     "Different receiver stage inputs.")
            _match(a.fn, b.fn)
    return dict(expected.describe(), scope="checked FX cuts, assuming complete receiver neighborhoods")


def validate(core, layers, static):
    """Validate the declared layer moves, conditional on each runtime guard."""
    _require(type(layers) is fusion.LayerPlan and can_inline(core), "Invalid layer plan or instrumented Core.")
    _require(vars(layers).keys() == fusion.LayerPlan.__dataclass_fields__.keys(), "Overridden layer plan.")
    _require(layers.policy is None and layers.recipe_search is None,
             "Static block checks do not establish which rewrites a measured policy executes.")
    result = {}
    if layers.receiver_plan is not None:
        result["receivers"] = _receivers(core, layers)
    if layers.window_source is not None or layers.window_consumers:
        result["window"] = _window(core, layers)
    if layers.projections or layers.projection_fields or layers.boundary_projection:
        _require(getattr(core, "_precision_steps", None) is None and not getattr(core, "_precision_radial", False),
                 "Projection crosses a precision boundary.")
        if layers.boundary_projection:
            result["prefix"] = _prefix(core, layers)
        else:
            result["projections"] = projection_groups(core, None, layers, static)
    if layers.pairs or layers.pair_spans:
        result["pairs"] = _pairs(core, layers)
    return result
