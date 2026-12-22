"""Row actions of image-aware edge sets and the angle and torsion views built on them."""

RULES = {
    "center": "Subtract the molecular mean from each point so translations cancel before taking solid harmonics.",
    "neighborhood": "Distances select slots at each receiver. Valid rows and padding masks co-transform.",
    "neighbors": "Reindex the valid neighbor slots and their sources. Masking, softmax and sums respect this action.",
    "fragment": "With co-transformed membership, means, weighted centers and bipartite incidences reindex.",
    "wigner_sum": "Couple centered solid harmonics by Clebsch-Gordan maps, then sum using scalar head weights.",
    "axial": "Align a centered vector, couple order zero and rotate back. Canonical first-order "
             "Clebsch-Gordan paths cancel roll and give T(p+h)-T(h)=T(p), including at p=0.",
    "rows": "The index map reindexes on both its source and target domains. Gather or scatter along that map.",
    "reverse": "The unique reversed endpoint pair and opposite image displacement identify the same reverse edge.",
    "views": "Distance order statistics, inclusion of a full tied shell and union with unique opposite images "
             "commute with relabeling. Angles and unsigned dihedrals use inner products and norms.",
    "bond": "Pair exact opposite images into undirected bonds. Ordered incidences and bond angles reindex together.",
    "representative": "The two orientations have the same length, hence the same distance-only radial features.",
    "angular_sum": "Weight scalar messages by angular functions, sum at the target and contract radial channels.",
}

OPERATIONS = {
    "neighbor_harmonics": "harmonics", "degree_bilinear": "dot", "wigner_sum": "wigner_sum",
    "gaussian_grid": "scalar", "distance_divide": "scalar", "exp_normal": "scalar",
    "axial_product": "axial", "path_mix": "degree_mix",
    **dict.fromkeys(("neighbor_sender", "neighbor_receiver", "neighbor_softmax", "mask_neighbors",
                     "sum_neighbors", "neighbor_value_sum"), "neighbors"),
    **dict.fromkeys(("fragment_mean", "fragment_sender", "fragment_receiver",
                     "sum_fragment_edges", "fragment_residual"), "fragment"),
    "row_gather": "rows", "row_sum": "rows", "node_sum": "rows", "row_residual": "edge_residual",
    "edge_reverse": "reverse", "angular_bilinear": "angular_sum", "fourier_basis": "scalar",
    "variance_scale": "scale", "basis_projection": "linear", "order_contract": "scalar",
}

_DOMAINS = {"bond", "bond_angle"}


def domain(name):
    return name in _DOMAINS or name.startswith(("edges:", "angles:", "torsions:"))


def view_edges(spec, port):
    kind, view = port.domain.split(":", 1)
    if kind == "edges":
        return [view]
    if kind == "angles":
        cfg = spec["angle_views"][view]
        return [cfg["source"], cfg["target"]]
    cfg = spec["torsion_views"][view]
    return [cfg["edge"], cfg["bridge"]]


def view_issue(edge, config, cap):
    if config.get("mirror"):
        return "conditional", ("rotation", "inversion", "permutation"), (
            f"Mirrored view {edge} requires reverse-complete selected edges and identical "
            "radial features in both directions. A per-receiver cap can leave one-way edges "
            "or break distance ties by row order. Atom labels and the sign of a periodic "
            "self-image select the retained orientation."
        )
    return cap if config.get("limit") and config.get("limit_mode", "strict") == "strict" else None


def graph_input(name, port):
    if port.domain in _DOMAINS or name == "edge_bond":
        if name == "bond_representative":
            return "bond", ("conditional", ("permutation",),
                            "Choosing the first directed row requires an orientation-independent observable.")
        return "bond", None
    if name == "triplet_target" and port.domain == "triplet":
        return "rows", None
    return "views", None


def graph_assumptions(report):
    graph = report.get("graph", {})
    if graph.get("fragments") == "single_linkage":
        report["assumptions"].append(
            "Single linkage cuts the complete Cartesian distance graph at the first shell reaching the "
            "target component count. Closing the whole tied shell preserves membership up to relabeling. "
            "Differentiate only where membership and the subsequent contact lists are locally fixed."
        )
    if graph.get("fragments") == "precomputed":
        report["assumptions"].append(
            "Supply fixed cluster_ids per atom within each molecule. Reindex them with the atoms, up to a "
            "common relabeling of fragments. Recompute their centers from the live coordinates."
        )
    if graph.get("spin_grid", {}).get("angular_smoothing"):
        report["assumptions"].append(
            "Spin interpolation uses invariant dot products and an oriented triple product. "
            "Differentiate its smoothed weights inside each open stencil and neighbor branch."
        )
    elif graph.get("spin_grid"):
        report["assumptions"].append(
            "Spin interpolation weights are detached. The implemented force holds these weights fixed "
            "and need not equal the full coordinate derivative through the sampled grid."
        )
    if graph.get("water"):
        report["assumptions"].append(
            "The binary hoh_o_mask is fixed under differentiation, marks water oxygens only and reindexes with Za."
        )
    if "neighbors" in graph:
        report["assumptions"].append("Neighbor truncation selects corresponding rows, including at distance ties.")
    if graph.get("image_matching"):
        report["assumptions"].append(
            "Reverse-image matching has unique exact opposites, separated from other candidates by more than "
            "the matching tolerance. View memberships co-transform at distance cutoffs and neighbor ties."
        )


def padding(op, values, inputs):
    """A weighted sum without an explicit mask needs zero weights on every padded slot."""
    if op.kind in ("neighbor_softmax", "mask_neighbors"):
        return True
    if op.kind in ("mul", "head_mul", "scale", "distance_divide"):
        operands = inputs[:1] if op.kind == "distance_divide" else inputs
        return any(values[key].get("zero_on_padding") for key in operands)
    return False
