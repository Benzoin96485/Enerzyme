IS_INT = 1
IS_ROUNDED = 2
IS_ATOMIC = 4
REQUIRES_GRAD = 8
IS_IDX = 16
IS_TARGET = 32
IS_GRAD = 64
TENSOR_RANK_BIT = 8
TENSOR_RANK_BASE = 2 << TENSOR_RANK_BIT
DATA_TYPES = {
    "N": IS_INT | IS_IDX,
    "Za": IS_INT | IS_ATOMIC,
    "Ra": IS_ATOMIC | (TENSOR_RANK_BASE * 1) | REQUIRES_GRAD,
    "Q": IS_ROUNDED | IS_TARGET,
    "Qa": IS_ATOMIC | IS_TARGET,
    "Q_init_a": IS_ATOMIC,
    "Q_flow_a": IS_ATOMIC,
    "S": IS_ROUNDED | IS_TARGET,
    "Sa": IS_ATOMIC | IS_TARGET,
    "S_init_a": IS_ATOMIC,
    "S_flow_a": IS_ATOMIC,
    "E": IS_TARGET,
    "Embd": IS_TARGET,  # Many-body dispersion energy per structure
    "Fa": IS_ATOMIC | (TENSOR_RANK_BASE * 1) | IS_TARGET | IS_GRAD,
    "M2": TENSOR_RANK_BASE * 1 | IS_TARGET,
    "M2a": IS_ATOMIC | (TENSOR_RANK_BASE * 1) | IS_TARGET,
    # CHGNet site magnetic-moment magnitude. Scalar, nonnegative, per atom.
    "Ma": IS_ATOMIC | IS_TARGET,
    # ||M2|| from EquivariantDipole(predict_magnitude=true). Scalar, so metric
    # keys such as M2mag_mae split into one target name.
    "M2mag": IS_TARGET,
    # Molecular polarizability [3, 3] from EquivariantPolarizability or
    # DerivativePolarizability.
    "polarizability": TENSOR_RANK_BASE * 2 | IS_TARGET,
    "idx_i": IS_INT | IS_IDX,
    "idx_j": IS_INT | IS_IDX,
    "N_pair": IS_INT | IS_IDX,
    # Per-pair Cartesian shift vector (cutoff_neighbor_list); float, but IS_IDX so
    # the generic per-key batch dispatch skips it (variable length, like idx_i/idx_j)
    # and leaves it to the dedicated pair-list handling in enerzyme/tasks/batch.py.
    "offsets": IS_IDX,
    # E2Former-LSR / BRICS fragment labels (optional Datahub fields)
    "cluster_ids": IS_INT | IS_ATOMIC,
    "cluster_centers": IS_ATOMIC | (TENSOR_RANK_BASE * 1),
    # Fixed molecular topology, 1 only for the oxygen of an intact water.
    "hoh_o_mask": IS_INT | IS_ATOMIC,
    # Periodic boundary conditions: molecular (one per datapoint, not atomic),
    # consumed by the "cutoff" neighbor list builder and DistanceLayer's offsets.
    "cell": TENSOR_RANK_BASE * 2,
    "pbc": IS_INT | (TENSOR_RANK_BASE * 1),
}

def is_int(k):
    return bool(DATA_TYPES.get(k, 0) & IS_INT)

def is_rounded(k):
    return bool(DATA_TYPES.get(k, 0) & IS_ROUNDED)

def is_atomic(k):
    return bool(DATA_TYPES.get(k, 0) & IS_ATOMIC)

def requires_grad(k):
    return bool(DATA_TYPES.get(k, 0) & REQUIRES_GRAD)

def is_idx(k):
    return bool(DATA_TYPES.get(k, 0) & IS_IDX)

def is_target(k):
    return bool(DATA_TYPES.get(k, 0) & IS_TARGET)

def is_target_uq(k):
    if k.endswith("_var") or k.endswith("_std"):
        target = k[:-4]
        return is_target(target)
    return False

def is_grad(k):
    if bool(DATA_TYPES.get(k, 0) & IS_GRAD) or k.endswith("_grad"):
        return True
    return False

def get_tensor_rank(k):
    return bool(DATA_TYPES.get(k, 0) >> TENSOR_RANK_BIT)

TYPE_ATTRS = {
    "is_atomic": IS_ATOMIC,
}

def register_data_type(k, **type_info):
    DATA_TYPES[k] = 0
    for type_attr, v in type_info.items():
        if v is True:
            DATA_TYPES[k] |= TYPE_ATTRS[type_attr]
        else:
            DATA_TYPES[k] &= ~TYPE_ATTRS[type_attr]
        

def ase_multiplicity(info):
    """Return the spin multiplicity (2S + 1) encoded by ASE metadata."""
    from numbers import Real

    multiplicity = None
    for key in ("multiplicity", "spin"):
        if key not in info:
            continue
        value = info[key]
        if (not isinstance(value, Real) or isinstance(value, bool)
                or not float(value).is_integer() or value < 1):
            raise ValueError(f"Expected a positive integer multiplicity in {key}.")
        if multiplicity is not None and multiplicity != value:
            raise ValueError("Inconsistent spin and multiplicity metadata.")
        multiplicity = int(value)
    return 1 if multiplicity is None else multiplicity


def ase_electronic_inputs(info):
    """Read only declared ASE fields. An absent charge can mean sum(Q_init_a)."""
    if ambiguous := {"Q", "S"} & info.keys():
        raise ValueError(f"Remove {sorted(ambiguous)} from ASE metadata. "
                         "Use charge for Q and multiplicity for S + 1.")
    state = {}
    if "charge" in info:
        state["Q"] = info["charge"]
    if "spin" in info or "multiplicity" in info:
        state["S"] = ase_multiplicity(info) - 1
    return state


__all__ = ["is_int", "is_rounded", "is_atomic", "requires_grad", "is_idx", "get_tensor_rank", "is_target", "is_target_uq", "register_data_type", "is_grad"]