"""Follow physical pair energies through actual layer inputs and energy reductions."""

import math

from .continuity import _Fact, _product, _window


def _repulsion_boundary(term, layer, sources, external_cutoff):
    """Bound the window the pair energy actually uses, independently of the Core."""
    from ase.units import Bohr
    from ...layers.screened_zbl import ScreenedZBLRepulsionEnergyLayer, StandardZBLRepulsionEnergyLayer
    from ...layers.zbl import ZBLRepulsionEnergyLayer
    from ..basis.envelope import CUTOFF_REGISTER
    from ..nn.guards import can_inline

    def origin(key):
        return sources.get(term._name_mapping[key])

    name = type(term).__name__
    unknown = _Fact(None, "pair_term_boundary", (name,))
    if not can_inline(term):
        return None, unknown, {}
    radius = min(layer.cutoff_sr, external_cutoff or math.inf)
    if type(term) is ZBLRepulsionEnergyLayer:
        # A supplied cutoff_values_sr overrides the module's own window.
        source = origin("cutoff_values_sr") or term
        if source is not term and (source is not layer or
                layer._name_mapping["cutoff_values_sr"] != term._name_mapping["cutoff_values_sr"]):
            return radius, unknown, {}
        kind = next((k for k, fn in CUTOFF_REGISTER.items() if getattr(source, "cutoff_fn", None) is fn), None)
        width = getattr(source, "cutoff_sr", None)
        fact = _window(name, kind, width, radius) if width is not None else unknown
        if term.switch_off is not None and term._switch is CUTOFF_REGISTER["smooth"]:
            fact = _product((fact, _window("switch_off", "smooth", term.switch_off, radius)))
        return radius, fact, {}
    if type(term) is StandardZBLRepulsionEnergyLayer and term.flavor == "lammps_metal":
        width = term.cutoff_sr
    elif type(term) in (StandardZBLRepulsionEnergyLayer, ScreenedZBLRepulsionEnergyLayer):
        table = term.covalent_radii
        if table.is_meta or table.requires_grad or table.numel() != term.max_Za + 1:
            return radius, unknown, {}
        # Use the checkpoint's radii in the same length units as zbl_sum.
        lo, hi = (table[1:] * (term.bohr / Bohr)).aminmax()
        lower, width = max(2 * float(lo), 1.e-6), max(2 * float(hi), 1.e-6)
        if not (0 < lower <= width < math.inf):
            return radius, unknown, {}
        if lower <= radius < width:
            return radius, _Fact(None, "pair_species_support", (name,)), dict(max_support=width)
    else:
        return radius, unknown, {}
    fact = (_Fact(0, "truncated_pair_term", (name,)) if width > radius
            else _window(name, "polynomial", width, radius))
    return radius, fact, dict(max_support=width)


def _pair_radius(layer):
    from ... import layers as L

    if type(layer) is L.WeightedCoulombEnergyLayer:
        return layer.cutoff
    if type(layer) is L.EwaldElectrostaticEnergyLayer:
        return layer.cutoff_real
    if type(layer) is L.GrimmeD4EnergyLayer:
        declared = getattr(layer, "_cutoff_in_R", None)
        if declared is not None and declared / layer.Bohr_in_R == layer.cutoff:
            return declared
        return None if layer.cutoff is None else layer.cutoff * layer.Bohr_in_R
    if type(layer) is L.ElectrostaticEnergyLayer:
        # Nonpositive values select the full interaction, as does None.
        return layer.cutoff_lr if layer.cutoff_lr and layer.cutoff_lr > 0 else None
    if type(layer) in (L.GrimmeD3EnergyLayer, L.TSQDODispersionEnergyLayer):
        return layer.cutoff_lr
    return NotImplemented


def _pair_window(layer, radius):
    """Order of the zero at the physical term's own cutoff on a fixed branch."""
    from ... import layers as L
    from ..basis.envelope import CUTOFF_REGISTER
    from ..nn.guards import can_inline

    path = (type(layer).__name__,)
    unknown = _Fact(None, "pair_term_boundary", path)
    if not can_inline(layer):
        return unknown
    if type(layer) is L.WeightedCoulombEnergyLayer:
        if not layer.reaction_field:
            return _Fact(0, "hard_pair_cutoff", path)
        # f(R)=0 but f'(R)=-3/((2 epsilon+1) R^2) for finite positive epsilon.
        return _Fact(1, "reaction_field", path) if 0 < layer.epsilon_solvent < math.inf else unknown
    if type(layer) is L.EwaldElectrostaticEnergyLayer:
        return _Fact(0, "ewald_real_cutoff", path)
    if type(layer) is L.TSQDODispersionEnergyLayer:
        if 0 < layer.cutoff_lr_damping < math.inf and layer._switch is CUTOFF_REGISTER["smooth"]:
            return _Fact(3, "window", path)
        return unknown
    if type(layer) is L.ElectrostaticEnergyLayer:
        if layer.flavor == "SO3LR":
            if layer._switch is not CUTOFF_REGISTER["smooth"] or not layer.cuton < radius:
                return unknown
        else:
            # Guard against changing the radius after the shift constants were made.
            if (getattr(layer, "cutoff_lr2", None) != radius * radius
                    or getattr(layer, "two_div_cut", None) != 2 / radius
                    or not 0 < layer.cutoff < math.inf or not 0 <= layer.cuton < layer.cutoff):
                return unknown
            cls = L.ElectrostaticEnergyLayer
            shield = cls._simple_lr_shield if layer.flavor == "PhysNet" else cls._smooth_lr_shield
            bound = getattr(layer, "lr_shield", None)
            if getattr(bound, "__self__", None) is not layer or getattr(bound, "__func__", None) is not shield:
                return unknown
            if layer.flavor == "SpookyNet":
                divisor = (radius**2 + 1.)**1.5
                if (getattr(layer, "rcutconstant", None) != radius / divisor
                        or getattr(layer, "cutconstant", None) != (2 * radius**2 + 1.) / divisor):
                    return unknown
            elif layer.flavor == "PhysNet":
                # The shifted potential evaluated at sqrt(r^2+1) is still
                # nonzero at R. Its coefficient must vanish independently.
                kind = next((k for k, fn in CUTOFF_REGISTER.items() if fn is layer.cutoff_fn), None)
                shield = _window(path[0], kind, layer.cutoff, radius)
                if shield.power is None or shield.power < 2:
                    return shield
            else:
                return unknown
    # Force-shifted Coulomb and damped D3/D4 subtract both the value
    # and slope. Their smooth coordination windows have at least order 2.
    return _Fact(2, "force_shift", path)


def _pair_boundary(layer, sources, external):
    """Resolve the rows actually read before comparing the two possible radii."""
    from ... import layers as L
    from ..fusion import _plain, _fields

    name = type(layer).__name__
    unknown = _Fact(None, "pair_term_boundary", (name,))
    repulsion = "E_zbl_a" in layer._output_fields
    width = _pair_radius(layer)
    if not repulsion and width is NotImplemented:
        return
    if type(layer) is L.WeightedCoulombEnergyLayer and layer.pairs == "all_to_all":
        graph, limit = "molecular", None
    else:
        keys = ("Dij_sr", "idx_i_sr", "idx_j_sr") if repulsion else ("Dij_lr", "idx_i", "idx_j")
        if not set(keys) <= layer._input_fields:
            return "short" if repulsion else "long", None, unknown, {}
        distance, i, j = _fields(layer, keys)
        producer = sources.get(distance)
        if type(producer) is L.RangeSeparationLayer:
            if ((distance, i, j) != _fields(producer, ("Dij_sr", "idx_i_sr", "idx_j_sr"))
                    or any(sources.get(k) is not producer for k in (i, j))
                    or not _plain(producer, "_edge_indices", "_select_edges")):
                return "short", None, unknown, {}
            if repulsion:
                return ("short", *_repulsion_boundary(layer, producer, sources, external))
            graph, limit = "short", min(producer.cutoff_sr, external or math.inf)
        elif (type(producer) is L.DistanceLayer and _plain(producer)
              and (i, j) == _fields(producer, ("idx_i", "idx_j")) == ("idx_i", "idx_j")
              and producer._name_mapping["Dij"] == distance and not repulsion):
            graph, limit = "long", external
        else:
            return "short" if repulsion else "long", None, unknown, {}
    if width is None and limit is None:
        if graph == "molecular":
            return graph, None, unknown, {}  # No radius, but still no periodic images.
        return
    if type(layer) is L.GrimmeD4EnergyLayer and limit and limit / layer.Bohr_in_R == layer.cutoff:
        width = limit  # Avoid a one-ULP round trip through Bohr.
    if width is None or (limit is not None and limit < width):
        return graph, limit, _Fact(0, "truncated_pair_term", (name,)), {}
    if not 0 < width < math.inf:
        return graph, None, unknown, {}
    return graph, width, _pair_window(layer, width), {}


def _counting(layer):
    from ... import layers as L

    if ((type(layer) is L.ElectrostaticEnergyLayer and layer.flavor == "SO3LR"
         and layer.pair_kehalf == 2 * layer.kehalf)
            or (type(layer) is L.TSQDODispersionEnergyLayer and layer.pair_factor == 1)):
        return dict(requires="one_direction_per_pair")
    return {}


def pair_energy_checks(model, external_cutoff, record):
    """Follow mapped pair energies to EnergyReduce, ignoring overwritten fields."""
    from ...layers.denormalize import AtomicAffineLayer
    from ...layers.reduce import EnergyReduceLayer
    from ..fusion import _active, _plain

    sources, terms, molecular = {}, {}, []
    for layer in (*getattr(model, "pre_sequence", ()), model, *model.post_sequence):
        if layer is not model and not _active(model, layer):
            continue
        mapping = getattr(layer, "_name_mapping", {})
        if type(layer) is EnergyReduceLayer:
            keys = layer._input_fields
            if not layer.adapted_relevant_fields:
                keys = keys | layer.get_relevant_input_fields(terms)
            for key in sorted(keys):
                field = mapping.get(key, key)
                if field in terms and (key == "Ea" or key.startswith("E") and key.endswith("a")):
                    graph, radius, fact, info = terms[field]
                    if graph == "molecular":
                        molecular.append(field)
                        if radius is None:
                            continue
                    record(graph, radius, fact.via(field).via("EnergyReduce"), role="pair_energy",
                           output=field, **info)
        for key in getattr(layer, "_output_fields", ()):
            if key == "cutoff_values_sr" and getattr(layer, "cutoff_fn", True) is None:
                continue
            field = mapping.get(key, key)
            previous = terms.pop(field, None)
            if previous and key in getattr(layer, "_input_fields", ()) and type(layer) is not EnergyReduceLayer:
                # A per-species scale and shift preserve continuity in R. Other
                # readers of a live term cannot silently erase its provenance.
                graph, radius, fact, info = previous
                if type(layer) is not AtomicAffineLayer or not _plain(layer):
                    fact = _Fact(None, "pair_term_boundary", fact.path)
                terms[field] = graph, radius, fact.via(type(layer).__name__), info
            elif key.startswith("E_") and key.endswith("_a"):
                result = _pair_boundary(layer, sources, external_cutoff)
                if result:
                    graph, radius, fact, info = result
                    terms[field] = graph, radius, fact, dict(operation=type(layer).__name__, **_counting(layer), **info)
            sources[field] = layer
    return molecular


def post_pair_consumers(model):
    """Terms that read the original pair list independently of the local cutoff."""
    result = []
    from ... import layers as L
    from ..fusion import _active

    pairs = {"idx_i", "idx_j", "idx_i_lr", "idx_j_lr", "Dij_lr", "vij_lr", "offsets"}
    for layer in model.post_sequence:
        if not _active(model, layer):
            continue
        mapping = getattr(layer, "_name_mapping", {})
        fields = {mapping.get(k, k) for k in getattr(layer, "_input_fields", ())}
        if not fields.intersection(pairs):
            continue
        if type(layer) is L.WeightedCoulombEnergyLayer and layer.pairs == "all_to_all":
            continue
        entry = dict(layer=type(layer).__name__, fields=sorted(fields & pairs), **_counting(layer))
        radius = _pair_radius(layer)
        if radius is not NotImplemented:
            entry["radius"] = radius
        result.append(entry)
    return result
