"""A fixed-graph all-rotation bound and optional certified lower witnesses."""

from .api import _overall, _precision
from .report import CertificationReport, budget


def _interior(data, cutoff):
    """Prove the range mask once. Orthogonal actions preserve each squared length."""
    from flint import arb

    from ._orbit.jets import balls

    pos, offsets = balls(data["Ra"].numpy()), balls(data["offsets"].numpy())
    active = []
    for k, (i, j) in enumerate(zip(data["idx_i"].tolist(), data["idx_j"].tolist(), strict=True)):
        v = pos[j]+offsets[k]-pos[i]
        r = (v @ v + arb(3e-30)).sqrt()
        if r < cutoff:
            active.append(k)
        elif not r > cutoff:
            raise ValueError("Cannot separate an edge from the short-range cutoff.")
    return dict(data, **{key: data[key][active] for key in ("offsets", "idx_i", "idx_j")})


def _poses(witness):
    from .inputs import _real

    try:
        q = _real(witness, "witness")
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("A witness needs two finite real 3 by 3 sets of rotation seeds.") from error
    if q.shape != (2, 3, 3):
        raise ValueError("A witness needs two finite 3 by 3 sets of rotation seeds.")
    return q.tolist()


def rigorous(model, data, fields, tolerance, *, bits=320, witness=None, search_rotations=0, max_response=False,
             witness_only=False):
    """Bound the orbit diameter of the real source energy and executed force."""
    if type(search_rotations) is not int or (search_rotations != 0 and search_rotations < 64):
        raise ValueError("Use zero or at least 64 trial rotations.")
    if witness is not None and search_rotations:
        raise ValueError("Either provide witness seeds or search for them.")
    if witness is not None:
        witness = _poses(witness)
    scope = "SO(3) diameter of one real source graph with stored constants and executed AD, model units"
    if witness_only:
        scope = "Lower bound only on the " + scope
    assumptions = [
        "Fixed directed graph, branch and image offsets co-rotated with coordinates.",
        "Energy differences are absolute. Fa uses the Frobenius norm after pulling forces back.",
        "Tables and weights of the CPU FP64 source are exact inputs. No device rounding is included.",
        "The force follows the implemented derivative rules, including any detached maxima.",
    ]
    with _precision(bits):
        from ._orbit.proof import compiled_reference, enclose, rotation
        from ._witness import search
        from .binding import reference_model

        if witness is not None:
            # Reject singular seeds before doing the full all-rotation calculation.
            for pose in witness:
                rotation(pose)
        try:
            target, binding = reference_model(model, data)
            graph = _interior(data, target.recipe_spec["cutoff"])
            evidence = dict(bits=bits, binding=binding, interior_edges=len(graph["idx_i"]))
            upper = {}
            if not witness_only:
                stages, response = {}, {} if max_response else None
                compiled_reference(target, graph, stages, response=response)
                upper = stages.pop("energy")
                evidence.update(output=upper, transfers=stages)
                if response is not None:
                    evidence["maximum_response"] = response
            if search_rotations:
                evidence["search"] = search(target, graph, count=search_rotations)
            replay, checks = {}, {}
            for field in fields:
                label, key = {"E": ("energy", "value"), "Fa": ("force", "jacobian")}[field]
                seeds = evidence["search"][label+"_search"]["poses"] if search_rotations else witness
                if seeds is not None:
                    # Ignore any prior gaps or model identifiers. Only reuse pose seeds.
                    if not replay or seeds != replay["poses"]:
                        replay = dict(poses=seeds, **enclose(target, graph, seeds))
                    evidence.setdefault("witness", {})[field] = dict(poses=seeds, interval=replay[label])
                checks[field] = budget(None if witness_only else upper[key], tolerance.get(field), replay.get(label))
        except (ValueError, NotImplementedError) as e:
            return CertificationReport("rigorous", "unsupported", scope, evidence=dict(reason=str(e), bits=bits),
                                       assumptions=assumptions)
        if "preset" in binding:
            assumptions.append("The registered named adapter faithfully describes the source. "
                               "The identity-pose transfer control is empirical.")
        if {"Q", "S"} & graph.keys():
            assumptions.append("Fixed charge and spin metadata are unused by the verified source.")
        return CertificationReport("rigorous", _overall(checks), scope, checks, evidence, assumptions)
