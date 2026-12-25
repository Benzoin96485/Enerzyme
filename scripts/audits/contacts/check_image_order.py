"""Measure reciprocal distances before and after translating a fixed periodic pair list."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from enerzyme.data.neighbor_list import cutoff_neighbor_list
from enerzyme.models.layers.geometry import DistanceLayer, radial_distance
from enerzyme.models.mp.precision_identity import numerical_target


def probe(positions, cell, device, cutoff, skin, translations):
    x = torch.as_tensor(positions, dtype=torch.float32, device=device)
    # Build once on the untranslated positions. Comparing the same candidate
    # rows isolates arithmetic from a change of the neighbor finder.
    i, j, offsets = cutoff_neighbor_list(x.double().cpu().numpy(), cutoff + skin, cell, True)
    forward = np.lexsort((*offsets.T, j, i))
    reverse = np.lexsort((*(-offsets).T, i, j))
    if (not np.array_equal(i[forward], j[reverse]) or not np.array_equal(j[forward], i[reverse])
            or not np.array_equal(offsets[forward], -offsets[reverse])):
        raise ValueError("Expected a reciprocal periodic candidate list.")
    count = len(i)
    # Only nonzero shifts can distinguish the two evaluation orders.
    mask = offsets.any(axis=1)
    if not mask.any():
        raise ValueError("No periodic image candidates in this frame.")
    i, j, shifts = (torch.as_tensor(v[mask], device=device) for v in (i, j, offsets))
    shifts = shifts.float()
    layer = DistanceLayer()
    layer.with_vector_on()
    original = radial_distance(x[j].double() - x[i].double() + shifts.double())
    for translation in translations:
        p = x + translation
        ideal = radial_distance(p[j].double() - p[i].double() + shifts.double())
        for name in ("shift_first", "distance_layer"):
            if name == "shift_first":
                a = radial_distance((p[j] + shifts) - p[i])
                b = radial_distance((p[i] - shifts) - p[j])
            else:
                a = layer.get_output(p, i, j, shifts)["Dij"]
                b = layer.get_output(p, j, i, -shifts)["Dij"]
            mismatch = (a < cutoff) != (b < cutoff)
            yield dict(
                method=name, translation=translation, candidates=count, images=len(i),
                unequal=int((a != b).sum()), split=int(mismatch.sum()),
                max_discrepancy=float((a - b).abs().max()),
                rms_stored=float((a - ideal).square().mean().sqrt()),
                rms_untranslated=float((a - original).square().mean().sqrt()),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="NPZ with R and a fixed periodic cell")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cutoff", type=float, default=5.)
    parser.add_argument("--skin", type=float, default=.05)
    parser.add_argument("--translate", type=float, nargs="+", default=[0., 256., 4096.])
    args = parser.parse_args()
    if (not 0 < args.cutoff < math.inf or not 0 <= args.skin < math.inf
            or not all(map(math.isfinite, args.translate))):
        parser.error("Use a positive cutoff, nonnegative skin and finite translations.")
    device = torch.device(args.device)
    target = numerical_target(device)
    with np.load(args.frames, allow_pickle=False) as data:
        for frame, x in enumerate(data["R"]):
            for r in probe(x, data["cell"], device, args.cutoff, args.skin, args.translate):
                print(json.dumps(dict(target=target, frame=frame, cutoff=args.cutoff, skin=args.skin, **r),
                                 allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
