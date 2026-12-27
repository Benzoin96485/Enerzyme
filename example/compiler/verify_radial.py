"""Compare contact probes before and after the last radial feature writer."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from enerzyme import assess
from enerzyme.diagnostics import compare_assessments
from enerzyme.models.presets.recipe import default_layers, resolve_pipeline


def probe(root):
    crossing = root / "crossing.npz"
    xyz = [[[0., 0., 0.], [r, 0., 0.], [-1.2, 0., 0.]] for r in (4.5, 5.5)]
    np.savez(crossing, z=[6, 8, 1], R=xyz)
    name, _, params = resolve_pipeline(Path(__file__).with_name("first_network.yaml"))
    spec = params["recipe"]
    # Move the gate out of the Core. A bias would survive a zero basis.
    spec["blocks"]["exchange"]["ops"][:2] = [["weight", "linear_no_bias", "rbf", "C"]]
    for basis in ("PairGaussianRBF", "SpeciesGaussianRBF", "BesselRBF"):
        layers = default_layers(spec)
        layers[1]["params"].update(cutoff_fn="cosine", apply_cutoff_fn=True)
        options = {"flavor": "painn"} if basis == "BesselRBF" else {}
        layers.insert(2, dict(name=basis, params=options))
        reports = []
        for window in (False, True):
            if window:
                layers.insert(4, dict(name="RadialWindow", params=dict(envelope="polynomial", envelope_p=6)))
            entry = dict(architecture=name, layers=layers, build_params=params)
            path = root / f"{basis}-{window}.yaml"
            path.write_text(yaml.safe_dump({"Modelhub": {"internal_FFs": {"FF01": entry}}}))
            report = assess(path, trajectory=crossing, cutoff=5., init_seed=147, dtype=torch.double,
                            limits={"contact_work": 1.e-8, "contact_dF": 1.e-6})
            reports.append(report)
            print(basis, window, report["status"], report["metrics"])
        assert compare_assessments(*reports)["same_tensors"] == dict(parameters=True, buffers=True)
        assert [r["status"] for r in reports] == ["fail", "pass"]


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        probe(Path(tmp))
