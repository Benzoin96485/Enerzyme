"""Compare the executed and reconstructed coordinate pullbacks on isolated CPU fixtures."""

import argparse
import json

import numpy as np
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.layers.drude import DrudeEnergyLayer
from enerzyme.models.mp.recipe import measure_force_response
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import make_batch, random_molecules, role_probe_inputs


PRESETS = ("equiformer", "equiformer_v2", "equiformer_v3", "tece", "spinconv", "penne")


def records(preset, *, steps=(1.e-5,)):
    sample, = random_molecules(42, [5], density=.14)
    direction = torch.from_numpy(np.random.default_rng(18).normal(size=sample["Ra"].shape))
    axis = direction.new_tensor([.37, -.18, .86])
    rotation = torch.linalg.matrix_exp(torch.linalg.cross(axis.expand(3, 3), torch.eye(3, dtype=axis.dtype), dim=-1))
    for backend in ("native", "recipe"):
        torch.manual_seed(105)
        model = build_model(preset, build_params={"block_backend": backend}, verbose=0).double().eval()
        if backend == "native":
            _activate_zero_matrices(model, .02)
            weights = model.state_dict()
        else:
            model.load_state_dict(weights, strict=True)
        data = role_probe_inputs(model, make_batch([sample]))
        layers = [m for m in model.modules() if isinstance(m, DrudeEnergyLayer)]
        for tolerance in ((None, 1.e-8, 1.e-11) if layers else (None,)):
            if tolerance:
                for layer in layers:
                    layer.scf_tol = tolerance

            def run(rotated=False, **options):
                torch.manual_seed(20)
                batch = dict(data, Ra=data["Ra"] @ rotation.T) if rotated else data
                return measure_force_response(model, batch, **options)

            # Check the Jacobian envelope once per pose. The step only affects the slope probes.
            reference = run(direction=direction, step=steps[0])
            controls = [reference["slope"]]
            controls.extend(run(direction=direction, step=h, jacobians=False)["slope"] for h in steps[1:])
            rotated = run(rotated=True)

            def defect(include_gap):
                def force(row):
                    y = torch.tensor(row["executed"], dtype=torch.double)
                    return y + torch.tensor(row["correction"], dtype=y.dtype) if include_gap else y
                return float((force(rotated) @ rotation - force(reference)).norm())

            yield dict(preset=preset, backend=backend, tolerance=layers[0].scf_tol if layers else None,
                       controls=controls, executed_rotation=defect(False), restored_rotation=defect(True),
                       rotated_gap=rotated["force_gap"], **reference)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit response", description=__doc__)
    parser.add_argument("presets", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    for name in args.presets or PRESETS:
        for row in records(name, steps=(1.e-5, 2.e-5, 5.e-6)):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
