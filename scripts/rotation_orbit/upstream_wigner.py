"""Compare one unmasked JD call with the pinned upstream source on identical frames."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from .backend import environment
from .ethanol import TRAIN, batch, digest, forward, load

FIXTURE = Path(__file__).resolve().parents[2]/"test/fixtures/equiformer_v3_upstream"
COMMIT = "a7300c58df683dc99cb48027d5bfd4c887486c48"


def fixture_class():
    """Load the test fixture only for this comparison."""
    if (FIXTURE/"COMMIT_SHA").read_text().strip() != COMMIT:
        raise ValueError("Recheck the pinned implementation before changing the comparison.")
    with patch.dict(sys.modules), patch.object(sys, "path", [str(FIXTURE), *sys.path]):
        for name in ("eqv3_so3", "edge_rot_mat", "wigner"):
            sys.modules.pop(name, None)
        return import_module("eqv3_so3").SO3Rotation


def compare(device, data, model):
    model = model.to(device, torch.float32).eval()
    backend = model.requires.rotations[0].backend
    if backend.use_rotation_mask or backend.cartesian is not None:
        raise ValueError("Expected the unmasked JD implementation.")
    inputs, _ = batch(data, list(range(TRAIN, TRAIN+12)), device, torch.float32)
    with patch.object(backend, "_rotation_to_wigner_matrix", wraps=backend._rotation_to_wigner_matrix) as frames:
        forward(model, inputs)
        if frames.call_count != 1:
            raise ValueError("Expected one shared edge frame.")
        x = frames.call_args.args[0].detach().clone().requires_grad_()
    if x.shape != (864, 3, 3):
        raise ValueError("Expected 12 complete ethanol graphs.")
    ref = backend._rotation_to_wigner_matrix(x.double(), 0, backend.lmax).detach()
    fixture = fixture_class()(backend.lmax, backend.mmax, use_rotation_mask=False).to(device)
    for amp in (False, True):
        prev = None
        for impl, b in [("upstream", fixture), ("enerzyme", backend)]:
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                w = b._rotation_to_wigner_matrix(x, 0, backend.lmax)
            a = w.detach().double()
            gram = a.mT @ a - torch.eye(a.shape[1], dtype=a.dtype, device=device)
            row = dict(device=environment(device), commit=COMMIT, edges=len(x), impl=impl,
                       fixture={f: digest(FIXTURE/f) for f in ("eqv3_so3.py", "wigner.py", "Jd.pt")},
                       autocast=amp, shape=list(w.shape), connected=w.requires_grad,
                       max_error=(a-ref).norm(dim=(1, 2)).max().item(),
                       max_gram=gram.norm(dim=(1, 2)).max().item())
            if prev is not None:
                row["max_upstream_difference"] = (a-prev).abs().max().item()
            yield row
            prev = a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for row in compare(torch.device(args.device), *load(args.data, args.checkpoint)):
        print(json.dumps(dict(row, checkpoint=digest(args.checkpoint)), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
