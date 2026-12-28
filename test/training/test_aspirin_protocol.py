"""Cross-device sampling in the small fixed-design training example."""
from pathlib import Path

import numpy as np
import pytest
import torch

from enerzyme.certification.inputs import tensor_digest
from scripts.audits.contacts.train_aspirin_contacts import train


def test_shared_batches_do_not_depend_on_initialization_or_target(tmp_path):
    path = tmp_path / "synthetic.npz"
    recipe = Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml"
    xyz = np.zeros((1256, 2, 3))
    xyz[:, 1, 0] = 1.
    np.savez(path, z=[1, 1], R=xyz, F=xyz, E=np.arange(len(xyz), dtype=float),
             index=np.r_[0:256, 4096:5096])
    ids = torch.randint(256, 1206, (3, 8), generator=torch.Generator().manual_seed(713))
    runs = [("cpu", 41), ("cpu", 42)]
    if torch.cuda.is_available():
        runs.append(("cuda", 41))
    initial = {}
    for device, seed in runs:
        output = tmp_path / f"{device}-{seed}.pt"
        result = train(path, output, 3, recipe=recipe, seed=seed, device=device, batch_seed=713)
        assert result["batches"] == tensor_digest([("ids", ids)])
        assert result["initial"] == initial.setdefault(seed, result["initial"])
        ckpt = torch.load(output, map_location="cpu", weights_only=True)
        assert ckpt["batch_seed"] == result["batch_seed"] == 713
        assert torch.equal(ckpt["sampled_ids"], ids[:ckpt["step"]])
    assert initial[41] != initial[42]


@pytest.mark.parametrize("options", [{"replay": True}, {"channel_schedule": "direct"}])
def test_cpu_training_rejects_cuda_only_requests(options):
    with pytest.raises(ValueError, match="require CUDA"):
        train(None, None, 1, device="cpu", **options)
