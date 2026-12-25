"""The frozen inference contract, independent of any model's neighbor policy."""

import pytest
import torch

from enerzyme.models.mp.replay import EnergyForceReplay
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels


class _Quadratic(EnergyForceReplay):
    def __init__(self, positions):
        super().__init__(positions, skin=0.5)
        self._record(self._step)

    def _step(self):
        energy = self.positions.square().sum()
        force = -torch.autograd.grad(energy, self.positions)[0]
        return {"E": energy, "Fa": force}


def test_replay_rejects_cpu_positions():
    with pytest.raises(ValueError, match="CUDA positions"):
        _Quadratic(torch.zeros(2, 3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
def test_replay_retains_results_and_checks_inputs():
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        positions = torch.zeros(2, 3, device="cuda")
        replay = _Quadratic(positions)
        positions[1, 2] = 0.125
        assert not replay._skin_expired(positions)
        first = replay(positions)
        positions[1, 2] = 0.25
        assert replay._skin_expired(positions)
        second = replay(positions)
        torch.testing.assert_close(first, ((positions / 2).square().sum(), -positions))
        torch.testing.assert_close(second, (positions.square().sum(), -2 * positions))
        assert all(not tensor.requires_grad for tensor in (*first, *second))
        for invalid in (positions[:1], positions.double(), positions.cpu()):
            with pytest.raises(ValueError, match="shape, device and dtype"):
                replay(invalid)
        mode = torch.get_deterministic_debug_mode()
        try:
            torch.set_deterministic_debug_mode((mode + 1) % 3)
            with pytest.raises(ValueError, match="Capture a new CUDA graph"):
                replay(positions / 2)
        finally:
            torch.set_deterministic_debug_mode(mode)
        with md_inference_kernels(False), pytest.raises(ValueError, match="MD kernel settings"):
            replay(positions / 2)
        torch.testing.assert_close(replay.positions, positions)
        torch.testing.assert_close(replay(positions), second)
