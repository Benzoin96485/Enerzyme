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


def test_shared_weight_snapshot_isolated_bindings_and_live_versions():
    from enerzyme.models.mp.replay import _shared_snapshot

    model = torch.nn.Linear(3, 3).requires_grad_(False).eval()
    model.other = model.weight
    model.register_buffer("scale", torch.ones(1))
    copy, verify = _shared_snapshot(model)
    assert copy.weight is copy.other and copy.weight is not model.weight
    assert copy.weight.data_ptr() == model.weight.data_ptr()
    assert copy.scale.data_ptr() != model.scale.data_ptr()
    original = copy.weight.clone()
    model.weight = torch.nn.Parameter(torch.randn(3, 3))
    model.scale.zero_()
    verify()
    torch.testing.assert_close(copy.weight, original)
    assert copy.scale.item() == 1
    model.other.detach().add_(1)
    with pytest.raises(ValueError, match="Shared frozen weights"):
        verify()


@pytest.mark.parametrize("embedding", (torch.nn.Embedding, torch.nn.EmbeddingBag))
def test_read_only_snapshot_rejects_renormalizing_lookup_before_warmup(embedding):
    from enerzyme.models.mp.replay import _shared_snapshot

    model = embedding(8, 4, max_norm=1.).eval().requires_grad_(False)
    model.weight.fill_(2.)
    with pytest.raises(ValueError, match="max_norm"):
        _shared_snapshot(model)
    assert (model.weight == 2.).all()


def test_shared_snapshot_cannot_conflate_a_buffer_with_a_parameter():
    from enerzyme.models.mp.replay import _shared_snapshot

    model = torch.nn.Linear(2, 3).eval().requires_grad_(False)
    model.register_buffer("cache", model.weight)
    with pytest.raises(ValueError, match="registered as buffers"):
        _shared_snapshot(model)


def test_shared_snapshot_checks_even_changes_to_underlying_allocation():
    from enerzyme.models.mp.replay import _shared_snapshot

    model = torch.nn.Linear(3, 2)
    with pytest.raises(ValueError, match="frozen parameters"):
        _shared_snapshot(model)
    with torch.inference_mode():
        unversioned = torch.nn.Linear(3, 2).requires_grad_(False)
    with pytest.raises(ValueError, match="version counters"):
        _shared_snapshot(unversioned)
    _, check = _shared_snapshot(model.requires_grad_(False))
    storage = model.weight.untyped_storage()
    storage.resize_(storage.nbytes() * 2)
    with pytest.raises(ValueError, match="Shared frozen weights"):
        check()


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
