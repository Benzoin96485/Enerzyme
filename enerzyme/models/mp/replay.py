"""CUDA Graph execution for frozen models with mutable Cartesian positions."""

from typing import Callable, Mapping, Optional

import torch
from torch import Tensor

from .nn.md_kernels import md_kernel_settings


class EnergyForceReplay:
    """Capture one energy/force step and replay it at new positions.

    Subclasses prepare and retain all static tensors (including model weights)
    for the graph lifetime, then call ``_record`` with a step reading
    ``self.positions``. Override ``_evaluate`` for model-specific validity
    checks and eager retries. Calls on the same graph must be serialized.
    Capture a new graph after changing deterministic or MD kernel settings.
    """

    def __init__(self, positions: Tensor, *, skin: Optional[float] = None):
        if not positions.is_cuda:
            raise ValueError(f"{type(self).__name__} requires CUDA positions")
        if skin is not None:
            if not 0 < skin < float("inf"):
                raise ValueError("skin must be finite and positive")
            self.skin = skin
            self.reference = positions.detach().clone()
        self.positions = positions.detach().clone().requires_grad_()

    def _record(self, step: Callable[[], Mapping[str, Tensor]]) -> None:
        # Replay bypasses Python dispatch. A stricter request after capture
        # cannot turn off atomic reductions in an already recorded graph.
        self._determinism = torch.get_deterministic_debug_mode()
        self._kernel_settings = md_kernel_settings()
        # Force layers differentiate energy wrt positions, even in eval mode.
        with torch.cuda.device(self.positions.device), torch.enable_grad():
            stream = torch.cuda.Stream(device=self.positions.device)
            current = torch.cuda.current_stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    step()
            current.wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                out = step()
                self.energy, self.forces = out["E"].detach(), out["Fa"].detach()

    def _skin_expired(self, positions: Tensor) -> Tensor:
        """Keep the predicate on device so it can be combined with other checks."""
        return (positions - self.reference).square().sum(-1).amax() >= (0.5 * self.skin) ** 2

    def _replay(self, positions: Tensor) -> None:
        self.positions.copy_(positions)
        self.graph.replay()

    def _outputs(self) -> tuple[Tensor, Tensor]:
        # The next replay will overwrite the graph's output buffers.
        return self.energy.clone(), self.forces.clone()

    def _evaluate(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        self._replay(positions)
        return self._outputs()

    def __call__(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        if (positions.shape != self.positions.shape or positions.device != self.positions.device
                or positions.dtype != self.positions.dtype):
            raise ValueError("Expected the captured position shape, device and dtype")
        if (torch.get_deterministic_debug_mode() != self._determinism
                or md_kernel_settings() != self._kernel_settings):
            raise ValueError("Capture a new CUDA graph after changing deterministic or MD kernel settings")
        with torch.cuda.device(self.positions.device), torch.no_grad():
            return self._evaluate(positions)
