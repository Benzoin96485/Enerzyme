"""U-matrix symmetric tensor contractions used by MACE."""

from typing import Dict, Optional, Union

from e3nn.o3 import Irreps
from e3nn.util.jit import compile_mode
from opt_einsum_fx import optimize_einsums_full
import torch
from torch import Tensor, nn
from torch.nn import Module, ModuleList, Parameter, ParameterList

from ...backend_precision import full_precision_matmul
from ...nn.guards import can_inline, generated_signature
from .tools import U_matrix_real


BATCH_EXAMPLE = 10
ALPHABET = ["w", "x", "v", "n", "z", "r", "t", "y", "u", "o", "p", "s"]


@compile_mode("script")
class Contraction(Module):
    def __init__(
        self,
        irreps_in: Irreps,
        irrep_out: Irreps,
        correlation: int,
        internal_weights: bool = True,
        num_elements: Optional[int] = None,
        weights: Optional[Tensor] = None,
    ) -> None:
        super().__init__()

        self.num_features = irreps_in.count((0, 1))
        self.coupling_irreps = Irreps([irrep.ir for irrep in irreps_in])
        self.correlation = correlation
        dtype = torch.get_default_dtype()
        for nu in range(1, correlation + 1):
            U_matrix = U_matrix_real(
                irreps_in=self.coupling_irreps,
                irreps_out=irrep_out,
                correlation=nu,
                dtype=dtype,
            )[-1]
            self.register_buffer(f"U_matrix_{nu}", U_matrix)

        # Tensor contraction equations
        self.contractions_weighting = ModuleList()
        self.contractions_features = ModuleList()

        # Create weight for product basis
        self.weights = ParameterList([])

        for i in range(correlation, 0, -1):
            # Shapes definying
            num_params = self.U_tensors(i).size()[-1]
            num_equivariance = 2 * irrep_out.lmax + 1
            num_ell = self.U_tensors(i).size()[-2]

            if i == correlation:
                parse_subscript_main = (
                    [ALPHABET[j] for j in range(i + min(irrep_out.lmax, 1) - 1)]
                    + ["ik,ekc,bci,be -> bc"]
                    + [ALPHABET[j] for j in range(i + min(irrep_out.lmax, 1) - 1)]
                )
                graph_module_main = torch.fx.symbolic_trace(
                    lambda x, y, w, z: torch.einsum(
                        "".join(parse_subscript_main), x, y, w, z
                    )
                )

                # Optimizing the contractions
                self.graph_opt_main = optimize_einsums_full(
                    model=graph_module_main,
                    example_inputs=(
                        torch.randn(
                            [num_equivariance] + [num_ell] * i + [num_params]
                        ).squeeze(0),
                        torch.randn((num_elements, num_params, self.num_features)),
                        torch.randn((BATCH_EXAMPLE, self.num_features, num_ell)),
                        torch.randn((BATCH_EXAMPLE, num_elements)),
                    ),
                )
                # Parameters for the product basis
                w = Parameter(
                    torch.randn((num_elements, num_params, self.num_features))
                    / num_params
                )
                self.weights_max = w
            else:
                # Generate optimized contractions equations
                parse_subscript_weighting = (
                    [ALPHABET[j] for j in range(i + min(irrep_out.lmax, 1))]
                    + ["k,ekc,be->bc"]
                    + [ALPHABET[j] for j in range(i + min(irrep_out.lmax, 1))]
                )
                parse_subscript_features = (
                    ["bc"]
                    + [ALPHABET[j] for j in range(i - 1 + min(irrep_out.lmax, 1))]
                    + ["i,bci->bc"]
                    + [ALPHABET[j] for j in range(i - 1 + min(irrep_out.lmax, 1))]
                )

                # Symbolic tracing of contractions
                graph_module_weighting = torch.fx.symbolic_trace(
                    lambda x, y, z: torch.einsum(
                        "".join(parse_subscript_weighting), x, y, z
                    )
                )
                graph_module_features = torch.fx.symbolic_trace(
                    lambda x, y: torch.einsum("".join(parse_subscript_features), x, y)
                )

                # Optimizing the contractions
                graph_opt_weighting = optimize_einsums_full(
                    model=graph_module_weighting,
                    example_inputs=(
                        torch.randn(
                            [num_equivariance] + [num_ell] * i + [num_params]
                        ).squeeze(0),
                        torch.randn((num_elements, num_params, self.num_features)),
                        torch.randn((BATCH_EXAMPLE, num_elements)),
                    ),
                )
                graph_opt_features = optimize_einsums_full(
                    model=graph_module_features,
                    example_inputs=(
                        torch.randn(
                            [BATCH_EXAMPLE, self.num_features, num_equivariance]
                            + [num_ell] * i
                        ).squeeze(2),
                        torch.randn((BATCH_EXAMPLE, self.num_features, num_ell)),
                    ),
                )
                self.contractions_weighting.append(graph_opt_weighting)
                self.contractions_features.append(graph_opt_features)
                # Parameters for the product basis
                w = Parameter(
                    torch.randn((num_elements, num_params, self.num_features))
                    / num_params
                )
                self.weights.append(w)
        if not internal_weights:
            self.weights = weights[:-1]
            self.weights_max = weights[-1]

        # Two or more lower powers can share one channel-major layout.
        # Keep the generated expressions to recognize edited FX programs.
        if num_elements == 1 and correlation >= 3:
            self._generated_programs = self._programs()
            # Flattening the U axes and using mm requires the original axes
            # and exact coefficient widths. The generated terms can broadcast.
            self._shared_shapes = tuple(
                tuple(self._buffers[f"U_matrix_{nu}"].shape) for nu in range(correlation, 0, -1)
            )

    def forward(self, x: Tensor, y: Tensor, species: Optional[Tensor] = None):
        if species is not None:
            return self._species_contraction(x, species)
        out = self.graph_opt_main(
            self.U_tensors(self.correlation),
            self.weights_max,
            x,
            y,
        )
        if not torch.jit.is_scripting() and not torch.compiler.is_compiling():
            if self._shared_element(x, y):
                return self._shared_tail(x, y, out)
        for i, (weight, contract_weights, contract_features) in enumerate(
            zip(self.weights, self.contractions_weighting, self.contractions_features)
        ):
            c_tensor = contract_weights(
                self.U_tensors(self.correlation - i - 1),
                weight,
                y,
            )
            c_tensor = c_tensor + out
            out = contract_features(c_tensor, x)

        return out.view(out.shape[0], -1)

    def _programs(self):
        return tuple(
            generated_signature(m)
            for m in (self.graph_opt_main, *self.contractions_weighting, *self.contractions_features)
        )

    def _shared_element(self, x: Tensor, y: Tensor) -> bool:
        # Parametrizations may sample a mask or update state on every read.
        # Exclude them before inspecting any of the weights.
        return (
            type(x) is Tensor and type(y) is Tensor and not torch.jit.is_tracing()
            and (x.device.type == "cpu" or (x.is_cuda and x.dtype == torch.float64))
            and not torch.is_autocast_enabled(x.device.type)
            and x.layout == y.layout == torch.strided
            and type(self) is Contraction and type(self.weights) is ParameterList
            and hasattr(self, "_generated_programs") and self.correlation >= 3
            and "U_tensors" not in vars(self)
            and len(getattr(self, "_shared_shapes", ())) == self.correlation
            and x.dtype in (torch.float32, torch.float64) and x.dtype == y.dtype == self.weights_max.dtype
            and (x.dtype == torch.float64 or full_precision_matmul())
            and x.ndim == 3 and x.numel() > 0 and y.shape == (x.size(0), 1)
            # A scalar-only CUDA layout would create one 1x1 bmm per site and channel.
            and (not x.is_cuda or x.size(2) > 1)
            and x.size(1) == self.num_features and x.size(2) == self._shared_shapes[-1][-2]
            and len(self.weights) == self.correlation - 1
            and all(
                getattr(self, f"U_matrix_{self.correlation - i}").shape == shape
                and w.shape == (1, shape[-1], self.num_features) and w.dtype == x.dtype
                for i, (w, shape) in enumerate(zip((self.weights_max, *self.weights), self._shared_shapes))
            )
            and self._generated_programs == self._programs()
            and all(can_inline(m) for m in self.modules())
        )

    def _shared_tail(self, x: Tensor, y: Tensor, out: Tensor) -> Tensor:
        """Keep the high-order einsum's channel-major layout through the lower powers."""
        n, c, a = x.shape
        out = out.transpose(0, 1).flatten(2)
        features = x.transpose(0, 1).reshape(c * n, a, 1)
        for i, weight in enumerate(self.weights):
            basis = self.U_tensors(self.correlation - i - 1).flatten(0, -2)
            coeff = weight[0].t() @ basis.t()
            # Broadcast the shared coefficients inside the sum. The site
            # attribute y may vary and may itself depend on coordinates.
            polynomial = torch.addcmul(out, coeff.unsqueeze(1), y.unsqueeze(0))
            out = polynomial.reshape(c * n, -1, a).bmm(features).reshape(c, n, -1)
        return out.transpose(0, 1).contiguous().view(n, -1)

    def _species_contraction(self, x: Tensor, species: Tensor) -> Tensor:
        """Evaluate the same recursive product with integer element labels."""
        n_atoms, channels, angular = x.shape
        weights = self.weights_max[species].transpose(1, 2)
        matrix = self.U_tensors(self.correlation).reshape(-1, angular * weights.shape[-1])
        weighted = (x.unsqueeze(-1) * weights.unsqueeze(2)).flatten(2)
        out = torch.nn.functional.linear(weighted, matrix)
        features = x.reshape(n_atoms * channels, angular, 1)
        for i, weight in enumerate(self.weights):
            coefficient = self.U_tensors(self.correlation - i - 1).reshape(-1, weight.shape[1])
            selected = weight[species].transpose(1, 2)
            polynomial = torch.nn.functional.linear(selected, coefficient) + out
            width = coefficient.shape[0] // angular
            out = polynomial.reshape(n_atoms * channels, width, angular).bmm(features)
            out = out.reshape(n_atoms, channels, width)
        return out.flatten(1)

    def U_tensors(self, nu: int):
        return getattr(self, f"U_matrix_{nu}")


@compile_mode("script")
class SymmetricContraction(nn.Module):
    def __init__(
        self,
        irreps_in: Irreps,
        irreps_out: Irreps,
        correlation: Union[int, Dict[str, int]],
        irrep_normalization: Optional[str] = "component",
        path_normalization: Optional[str] = "element",
        internal_weights: Optional[bool] = None,
        shared_weights: Optional[bool] = None,
        num_elements: Optional[int] = None,
    ) -> None:
        super().__init__()

        if irrep_normalization is None:
            irrep_normalization = "component"

        if path_normalization is None:
            path_normalization = "element"

        assert irrep_normalization in ["component", "norm", "none"]
        assert path_normalization in ["element", "path", "none"]

        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)

        del irreps_in, irreps_out

        if not isinstance(correlation, tuple):
            corr = correlation
            correlation = {}
            for irrep_out in self.irreps_out:
                correlation[irrep_out] = corr

        assert shared_weights or not internal_weights

        if internal_weights is None:
            internal_weights = True

        self.internal_weights = internal_weights
        self.shared_weights = shared_weights

        del internal_weights, shared_weights

        self.contractions = ModuleList()
        for irrep_out in self.irreps_out:
            self.contractions.append(
                Contraction(
                    irreps_in=self.irreps_in,
                    irrep_out=Irreps(str(irrep_out.ir)),
                    correlation=correlation[irrep_out],
                    internal_weights=self.internal_weights,
                    num_elements=num_elements,
                    weights=self.shared_weights,
                )
            )

    def forward(self, x: Tensor, y: Tensor, species: Optional[Tensor] = None):
        if species is None and not torch.jit.is_scripting() and not torch.compiler.is_compiling():
            plan = getattr(self, "_frozen_cubic", None)
            if plan is not None and plan.accepts(self, x, y):
                return plan(x, y)
        outs = [contraction(x, y, species) for contraction in self.contractions]
        return torch.cat(outs, dim=-1)
