# Adapted from liyy2/E2Former (MIT) https://github.com/liyy2/E2Former
# Wigner-6j factorization of equivariant tensor products (Li et al., NeurIPS 2025).
# -*- coding: utf-8 -*-
import math
from typing import Iterator, Optional

import e3nn
import torch
import torch.nn as nn
from e3nn import o3
from e3nn.util import prod

from ...basis.angular import spherical_harmonic_degree
from ..cg import wigner_6j
from .tensor_product import Simple_TensorProduct_oTchannel


class DepthWiseTensorProduct_reducesameorder(Simple_TensorProduct_oTchannel):
    r"""Fully-connected weighted tensor product

    All the possible path allowed by :math:`|l_1 - l_2| \leq l_{out} \leq l_1 + l_2` are made.
    The output is a sum on different paths:

    .. math::

        z_w = \sum_{u,v} w_{uvw} x_u \otimes y_v + \cdots \text{other paths}

    where :math:`u,v,w` are the indices of the multiplicities.

    Parameters
    ----------
    irreps_in1 : `e3nn.o3.Irreps`
        representation of the first input

    irreps_in2 : `e3nn.o3.Irreps`
        representation of the second input

    irreps_out : `e3nn.o3.Irreps`
        representation of the output

    irrep_normalization : {'component', 'norm'}
        see `e3nn.o3.TensorProduct`

    path_normalization : {'element', 'path'}
        see `e3nn.o3.TensorProduct`

    internal_weights : bool
        see `e3nn.o3.TensorProduct`

    shared_weights : bool
        see `e3nn.o3.TensorProduct`
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        max_ir=None,
        irrep_normalization="none",
        path_normalization="none",
        connection_mode="uvu",
        learnable_weight=True,
        **kwargs,
    ):
        irreps_in1 = (
            o3.Irreps(irreps_in1) if isinstance(irreps_in1, str) else irreps_in1
        )
        irreps_in2 = (
            o3.Irreps(irreps_in2) if isinstance(irreps_in2, str) else irreps_in2
        )
        if max_ir is None:
            irreps_out = (
                o3.Irreps(irreps_out) if isinstance(irreps_out, str) else irreps_out
            )

            instr = []
            out_source = []
            # for each out, we do not reduce the output irreps into a set of irreps
            # instead we do this separately
            # here we will track the source of each output irrep from the input irreps
            for i_1, (mul_1, ir_1) in enumerate(irreps_in1):
                for i_2, (mul_2, ir_2) in enumerate(irreps_in2):
                    for i_out, (_, ir_out) in enumerate(irreps_out):
                        if ir_out not in ir_1 * ir_2:
                            continue
                        instr += [(i_1, i_2, i_out, connection_mode, learnable_weight)]
                        out_source.append((ir_1.l, ir_2.l, ir_out.l))
        else:
            instr = []
            out_source = []
            # for each out, we do not reduce the output irreps into a set of irreps
            # instead we do this separately
            # here we will track the source of each output irrep from the input irreps
            for i_1, (mul_1, ir_1) in enumerate(irreps_in1):
                for i_2, (mul_2, ir_2) in enumerate(irreps_in2):
                    for ir_out in ir_1 * ir_2:
                        if ir_out.l > max_ir + max(irreps_in1.ls) - ir_2.l:
                            continue
                        instr += [
                            (i_1, i_2, ir_out.l, connection_mode, learnable_weight)
                        ]
                        out_source.append((ir_1.l, ir_2.l, ir_out.l))
            max_out_order = max([i[2] for i in instr])
            irreps_out = o3.Irreps(
                [(mul_1 * mul_2, (degree, 1)) for degree in range(max_out_order + 1)]
            )
        self.out_source = out_source

        super().__init__(
            irreps_in1,
            irreps_in2,
            irreps_out,
            instr,
            irrep_normalization=irrep_normalization,
            path_normalization=path_normalization,
            **kwargs,
        )

        flat_weight_index = 0
        self.weights_dict = {}
        for ins in self.instructions:
            mul_ir_in1 = self.irreps_in1[ins.i_in1]
            mul_ir_in2 = self.irreps_in2[ins.i_in2]
            mul_ir_out = self.irreps_out[ins.i_out]
            if ins.has_weight:
                self.weights_dict[
                    (mul_ir_in1.ir.l, mul_ir_in2.ir.l, mul_ir_out.ir.l)
                ] = slice(flat_weight_index, flat_weight_index + prod(ins.path_shape))
                flat_weight_index += prod(ins.path_shape)

    def get_weight_byL1L2L3(self, L1, L2, L3):
        return self.weights_dict[(L1, L2, L3)]


class DepthwiseTensorProduct_wosort(Simple_TensorProduct_oTchannel):
    r"""Full tensor product between two irreps.

    .. math::

        z_{uv} = x_u \otimes y_v

    where :math:`u` and :math:`v` run over the irreps. Note that there are no weights.
    The output representation is determined by the two input representations.

    Parameters
    ----------
    irreps_in1 : `e3nn.o3.Irreps`
        representation of the first input

    irreps_in2 : `e3nn.o3.Irreps`
        representation of the second input

    filter_ir_out : iterator of `e3nn.o3.Irrep`, optional
        filter to select only specific `e3nn.o3.Irrep` of the output

    irrep_normalization : {'component', 'norm'}
        see `e3nn.o3.TensorProduct`
    """

    def __init__(
        self,
        irreps_in1: o3.Irreps,
        irreps_in2: o3.Irreps,
        filter_ir_out: Iterator[o3.Irrep] = None,
        max_ir=1000,
        irrep_normalization=None,
        path_normalization=None,
        learnable_weight=False,
        connection_mode="uvu",
        **kwargs,
    ) -> None:
        irreps_in1 = o3.Irreps(irreps_in1).simplify()
        irreps_in2 = o3.Irreps(irreps_in2).simplify()
        if filter_ir_out is not None:
            try:
                filter_ir_out = [o3.Irrep(ir) for ir in filter_ir_out]
            except ValueError:
                raise ValueError(
                    f"filter_ir_out (={filter_ir_out}) must be an iterable of e3nn.o3.Irrep"
                )

        out = []
        instr = []
        out_source = []
        # for each out, we do not reduce the output irreps into a set of irreps
        # instead we do this separately
        # here we will track the source of each output irrep from the input irreps
        for i_1, (mul_1, ir_1) in enumerate(irreps_in1):
            for i_2, (mul_2, ir_2) in enumerate(irreps_in2):
                for ir_out in ir_1 * ir_2:
                    if ir_out.l > max_ir + max(irreps_in1.ls) - ir_2.l:
                        continue
                    i_out = len(out)
                    out.append((mul_1 * mul_2, ir_out))
                    instr += [(i_1, i_2, i_out, connection_mode, learnable_weight)]
                    out_source.append((ir_1.l, ir_2.l, ir_out.l))

        out = o3.Irreps(out)
        self.out_source = out_source
        super().__init__(
            irreps_in1,
            irreps_in2,
            out,
            instr,
            irrep_normalization=irrep_normalization,
            path_normalization=path_normalization,
            **kwargs,
        )


class FullyConnectedTensorProductWigner6j(Simple_TensorProduct_oTchannel):
    r"""Fully-connected weighted tensor product

    All the possible path allowed by :math:`|l_1 - l_2| \leq l_{out} \leq l_1 + l_2` are made.
    The output is a sum on different paths:

    .. math::

        z_w = \sum_{u,v} w_{uvw} x_u \otimes y_v + \cdots \text{other paths}

    where :math:`u,v,w` are the indices of the multiplicities.

    Parameters
    ----------
    irreps_in1 : `e3nn.o3.Irreps`
        representation of the first input

    irreps_in2 : `e3nn.o3.Irreps`
        representation of the second input

    irreps_out : `e3nn.o3.Irreps`
        representation of the output

    irrep_normalization : {'component', 'norm'}
        see `e3nn.o3.TensorProduct`

    path_normalization : {'element', 'path'}
        see `e3nn.o3.TensorProduct`

    internal_weights : bool
        see `e3nn.o3.TensorProduct`

    shared_weights : bool
        see `e3nn.o3.TensorProduct`
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        rij_order,
        irrep_normalization="none",
        path_normalization="none",
        previous_out_source=None,
        learnable_weight=False,
        connection_mode="uvu",
        simulate_tp=None,
        **kwargs,
    ):
        irreps_in1 = o3.Irreps(irreps_in1)
        irreps_in2 = o3.Irreps(irreps_in2)
        irreps_out = o3.Irreps(irreps_out)

        # calculate the normalization factor
        # hj (a) *rj (b) *ri(c)
        self.ins = []
        self.info = []
        for i_1, (_, ir_1) in enumerate(irreps_in1):
            for i_2, (_, ir_2) in enumerate(irreps_in2):
                for i_out, (_, ir_out) in enumerate(irreps_out):
                    if ir_out in ir_1 * ir_2:
                        a, b, d = previous_out_source[i_1]
                        c = ir_2.l
                        abc = ir_out.l
                        if b + c != rij_order:
                            continue

                        bc = b + c

                        coefficient = math.comb(rij_order, b) * (-1) ** b
                        path_weight = coefficient * float(
                            wigner_6j(a, b, d, c, abc, bc)
                            * ((-1) ** (a + b + c + abc))
                            * math.sqrt((2 * d + 1) * (2 * bc + 1))
                        )
                        if path_weight != 0:
                            self.ins.append(
                                (
                                    i_1,
                                    i_2,
                                    i_out,
                                    connection_mode,
                                    learnable_weight,
                                    path_weight,
                                )
                            )

                            # this is to help detect the weight in previous hj (a) * [ rj (b) *ri(c) ]
                            #                  a                        b+c   abc
                            self.info.append((a, bc, abc))

        super().__init__(
            irreps_in1,
            irreps_in2,
            irreps_out,
            self.ins,
            irrep_normalization=irrep_normalization,
            path_normalization=path_normalization,
            path_weight_sqrt=False,
            weight_source=simulate_tp,
            weight_paths=self.info,
            **kwargs,
        )
        self.simulate_tp = simulate_tp

        # Old checkpoints include this scalar. The actual channel weights
        # are shared with the original tensor product via simulate_tp.
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, x, y, weight: Optional[torch.Tensor] = None):
        assert x.shape[-2:].numel() == self._in1_dim, "Incorrect last dimension for x"
        assert y.shape[-2:].numel() == self._in2_dim, "Incorrect last dimension for y"

        return self._compiled_main_left_right(x, y, self.simulate_tp.weight)


def get_path_norm(
    irreps_in1="16x0e+16x1e+16x2e", irreps_in2="1x2e", irreps_out="16x0e+16x1e+16x2e"
):
    irreps_in1 = e3nn.o3.Irreps(irreps_in1)
    irreps_in2 = e3nn.o3.Irreps(irreps_in2)
    irreps_out = e3nn.o3.Irreps(irreps_out)
    counter = {}
    for _, ir_1 in irreps_in1:
        for _, ir_2 in irreps_in2:
            for _, ir_out in irreps_out:
                if ir_out in ir_1 * ir_2:
                    counter[ir_out[0]] = counter.get(ir_out[0], 0) + 1
    buffer = []
    for mul, ir in irreps_out:
        buffer.append(torch.ones(2 * ir[0] + 1) * counter.get(ir[0], 0))
    return torch.cat(buffer, dim=0)


class WignerTensorProduct(torch.nn.Module):
    """Weighted tensor products with relative solid harmonics via Wigner 6j recoupling.

    A source of degree a is first coupled with a harmonic of degree k and
    then with a receiver harmonic of degree order-k. Each recoupled path to
    degree c shares the channel weights of the direct (a, order, c) product.

    Args:
        irreps_in (str): Input irreducible representations specification
        irreps_out (str): Output irreducible representations specification
        head (int): Number of independently weighted channel groups
        order (int): Order of spherical harmonics to use
        learnable_weight (bool, optional): Whether weights should be learnable. Defaults to True.
        connection_mode (str, optional): Connection mode - 'uvw' or 'uvu'. Defaults to 'uvw'.
        path_normalization (str, optional): Type of path normalization. Defaults to 'element'.
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        head,
        order,
        learnable_weight=True,
        connection_mode="uvw",
        path_normalization="element",
    ):
        super().__init__()
        self.irreps_in = irreps_in
        self.irreps_out = irreps_out
        self.order = order
        self.in_c = o3.Irreps(self.irreps_in)[0][0]
        self.out_c = o3.Irreps(self.irreps_out)[0][0]
        self.lmax = e3nn.o3.Irreps(irreps_in)[-1][1][0]
        assert connection_mode in [
            "uvw",
            "uvu",
        ], "connection_mode must be either 'uvw' or 'uvu'"
        if not learnable_weight:
            connection_mode = "uvu"

        # Initialize main tensor product for highest order
        self.tensor_product_tp_component_1 = DepthWiseTensorProduct_reducesameorder(
            irreps_in,
            f"1x{order}e",
            irreps_out,
            irrep_normalization="component",
            path_normalization="none",
            learnable_weight=learnable_weight,
            connection_mode=connection_mode,
        )

        if head <= 0 or self.in_c % head:
            raise ValueError("head count must divide input channels")
        self.head = head

        # Initialize components for all orders up to target order
        self.components = nn.ModuleList(
            [
                self._create_component(i, learnable_weight, connection_mode)
                for i in range(1, order + 1)
            ]
        )

        self.coeffs = self.get_coeffs()
        if order > 6:
            raise ValueError("Coeffs for order > 6 are not implemented")

        # Setup path normalization
        if path_normalization == "element" or path_normalization is None:
            path_norm = 1 / torch.sqrt(
                get_path_norm(irreps_in, f"1x{order}e", irreps_in).reshape(1, -1, 1)
            )
            self.register_buffer("path_norm", path_norm)
        else:
            self.register_buffer("path_norm", torch.ones(1))

    def _create_component(self, i, learnable_weight, connection_mode):
        """Creates a component for processing spherical harmonics of order i.

        Args:
            i (int): Order of spherical harmonics
            learnable_weight (bool): Whether weights should be learnable
            connection_mode (str): Connection mode for tensor products

        Returns:
            ModuleDict: Dictionary containing the component's neural network modules
        """
        # Create tensor product without sorting
        tp_without_sort = DepthwiseTensorProduct_wosort(
            self.irreps_in,
            o3.Irreps(f"1x{i}e"),
            max_ir=e3nn.o3.Irreps(self.irreps_in)[-1][1].l + (self.order - i),
            irrep_normalization="component",
            path_normalization="none",
            learnable_weight=False,
        )

        # Create Wigner 6j tensor product
        wigner_6j_tp = FullyConnectedTensorProductWigner6j(
            tp_without_sort.irreps_out,
            o3.Irreps(f"1x{self.order-i}e"),
            self.irreps_out,
            rij_order=self.order,
            previous_out_source=tp_without_sort.out_source,
            irrep_normalization="component",
            path_normalization="none",
            learnable_weight=learnable_weight,
            connection_mode=connection_mode,
            simulate_tp=self.tensor_product_tp_component_1,
        )

        return nn.ModuleDict(
            {"tp_without_sort": tp_without_sort, "wigner_6j_tp": wigner_6j_tp}
        )

    @staticmethod
    def get_coeffs():
        # Normalization coefficients for different orders
        #       0,   1               2           3           4           5           6
        return [
            1,
            2.046653509140,
            1.29441716,
            0.84739512,
            0.56493002,
            0.38087577,
            0.25875416,
        ]

    def _powers(self, position):
        powers = [torch.ones_like(position.narrow(-1, 0, 1).unsqueeze(-1))]
        for degree in range(1, self.order + 1):
            harmonic = spherical_harmonic_degree(
                degree, position, normalize=False, normalization="integral"
            )
            powers.append(self.coeffs[degree] * harmonic.unsqueeze(-1))
        return powers

    def _weighted_sum(self, values, coefficients, source_ids):
        values = values.unflatten(-1, (self.head, self.in_c // self.head))
        if source_ids is None:
            result = torch.einsum("bjh,johk->bohk", coefficients, values)
        else:
            result = (coefficients[:, :, None, :, None] * values[source_ids]).sum(dim=1)
        return result.flatten(-2)

    def forward(self, position, source_position, values, coefficients, source_ids=None, powers=None):
        """Compute the weighted sum of value products with a relative solid harmonic.

        Coefficients have shape [N, K, heads]. Each row selects K entries of
        the source bank [M, (lmax + 1)**2, channels], or all M in dense mode.
        Expanding the relative harmonic into receiver and source harmonics
        lets every tensor product run on a bank instead of on N*K pairs.
        """
        if powers is None:
            receiver, source = self._powers(position), self._powers(source_position)
        else:
            receiver, source = powers

        pooled = self._weighted_sum(values, coefficients, source_ids)
        out = self.tensor_product_tp_component_1(pooled, receiver[self.order])
        for k, component in enumerate(self.components, 1):
            moment = component["tp_without_sort"](values, source[k])
            pooled = self._weighted_sum(moment, coefficients, source_ids)
            out = out + component["wigner_6j_tp"](pooled, receiver[self.order - k])
        return out * self.path_norm
