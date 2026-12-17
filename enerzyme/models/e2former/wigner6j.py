# Adapted from liyy2/E2Former (MIT) https://github.com/liyy2/E2Former
# Wigner-6j factorization of equivariant tensor products (Li et al., NeurIPS 2025).
# -*- coding: utf-8 -*-
import warnings

import e3nn
import torch
import torch.nn as nn
from e3nn import o3

from ..mp.basis.angular import spherical_harmonic_degree
from ..mp.equivariant.sph.linear import SO3Linear as SO3_Linear_e2former
from ..mp.equivariant.sph.tensor_product import CODEGEN_MAIN_LEFT_RIGHT as CODEGEN_MAIN_LEFT_RIGHT
from ..mp.equivariant.sph.wigner6j import (
    DepthWiseTensorProduct_reducesameorder as DepthWiseTensorProduct_reducesameorder,
    DepthwiseTensorProduct_wosort as DepthwiseTensorProduct_wosort,
    FullyConnectedTensorProductWigner6j as FullyConnectedTensorProductWigner6j,
    WignerTensorProduct,
    get_path_norm as get_path_norm,
)


def get_tp_e3nnsh_diff():
    # torch.set_printoptions(precision=8)
    Y = torch.randn(1, 4, 3)

    self__square_tp = DepthWiseTensorProduct_reducesameorder(
        "1x1e",
        "1x1e",
        "1x2e",
        irrep_normalization="component",
        path_normalization="none",
    )
    self__square_tp.weight = torch.nn.Parameter(
        torch.ones(self__square_tp.weight.size()), requires_grad=False
    )
    Y_sq = self__square_tp(Y, Y)  # batch_size \times m time 5

    self__tri_tp = DepthWiseTensorProduct_reducesameorder(
        "1x2e",
        "1x1e",
        "1x3e",
        irrep_normalization="component",
        path_normalization="none",
    )
    self__tri_tp.weight = torch.nn.Parameter(
        torch.ones(self__tri_tp.weight.size()), requires_grad=False
    )
    Y_tr = self__tri_tp(Y_sq, Y)  # batch_size \times m time 5

    self__4_tp = DepthWiseTensorProduct_reducesameorder(
        "1x3e",
        "1x1e",
        "1x4e",
        irrep_normalization="component",
        path_normalization="none",
    )
    self__4_tp.weight = torch.nn.Parameter(
        torch.ones(self__4_tp.weight.size()), requires_grad=False
    )
    Y_4 = self__4_tp(Y_tr, Y)  # batch_size \times m time 5

    self__5_tp = DepthWiseTensorProduct_reducesameorder(
        "1x4e",
        "1x1e",
        "1x5e",
        irrep_normalization="component",
        path_normalization="none",
    )
    self__5_tp.weight = torch.nn.Parameter(
        torch.ones(self__5_tp.weight.size()), requires_grad=False
    )
    Y_5 = self__5_tp(Y_4, Y)  # batch_size \times m time 5

    self__6_tp = DepthWiseTensorProduct_reducesameorder(
        "1x5e",
        "1x1e",
        "1x6e",
        irrep_normalization="component",
        path_normalization="none",
    )
    self__6_tp.weight = torch.nn.Parameter(
        torch.ones(self__6_tp.weight.size()), requires_grad=False
    )
    Y_6 = self__6_tp(Y_5, Y)  # batch_size \times m time 5

    print(
        Y_sq
        / (spherical_harmonic_degree(2, Y, normalize=False, normalization="integral"))
    )  # 1.29441716
    print(
        Y_tr
        / (spherical_harmonic_degree(3, Y, normalize=False, normalization="integral"))
    )  # 0.84739512
    print(
        Y_4
        / (spherical_harmonic_degree(4, Y, normalize=False, normalization="integral"))
    )  # 0.56493002
    print(
        Y_5
        / (spherical_harmonic_degree(5, Y, normalize=False, normalization="integral"))
    )  # 0.38087577
    print(
        Y_6
        / (spherical_harmonic_degree(6, Y, normalize=False, normalization="integral"))
    )  # 0.25875416


class E2TensorProductArbitraryOrder_woequal(torch.nn.Module):
    """Equivariant tensor product layer that can handle arbitrary order spherical harmonics.

    This module implements a generalized version of the E2TensorProduct that can work with
    any order of spherical harmonics. It combines multiple tensor products and Wigner 6-j
    symbols to maintain equivariance.

    Args:
        irreps_in (str): Input irreducible representations specification
        irreps_out (str): Output irreducible representations specification
        head (int): Number of attention heads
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

        self.head = head

        tmp_ri_irreps = "+".join(["1x0e", "1x1e", "1x2e", "1x3e", "1x4e"][: order + 1])

        if learnable_weight is False:
            self.tp_without_sort = DepthWiseTensorProduct_reducesameorder(
                irreps_in,
                o3.Irreps(tmp_ri_irreps),
                None,
                max_ir=self.order,  # self.order,
                irrep_normalization="component",
                path_normalization="none",
                learnable_weight=False,
            )
        else:
            self.tp_without_sort = DepthwiseTensorProduct_wosort(
                irreps_in,
                o3.Irreps(tmp_ri_irreps),
                max_ir=self.order,  # self.order,
                irrep_normalization="component",
                path_normalization="none",
                learnable_weight=False,
            )
        # Create Wigner 6j tensor product
        self.wigner_6j_tp = FullyConnectedTensorProductWigner6j(
            self.tp_without_sort.irreps_out,
            o3.Irreps(tmp_ri_irreps),
            irreps_out,
            rij_order=self.order,  # self.order,
            previous_out_source=self.tp_without_sort.out_source,
            irrep_normalization="component",
            path_normalization="none",
            learnable_weight=learnable_weight,
            connection_mode=connection_mode,
            simulate_tp=self.tensor_product_tp_component_1,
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

    def forward(
        self,
        pos,
        exp_pos,
        h,
        exp_h,
        alpha_ij,
        f_sparse_idx_expnode=None,
        batched_data={},
    ):  # f_sparse_idx_expnode
        """Forward pass of the layer.

        Args:
            pos (torch.Tensor): B*L2
            h (torch.Tensor): B*L2
            alpha_ij (torch.Tensor): B*L1*L2/topK, when topK

        Returns:
            torch.Tensor: Transformed features
        """
        f_N1, topK = alpha_ij.shape[:2]
        f_N2 = exp_pos.shape[0]
        if "Y_powers" in batched_data:
            Y_powers = batched_data["Y_powers"]
            exp_Y_powers = batched_data["exp_Y_powers"]

        else:
            Y_powers = []
            # Y is pos. Precompute spherical harmonics for all orders
            for i in range(self.order + 1):
                if i == 0:
                    Y_powers.append(
                        self.coeffs[i]
                        * torch.ones_like(pos.narrow(-1, 0, 1).unsqueeze(dim=-1))
                    )
                else:
                    Y_powers.append(
                        self.coeffs[i]
                        * spherical_harmonic_degree(
                            i, pos, normalize=False, normalization="integral"
                        ).unsqueeze(-1)
                    )

            exp_Y_powers = []
            # Y is pos. Precompute spherical harmonics for all orders
            for i in range(self.order + 1):
                if i == 0:
                    exp_Y_powers.append(
                        self.coeffs[i]
                        * torch.ones_like(exp_pos.narrow(-1, 0, 1).unsqueeze(dim=-1))
                    )
                else:
                    exp_Y_powers.append(
                        self.coeffs[i]
                        * spherical_harmonic_degree(
                            i, exp_pos, normalize=False, normalization="integral"
                        ).unsqueeze(-1)
                    )

            Y_powers = torch.cat(Y_powers, dim=1)
            exp_Y_powers = torch.cat(exp_Y_powers, dim=1)

        component_1 = self.tp_without_sort(
            exp_h, exp_Y_powers[:, : (self.order + 1) ** 2]
        )
        component_1 = component_1.reshape(f_N2, -1, self.head, self.in_c // self.head)

        if f_sparse_idx_expnode is not None:
            # component_1 = torch.einsum("bjh,bjohk -> bohk", alpha_ij, component_1[f_sparse_idx_expnode])
            component_1 = torch.sum(
                alpha_ij.unsqueeze(dim=2).unsqueeze(dim=-1)
                * component_1[f_sparse_idx_expnode],
                dim=1,
            )
        else:
            component_1 = torch.einsum("bjh,johk -> bohk", alpha_ij, component_1)
        component_1 = component_1.reshape(f_N1, -1, self.in_c)

        out = self.wigner_6j_tp(component_1, Y_powers[:, : (self.order + 1) ** 2])

        return out * self.path_norm

    def vanilla_forward(
        self, pos, exp_pos, h, exp_h, alpha_ij, f_sparse_idx_expnode=None
    ):
        """Simple forward pass without component decomposition.

        This method provides a simpler implementation for comparison and testing.

        Args:
            pos (torch.Tensor): Position coordinates
            h (torch.Tensor): Input features
            alpha_ij (torch.Tensor): Attention weights

        Returns:
            torch.Tensor: Transformed features
        """
        # L2 = pos.shape[1]
        # B,L1 = alpha_ij.shape[:2]
        f_N1, topK = alpha_ij.shape[:2]
        f_N2 = exp_pos.shape[0]

        delta_pos = pos.unsqueeze(dim=1) - exp_pos.unsqueeze(dim=0)
        delta_pos_order_l = (
            spherical_harmonic_degree(
                self.order, delta_pos, normalize=False, normalization="integral"
            )
            * self.coeffs[self.order]
        )
        delta_pos_order_l = delta_pos_order_l.unsqueeze(dim=-1)

        h_new = exp_h.reshape(f_N2, -1, self.head, self.in_c // self.head)
        h_new = torch.einsum("bjh, johk -> bjohk", alpha_ij, h_new)
        h_new = h_new.reshape(f_N1, f_N2, -1, self.in_c)
        out_new = self.tensor_product_tp_component_1(h_new, delta_pos_order_l)
        out_new = torch.sum(out_new, dim=1)
        return out_new * self.path_norm


class E2TensorProduct_FirstOrder(torch.nn.Module):
    """Equivariant tensor product layer that can handle arbitrary order spherical harmonics.

    This module implements a generalized version of the E2TensorProduct that can work with
    any order of spherical harmonics. It combines multiple tensor products and Wigner 6-j
    symbols to maintain equivariance.

    Args:
        irreps_in (str): Input irreducible representations specification
        irreps_out (str): Output irreducible representations specification
        head (int): Number of attention heads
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
        self.head = head
        assert connection_mode in [
            "uvw",
            "uvu",
        ], "connection_mode must be either 'uvw' or 'uvu'"
        if not learnable_weight:
            connection_mode = "uvu"

        if connection_mode == "uvw":
            warnings.warn(
                " sorry current this first order functio use w1*w2 to simulate uvw mode"
            )
            connection_mode = "uvu"
            self.w1 = SO3_Linear_e2former(self.in_c, self.in_c, lmax=self.lmax)
            self.w2 = SO3_Linear_e2former(self.in_c, self.out_c, lmax=self.lmax)
        else:
            self.w1 = nn.Identity()
            self.w2 = nn.Identity()

        if order != 1:
            raise ValueError(
                "sorry, E2TensorProduct_FirstOrder function only  support order rij with order 1"
            )
        # Initialize main tensor product for highest order
        self.tensor_product_tp_component_1 = DepthWiseTensorProduct_reducesameorder(
            irreps_in,
            f"1x{1}e",
            irreps_out,
            irrep_normalization="component",
            path_normalization="none",
            learnable_weight=learnable_weight,
            connection_mode=connection_mode,
        )

        self.coeffs = self.get_coeffs()
        # Setup path normalization
        if path_normalization == "element" or path_normalization is None:
            path_norm = 1 / torch.sqrt(
                get_path_norm(irreps_in, f"1x{order}e", irreps_in).reshape(1, -1, 1)
            )
            self.register_buffer("path_norm", path_norm)
        else:
            self.register_buffer("path_norm", torch.ones(1))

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

    def forward(
        self,
        pos,
        exp_pos,
        h,
        exp_h,
        alpha_ij,
        f_sparse_idx_expnode=None,
        batched_data={},
    ):  # f_sparse_idx_expnode
        """Forward pass of the layer.

        Args:
            pos (torch.Tensor): B*L2
            h (torch.Tensor): B*L2
            alpha_ij (torch.Tensor): B*L1*L2/topK, when topK

        Returns:
            torch.Tensor: Transformed features
        """
        exp_h = self.w1(exp_h)
        f_N1, topK = alpha_ij.shape[:2]
        f_N2 = exp_pos.shape[0]
        if "Y_powers" in batched_data:
            Y_powers = batched_data["Y_powers"]
            exp_Y_powers = batched_data["exp_Y_powers"]

        else:
            Y_powers = []
            # Y is pos. Precompute spherical harmonics for all orders
            for i in range(self.order + 1):
                if i == 0:
                    Y_powers.append(
                        self.coeffs[i]
                        * torch.ones_like(pos.narrow(-1, 0, 1).unsqueeze(dim=-1))
                    )
                else:
                    Y_powers.append(
                        self.coeffs[i]
                        * spherical_harmonic_degree(
                            i, pos, normalize=False, normalization="integral"
                        ).unsqueeze(-1)
                    )

            exp_Y_powers = []
            # Y is pos. Precompute spherical harmonics for all orders
            for i in range(self.order + 1):
                if i == 0:
                    exp_Y_powers.append(
                        self.coeffs[i]
                        * torch.ones_like(exp_pos.narrow(-1, 0, 1).unsqueeze(dim=-1))
                    )
                else:
                    exp_Y_powers.append(
                        self.coeffs[i]
                        * spherical_harmonic_degree(
                            i, exp_pos, normalize=False, normalization="integral"
                        ).unsqueeze(-1)
                    )

        # # Compute main component
        component_1 = exp_h.reshape(
            f_N2, (self.lmax + 1) ** 2, self.head, self.in_c // self.head
        )
        if f_sparse_idx_expnode is not None:
            component_1 = torch.sum(
                alpha_ij.unsqueeze(dim=2).unsqueeze(dim=-1)
                * component_1[f_sparse_idx_expnode],
                dim=1,
            )
        else:
            component_1 = torch.einsum("bjh,johk -> bohk", alpha_ij, component_1)

        component_1 = component_1.reshape(f_N1, (self.lmax + 1) ** 2, self.in_c)
        component_1 = self.tensor_product_tp_component_1(
            component_1, Y_powers[self.order]
        )

        component_2 = self.tensor_product_tp_component_1(
            exp_h, exp_Y_powers[self.order]
        )
        component_2 = component_2.reshape(
            f_N2, -1, self.head, component_2.shape[-1] // self.head
        )
        if f_sparse_idx_expnode is not None:
            component_2 = torch.sum(
                alpha_ij.unsqueeze(dim=2).unsqueeze(dim=-1)
                * component_2[f_sparse_idx_expnode],
                dim=1,
            )
        else:
            component_2 = torch.einsum("bjh,johk -> bohk", alpha_ij, component_2)
        component_2 = component_2.reshape(f_N1, -1, component_2.shape[-2:].numel())

        return self.w2(component_1 - component_2) * self.path_norm

    def vanilla_forward(
        self, pos, exp_pos, h, exp_h, alpha_ij, f_sparse_idx_expnode=None
    ):
        """Simple forward pass without component decomposition.

        This method provides a simpler implementation for comparison and testing.

        Args:
            pos (torch.Tensor): Position coordinates
            h (torch.Tensor): Input features
            alpha_ij (torch.Tensor): Attention weights

        Returns:
            torch.Tensor: Transformed features
        """
        exp_h = self.w1(exp_h)
        # L2 = pos.shape[1]
        # B,L1 = alpha_ij.shape[:2]
        f_N1, topK = alpha_ij.shape[:2]
        f_N2 = exp_pos.shape[0]

        delta_pos = pos.unsqueeze(dim=1) - exp_pos.unsqueeze(dim=0)
        delta_pos_order_l = (
            spherical_harmonic_degree(
                self.order, delta_pos, normalize=False, normalization="integral"
            )
            * self.coeffs[self.order]
        )
        delta_pos_order_l = delta_pos_order_l.unsqueeze(dim=-1)

        h_new = exp_h.reshape(f_N2, -1, self.head, self.in_c // self.head)
        h_new = torch.einsum("bjh, johk -> bjohk", alpha_ij, h_new)
        h_new = h_new.reshape(f_N1, f_N2, -1, self.in_c)
        out_new = self.tensor_product_tp_component_1(h_new, delta_pos_order_l)
        out_new = torch.sum(out_new, dim=1)
        return self.w2(out_new) * self.path_norm
      


class E2TensorProductArbitraryOrder(WignerTensorProduct):
    """E2Former call convention and optional cached solid harmonics."""

    def forward(
        self, pos, exp_pos, h, exp_h, alpha_ij, f_sparse_idx_expnode=None, batched_data=None
    ):
        powers = None
        if batched_data is not None and "Y_powers" in batched_data:
            powers = batched_data["Y_powers"], batched_data["exp_Y_powers"]
        return super().forward(pos, exp_pos, exp_h, alpha_ij, f_sparse_idx_expnode, powers)

    def vanilla_forward(
        self, pos, exp_pos, h, exp_h, alpha_ij, f_sparse_idx_expnode=None
    ):
        """Simple forward pass without component decomposition.

        This method provides a simpler implementation for comparison and testing.

        Args:
            pos (torch.Tensor): Position coordinates
            h (torch.Tensor): Input features
            alpha_ij (torch.Tensor): Attention weights

        Returns:
            torch.Tensor: Transformed features
        """
        # L2 = pos.shape[1]
        # B,L1 = alpha_ij.shape[:2]
        f_N1, topK = alpha_ij.shape[:2]
        f_N2 = exp_pos.shape[0]

        delta_pos = pos.unsqueeze(dim=1) - exp_pos.unsqueeze(dim=0)
        delta_pos_order_l = (
            spherical_harmonic_degree(
                self.order, delta_pos, normalize=False, normalization="integral"
            )
            * self.coeffs[self.order]
        )
        delta_pos_order_l = delta_pos_order_l.unsqueeze(dim=-1)

        h_new = exp_h.reshape(f_N2, -1, self.head, self.in_c // self.head)
        h_new = torch.einsum("bjh, johk -> bjohk", alpha_ij, h_new)
        h_new = h_new.reshape(f_N1, f_N2, -1, self.in_c)
        out_new = self.tensor_product_tp_component_1(h_new, delta_pos_order_l)
        out_new = torch.sum(out_new, dim=1)
        return out_new * self.path_norm
