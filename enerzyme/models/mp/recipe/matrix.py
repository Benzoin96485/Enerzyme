"""Matrix channels with an odd skew part and an even symmetric part under O(3).

The coefficient axis packs a 3 by 3 matrix in row-major order. Inversion
transposes a mixed matrix, unlike an ordinary rank-two Cartesian tensor.
Ordered products reverse their operands under this action and require
an explicit restriction to proper rotations.
"""

import operator

from ..equivariant.cartesian import (
    compose_tensor,
    decompose_tensor,
    skew_tensor_to_vector,
    symmetric_traceless,
    tensor_anticommutator,
    tensor_matmul,
    vector_to_skew_tensor,
)
from .ir import Port, _require


PLAIN = {
    "stf_matrix": 1,
    "matrix_pack": 3,
    "matrix_split": 1,
    "matrix_square": 1,
    "matrix_product": 2,
    "anticommutator": 2,
}


def infer(kind, args):
    a = args[0]
    scalar = Port(a.domain, "0e", a.width)
    polar = Port(a.domain, "1o", a.width)
    stf = Port(a.domain, "stf_matrix", a.width, 9)
    matrix = Port(a.domain, "matrix", a.width, 9)
    if kind == "stf_matrix":
        _require(a.irrep == "cartesian:2", "stf_matrix needs a rank-two Cartesian tensor")
        return [stf], None
    if kind == "matrix_pack":
        _require(args == [scalar, polar, stf], "matrix_pack needs matching scalar, polar and STF channels")
        return [matrix], None
    _require(all(p == matrix for p in args), f"{kind} needs matching mixed matrices")
    if kind == "matrix_split":
        return [scalar, polar, stf], None
    return [matrix], None


def _pack(scalar, vector, stf):
    return compose_tensor(scalar, vector_to_skew_tensor(vector), stf.unflatten(1, (3, 3))).flatten(1, 2)


def _split(matrix):
    iso, skew, stf = decompose_tensor(matrix.unflatten(1, (3, 3)))
    return iso, skew_tensor_to_vector(skew), stf.flatten(1, 2)


def emit(graph, kind, inputs):
    call = graph.call_function
    if kind == "matrix_pack":
        return call(_pack, inputs)
    if kind == "matrix_split":
        result = call(_split, inputs)
        return tuple(call(operator.getitem, (result, k)) for k in range(3))
    args = tuple(graph.call_method("unflatten", (x, 1, (3, 3))) for x in inputs)
    if kind == "stf_matrix":
        result = call(symmetric_traceless, args)
    elif kind == "matrix_square":
        result = call(tensor_matmul, (args[0], args[0]))
    elif kind == "matrix_product":
        result = call(tensor_matmul, args)
    else:
        result = call(tensor_anticommutator, args)
    return graph.call_method("flatten", (result, 1, 2))
