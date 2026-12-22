"""Two atoms and an active angular channel in the scalar AllScAIP input block.

Use --fairchem in the official fairchem-core environment to run that block
without importing Enerzyme. This is a local scalar-invariance test. There
is no trained readout and no claim about the accuracy of a checkpoint.
"""

import argparse
import json
from types import SimpleNamespace

import torch
from e3nn.o3._spherical_harmonics import _spherical_harmonics


@torch.no_grad()
def probe(fairchem=False):
    if fairchem:
        from fairchem.core.models.allscaip.modules.input_block import InputBlock

        layer = InputBlock(
            SimpleNamespace(hidden_size=8, activation="relu"),
            SimpleNamespace(max_num_elements=10),
            SimpleNamespace(node_direction_expansion_size=2, edge_distance_expansion_size=1,
                            edge_direction_expansion_size=2),
            SimpleNamespace(normalization="layernorm"),
        )
    else:
        from enerzyme.models.allscaip.graph_blocks import InputBlock

        layer = InputBlock(8, 2, 1, 4, "relu", "layernorm")
    layer.double().eval()
    # A realizable scalar selector. Silence unrelated features in both models.
    for parameter in layer.parameters():
        parameter.zero_()
    layer.edge_feature_linear[0].weight[0, 8] = 1.
    data = SimpleNamespace(
        atomic_numbers=torch.ones(2, dtype=torch.long), charge=torch.tensor([0]), spin=torch.tensor([1]),
        node_batch=torch.zeros(2, dtype=torch.long), neighbor_index=torch.tensor([[[1], [0]], [[0], [1]]]),
        node_direction_expansion=torch.ones(2, 2, dtype=torch.double),
        edge_distance_expansion=torch.ones(2, 1, 1, dtype=torch.double),
    )

    def evaluate(axis):
        # One occupied slot per center. Reversed bonds have opposite directions.
        xyz = torch.zeros(2, 1, 3, dtype=torch.double)
        xyz[:, 0, axis] = xyz.new_tensor([1., -1.])
        data.edge_direction_expansion = _spherical_harmonics(1, *xyz.unbind(-1))
        out = layer(data) if fairchem else layer(data, xyz.new_zeros(2, 8))
        return out[..., 0].sum().item()

    result = []
    for degree in (0, 1):
        selector = layer.edge_attr_linear[0].weight
        selector.zero_()
        selector[0, 1 + degree] = 1.
        result.append(dict(degree=degree, along_x=evaluate(0), along_y=evaluate(1)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fairchem", action="store_true")
    for row in probe(parser.parse_args().fairchem):
        print(json.dumps(row, allow_nan=False))
