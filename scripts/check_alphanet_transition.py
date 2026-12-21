"""One channel, one vector and a 45-degree rotation in AlphaNet's transition.

Use --upstream /path/to/AlphaNet to execute only the FTE class from a
trusted checkout. The upstream probe needs PyTorch and the standard library.
"""

import argparse
import ast
import json
import math
from pathlib import Path

import torch
from torch import nn


def upstream_class(path):
    source = path / "alphanet/models/alphanet.py"
    # FTE is self-contained. Skip package imports for training and graph generation.
    tree = ast.parse(source.read_text(encoding="utf-8"))
    fte, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FTE"]
    namespace = dict(torch=torch, nn=nn, math=math)
    exec(compile(ast.Module([fte], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["FTE"]


@torch.no_grad()
def probe(layer, mode):
    layer.double().eval()
    mix = layer.mix if hasattr(layer, "mix") else layer.xvec_proj
    for parameter in layer.parameters():
        parameter.zero_()
    # vec1 = v, vec2 = 0. Pass only the scalarized vec1 via the first update.
    layer.vec_proj.weight[0, 0] = 1.
    mix[0].weight[0, 1] = 1.
    mix[2].weight[0, 0] = 1.
    x = torch.zeros(1, 1, dtype=torch.double)
    s = math.sqrt(.5)
    vectors = x.new_tensor([[[1.], [0.], [0.]], [[s], [s], [0.]]])
    dx = layer(x.expand(2, 1), vectors)[0].flatten()
    return dict(mode=mode, along_x=dx[0].item(), rotated=dx[1].item(),
                relative_error=abs((dx[1] - dx[0]) / dx[0]).item())


def run(upstream=None):
    if upstream is not None:
        return [probe(upstream_class(upstream)(1), "upstream")]
    from enerzyme.models.mp.message.frame.message import FrameTransition

    return [probe(FrameTransition(1, mode), mode) for mode in ("l1", "l2")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path)
    for row in run(parser.parse_args().upstream):
        print(json.dumps(row, allow_nan=False))
