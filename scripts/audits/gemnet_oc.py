"""One capped neighbor per atom in a chain. Only the atom labels change.

Use --upstream in the fairchem ocp2.0 environment. This test isolates the
directed-to-undirected conversion after nearest-neighbor selection.
"""

import argparse
import json

import torch


def reference(owner, graph):
    batch = torch.zeros(3, dtype=torch.long)
    return owner.symmetrize_edges(graph, batch)[0]["edge_index"]


def native(graph):
    from enerzyme.models.gemnet.geometry import symmetrize_edges

    j, i = graph["edge_index"]
    r, s, *_ = symmetrize_edges(i, j, graph["distance"], graph["vector"])
    return torch.stack((s, r))


def probe(symmetrize):
    x = torch.tensor([[0., 0., 0.], [1., 0., 0.], [2.5, 0., 0.]], dtype=torch.double)
    for order in (torch.arange(3), torch.arange(2, -1, -1)):
        positions = x[order]
        distance = torch.cdist(positions, positions).fill_diagonal_(float("inf"))
        i = torch.arange(3)
        j = distance.argmin(1)
        graph = dict(edge_index=torch.stack((j, i)), cell_offset=torch.zeros(3, 3, dtype=torch.long),
                     num_neighbors=torch.tensor([3]), distance=distance[i, j], vector=positions[j]-positions[i])
        selected = symmetrize(graph)
        yield dict(order=order.tolist(), directed_edges=selected.shape[1],
                   original_pairs=sorted(order[selected].T.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    if args.upstream:
        from ocpmodels.models.gemnet_oc.gemnet_oc import GemNetOC

        owner = GemNetOC.__new__(GemNetOC)
        results = probe(lambda graph: reference(owner, graph))
    else:
        results = probe(native)
    for row in results:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
