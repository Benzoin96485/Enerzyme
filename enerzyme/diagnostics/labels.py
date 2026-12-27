"""Read the same physical labels for assessment, precision selection and fusion timing."""

import math

from ..certification.inputs import _real, molecular_graph


def label_arguments(parser, *, stress=False, components=()):
    parser.add_argument("--energy-scale", type=lambda x: x if x == "std" else float(x), default=1.,
                        help="multiply predicted E and Fa by a number or checkpoint std")
    parser.add_argument("--energy-shift", type=lambda x: x if x == "mean" else float(x), default=0.,
                        help="add a number or checkpoint mean to scaled total E")
    fields = "E, Fa and/or stress" if stress else "E and/or Fa"
    help_text = ("Train on weighted mean squared errors in model units. Repeat for " + fields
                 + ". E_per_atom divides each total E residual by its atom count before squaring.")
    if components:
        help_text += " Or choose a zero-target probe or frozen inference with " + ", ".join(components) + "."
    parser.add_argument("--loss", action="append", metavar="TERM" if components else "FIELD=WEIGHT",
                        help=help_text)


def units(energy_scale, energy_shift, normalization):
    if energy_scale == "std":
        energy_scale = normalization.get("std")
    if energy_shift == "mean":
        energy_shift = normalization.get("mean")
    if (not all(type(x) in (int, float) and math.isfinite(x) for x in (energy_scale, energy_shift))
            or energy_scale <= 0):
        raise ValueError("Use a positive finite scale and finite shift, or a checkpoint with scalar std and mean.")
    return energy_scale, energy_shift


def graph_and_labels(sample, observables, index, build=molecular_graph, *, needs_cell=False, scalars=None):
    raw = dict(sample)
    labels = {k: _real(raw.pop(k), k) for k in observables if k in raw}
    # Only exact scalar input layers can claim extra columns. Keep the
    # geometry parser strict, including for typos and cached distances.
    extra = {name: _real(raw.pop(name), name) for name in scalars or () if name in raw}
    graph = build(raw)
    for name, domain in (scalars or {}).items():
        if name not in extra:
            raise ValueError(f"Missing embedding input {name} at frame {index}. Supply one value per {domain}.")
        value = extra[name]
        if ((domain == "atom" and value.shape != (len(graph["Za"]),))
                or (domain == "graph" and value.numel() != 1)):
            raise ValueError(f"Expected one {name} value per {domain} at frame {index}.")
        graph[name] = value.reshape(-1)
    if needs_cell and "cell" not in graph and graph["offsets"].any():
        raise ValueError("This model reads the cell or PBC flags. Image offsets alone cannot describe the input.")
    for key, y in labels.items():
        if ((key == "E" and y.numel() != 1) or (key == "Fa" and y.shape != (len(graph["Za"]), 3))
                or (key == "stress" and y.shape != (3, 3))):
            raise ValueError(f"Wrong {key} label shape at frame {index}.")
    return graph, labels


def model_targets(labels, weights, scale, shift, index):
    if not weights:
        return
    from ..models.mp.calibration import loss_label

    terms = []
    for term, weight in weights.items():
        key = loss_label(term)
        if key not in labels:
            raise ValueError(f"Missing labels for the requested training loss at frame {index}.")
        # Subtract large energy offsets in FP64 before casting the residual target.
        y = (labels[key] - (shift if key == "E" else 0.)) / scale
        terms.append((term, weight, y))
    return terms


def training_batch(rows, *, scalars=None):
    """Keep labels separate from collated inputs and preserve the frame order."""
    import torch

    from ..models.mp.calibration import loss_label
    from .harness import pack_graphs

    indices, graphs, terms = zip(*rows)
    targets = None
    if terms[0] is not None:
        targets = []
        for field in zip(*terms, strict=True):
            key, weight, _ = field[0]
            values = [y.reshape(1) if loss_label(key) == "E" else y for _, _, y in field]
            targets.append((key, weight, torch.cat(values)))
    return dict(frames=list(indices)), pack_graphs(graphs, scalars=scalars), targets
