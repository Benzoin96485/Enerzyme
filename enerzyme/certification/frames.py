"""Stream a selected set of molecular graphs with resumable JSON Lines output."""

from contextlib import contextmanager, nullcontext
import json
from os import PathLike
from pathlib import Path

from .api import _evaluate, _graph_metadata, _resolve, _validate_options, certify
from .inputs import _ATOM_INPUTS, _embedding_graph, _npz_inputs, _separate_labels, embedding_inputs
from .journal import _decode, _digest


DATASET_HELP = "MD17 NPZ, XYZ, extended XYZ, graph JSON or JSON Lines"


def _npz_graphs(path, sparse, stress=False, source_ids=None, scalars=None):
    """Read MD17 coordinates or a periodic cell with an explicit graph radius."""
    import numpy as np

    with np.load(path, allow_pickle=False) as d:
        if not {"R", "z"} <= set(d.files) or {"cells", "lattice", "offsets", "idx_i", "idx_j"} & set(d.files):
            raise ValueError("Use R, z and optional cell arrays, or graph JSON with image offsets.")
        if "Fa" in d.files:
            raise ValueError("Remove 'Fa' from the NPZ. Store force labels as F[frames, atoms, 3].")
        if not sparse and {"cell", "pbc"} & set(d.files):
            raise ValueError("Specify graph_radius for periodic arrays or supply explicit graphs with offsets.")
        box = {k: d[k] for k in ("cell", "pbc") if k in d.files}
        xyz, z = d["R"], d["z"]
        if xyz.ndim != 3 or xyz.shape[1:] != (z.size, 3) or z.ndim != 1:
            raise ValueError("Use R[frames, atoms, 3] and z[atoms].")
        cells = box.get("cell")
        if cells is not None and cells.shape not in ((3, 3), (len(xyz), 3, 3)):
            raise ValueError("Use cell[3, 3] or cell[frames, 3, 3] with row lattice vectors.")
        shared, columns = _npz_inputs(d, len(xyz), len(z), source_ids=source_ids, scalars=scalars)
        shapes = [("E", "E", (len(xyz),)), ("F", "Fa", xyz.shape)]
        if stress:
            shapes.append(("stress", "stress", (len(xyz), 3, 3)))
        for key, dest, shape in shapes:
            if key in d:
                y = d[key]
                if key == "E" and y.shape == (len(xyz), 1):
                    y = y[:, 0]
                if y.shape != shape:
                    raise ValueError(f"Expected {key} with shape {shape}.")
                columns[dest] = y
        for i, positions in enumerate(xyz):
            if cells is not None and cells.ndim == 3:
                box["cell"] = cells[i]
            yield dict(Ra=positions, Za=z, **box, **shared, **{k: v[i] for k, v in columns.items()})


def _stress_header(line):
    from ase.io.extxyz import key_val_str_to_dict

    info = key_val_str_to_dict(line)
    # ASE decoded the column-major header. Pass a flat array through
    # its calculator setup, which drops the lower triangle of 3x3 matrices.
    if "stress" in info:
        info["stress"] = info["stress"].ravel()
    return info


def _read(path, with_labels=False, sparse=False, stress=False, source_ids=None, scalars=None):
    suffix = path.suffix.lower()
    if suffix == ".npz":
        yield from _npz_graphs(path, sparse, stress, source_ids, scalars)
    elif suffix == ".json":
        frames = json.loads(path.read_text())
        yield from frames if isinstance(frames, list) else [frames]
    elif suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif suffix in (".xyz", ".extxyz"):
        from ase.io import iread
        from ..data.datatype import ase_electronic_inputs

        options = dict(properties_parser=_stress_header) if with_labels and stress else {}
        for atoms in iread(path, index=":", format="extxyz", **options):
            frame = dict(Ra=atoms.positions, Za=atoms.numbers)
            if atoms.pbc.any():
                if not sparse:
                    raise ValueError("Supply an explicit graph with Cartesian image offsets for periodic inputs.")
                frame.update(cell=atoms.cell.array, pbc=atoms.pbc)
            if with_labels and atoms.calc is not None:
                # Only labels already read from the file. Never call a calculator.
                for name, key in (("energy", "E"), ("forces", "Fa")):
                    if name in atoms.calc.results:
                        frame[key] = atoms.calc.results[name]
                if stress and "stress" in atoms.calc.results:
                    from ase.stress import voigt_6_to_full_3x3_stress
                    value = atoms.calc.results["stress"]
                    if value.shape == (9,):
                        value = value.reshape(3, 3)
                    frame["stress"] = voigt_6_to_full_3x3_stress(value) if value.shape == (6,) else value
            frame.update(ase_electronic_inputs(atoms.info))
            for key in _ATOM_INPUTS:
                if key in atoms.arrays:
                    frame[key] = atoms.arrays[key]
            for key, domain in (scalars or {}).items():
                values = atoms.arrays if domain == "atom" else atoms.info
                if key in values:
                    frame[key] = values[key]
            yield frame
    else:
        raise ValueError(f"Use {DATASET_HELP}.")


def _radius_graph(frame, radius, allow_images, keep_cell=False):
    """Build only selected graphs, before casting coordinates or aligning frames."""
    import numpy as np

    from ..data.neighbor_list import cutoff_neighbor_list
    from .inputs import _real

    if (not isinstance(frame, dict) or "Ra" not in frame
            or {"idx_i", "idx_j", "offsets"} & frame.keys()):
        raise ValueError("Use graph_radius on coordinates without an explicit edge list.")
    data = dict(frame)
    cell = _real(data.pop("cell"), "cell").numpy() if "cell" in data else None
    pbc = np.asarray(data.pop("pbc", cell is not None))
    if pbc.dtype.kind not in "biu" or not np.isin(pbc, (0, 1)).all():
        raise ValueError("Expected boolean pbc flags.")
    if not allow_images and pbc.any():
        raise ValueError("This model reads the cell or PBC flags. Image offsets alone cannot describe the input.")
    i, j, offsets = cutoff_neighbor_list(_real(data["Ra"], "Ra").numpy(), radius, cell, pbc)
    if keep_cell and cell is not None:
        data.update(cell=cell, pbc=pbc)
    return dict(data, idx_i=i, idx_j=j, offsets=offsets)


def frames(path, selected, all_frames, *, with_labels=False, graph_radius=None, allow_images=True, stress=False,
           source_ids=None, periodic_frames=None, keep_cell=False, scalars=None):
    """Read in dataset order without materializing the trajectory."""
    if path is None:
        raise ValueError("Select --dataset for numerical analysis.")
    if selected is not None:
        selected = list(selected)
        if (not selected or any(type(i) is not int or i < 0 for i in selected)
                or len(set(selected)) != len(selected) or all_frames):
            raise ValueError("Use distinct nonnegative frame indices or select all frames.")
    pending = set(selected or [0])
    seen = False
    if isinstance(path, dict):
        path = [path]
    file_input = isinstance(path, (str, PathLike))
    source = _read(Path(path), with_labels, graph_radius is not None, stress, source_ids, scalars) if file_input else path
    for index, frame in enumerate(source):
        seen = True
        if all_frames or index in pending:
            if file_input and not with_labels:
                # A geometry-only check can use the assessment dataset. Keep
                # in-memory graph APIs strict and leave all other keys intact.
                frame, _ = _separate_labels(frame, ("E", "Fa"), index)
            if periodic_frames is not None and not periodic_frames and isinstance(frame, dict):
                # A cell can contribute no images at this pose. Capture the
                # periodic intent before reducing the graph to edge offsets.
                import numpy as np

                if (np.any(np.asarray(frame.get("pbc", frame.get("cell") is not None)))
                        or np.any(np.asarray(frame.get("offsets", ())))):
                    periodic_frames.append(index)
            if graph_radius is not None:
                frame = _radius_graph(frame, graph_radius, allow_images, stress or keep_cell)
            yield index, frame
            pending.discard(index)
        if not all_frames and not pending:
            return
    if not seen or (not all_frames and pending):
        raise ValueError("Empty dataset or missing requested frame indices.")


def _request(model, method, options):
    from ..models.mp.precision_identity import _option
    from ..models.mp.rotation_precision import _identity

    settings = dict(options)
    reference = settings.pop("reference", None)
    for key in ("witness", "direction"):
        if hasattr(settings.get(key), "tolist"):
            settings[key] = settings[key].tolist()
    versions = {}
    if method == "trace" or (method in ("risk", "sampled")
                             and settings.get("fp64_mode") in ("trace", "eager_trace")):
        from ..models.mp.recipe.precision_report import MIXED_CAST_RULE, _mixed_input_policy

        if _mixed_input_policy(model):
            versions["cast_rule"] = MIXED_CAST_RULE
    if method in ("risk", "sampled"):
        from ._dyadic import DISTANCE_RULE

        versions["distance_rule"] = DISTANCE_RULE
    if method in ("roundoff", "vjp"):
        from ..models.mp.recipe.roundoff.trace import STORED_OPERAND_RULE

        versions["stored_operand_rule"] = STORED_OPERAND_RULE
    if method in ("rigorous", "roundoff", "vjp"):
        from importlib.metadata import PackageNotFoundError, version

        try:
            versions["python-flint"] = version("python-flint")
        except PackageNotFoundError:
            versions["python-flint"] = None
    if method == "roundoff" and settings.get("compare_device") is not None:
        from ..models.mp.recipe.roundoff.device import comparison_target

        versions["comparison"] = comparison_target(settings.pop("compare_device"), settings.get("compare_repeats"))
    options = _option(settings)
    ref = _identity(reference) if reference is not None else None
    identity = _identity(model)
    request = _digest(dict(version=1, method=method, options=options, backend=versions, model=identity, reference=ref))
    return request, identity["tensors_sha256"]


@contextmanager
def _journal(output, resume):
    """Never truncate. Take a single-writer lock where POSIX locks are available."""
    path = Path(output)
    if resume and (path.is_symlink() or (path.exists() and not path.is_file())):
        raise ValueError("Resume requires a regular JSON Lines report file.")
    with path.open("a+" if resume else "x+", encoding="utf8") as file:
        try:
            from fcntl import flock, LOCK_EX, LOCK_NB
        except ImportError:
            if resume:
                raise ValueError("Resume requires file locking on this platform.") from None
        else:
            flock(file, LOCK_EX | LOCK_NB)
        file.seek(0)
        yield file


def _restore(line, request, frame, graph):
    report = _decode(line)
    metadata = report.metadata
    if (metadata.get("frame") != frame or metadata.get("request_sha256") != request
            or metadata.get("graph_sha256") != graph):
        raise ValueError("The saved prefix does not match the frame, graph, options, model or runtime.")
    return report


def certify_frames(model, dataset, *, method, indices=None, output=None, resume=False, joint=False, reuse_trace=False,
                   checkpoint=None, ff_id="FF01", init_seed=None, dtype=None, device=None,
                   weights="inference", block_backend=None, test_mode=False, **options):
    """Yield one report per selected frame, in dataset order.

    Pass a graph iterable or an XYZ, extended XYZ, JSON or JSON Lines path.
    All frames are processed by default. With output, flush each report to a
    new JSON Lines file. With resume=True, yield a matching completed prefix
    from that file and append missing frames. Only reuse trusted reports
    from the same code and environment. An incomplete line is never silently
    discarded. Keep model weights, behavior and options fixed while iterating.

    Use method="risk", joint=True to materialize the selected graphs and
    test one predeclared event across them in a single report. Use
    frame_sampling="uniform" with joint=True to test mean risk on
    those frames. Otherwise confidence statements apply to each frame
    individually. For method="trace", reuse_trace=True caches at most
    four trace layouts for this stream. It checks each original
    replay and recaptures on a mismatch. The estimate remains empirical.
    """
    _validate_options(method, options)
    if type(resume) is not bool or type(joint) is not bool:
        raise ValueError("Use booleans for resume and joint.")
    if type(reuse_trace) is not bool or (reuse_trace and method != "trace"):
        raise ValueError("Use reuse_trace=True only with method='trace'.")
    if method == "static":
        raise ValueError("Use certify without a dataset for static checks.")
    if joint and method != "risk":
        raise ValueError("A joint test across frames requires the risk method.")
    if not joint and options.get("frame_sampling") == "uniform":
        raise ValueError("Use joint=True for uniform sampling across the selected frames.")
    if resume and (output is None or joint):
        raise ValueError("Resume requires a per-frame output path.")
    model = _resolve(model, method, checkpoint, ff_id, init_seed, dtype, device, weights, block_backend, test_mode)
    scalars = embedding_inputs(model)
    rows = frames(dataset, indices, indices is None, scalars=scalars)
    control = None
    if reuse_trace:
        from ..models.mp.recipe.precision_report import _format
        from ..models.mp.recipe.roundoff.control import TraceControl

        control = TraceControl(model, (), _format(model), mode=options.get("fp64_mode", "trace"),
                               split_vjp=options.get("split_vjp", False))
    settings = dict(options, reuse_trace=True) if reuse_trace else options
    request = _request(model, method, settings)[0] if reuse_trace or (output is not None and not joint) else None

    def checked_digest(model):
        # Recheck after each yield and graph conversion. The same freshly
        # inspected tensors identify the model in the per-frame report.
        current, digest = _request(model, method, settings)
        if current != request:
            raise ValueError("Model, options or runtime changed during the certification stream.")
        return digest

    with (_journal(output, resume) if output is not None else nullcontext()) as file:
        if joint:
            ids, graphs = zip(*rows)
            report = certify(model, graphs, method=method, **options)
            report.metadata["frames"] = list(ids)
            if file is not None:
                file.write(report.to_json()+"\n")
                file.flush()
            yield report
            return
        reading = resume
        for index, data in rows:
            if reading:
                line = file.readline()
                if line:
                    graph = _graph_metadata(_embedding_graph(data, scalars, index=index))["graph_sha256"]
                    checked_digest(model)
                    yield _restore(line, request, index, graph)
                    continue
                reading = False
            if request is None:
                report = certify(model, data, method=method, **options)
            else:
                report = _evaluate(model, data, method, control, checked_digest=checked_digest, **options)
            report.metadata["frame"] = index
            if file is not None:
                report.metadata["request_sha256"] = request
                report.metadata["record_sha256"] = _digest(report.to_dict())
                file.write(report.to_json()+"\n")
                file.flush()
            yield report
        if reading and file.readline():
            raise ValueError("The saved report contains more frames than the requested selection.")
