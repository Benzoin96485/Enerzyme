"""Check published energy, forces and stress on identical periodic snapshots.

Run --export in the publisher environment, then --reference with Enerzyme.
M3GNet and MatterSim use independent neighbor builders. GGNN uses a common
directed ASE graph. Check both input and checkpoint identity on replay.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from ase import Atoms
import numpy as np


_MP = "m3gnet_mp"
_BUNDLE = {
    "m3gnet.json": "1aff67d1a07d460185d6e97286147a3e508cf323a532a70412832f374695ff72",
    "m3gnet.index": "7b6cdf0924e0ba9ac8d66c2905bf49ab3365e56def73de90b154d1506cfcc6ce",
    "m3gnet.data-00000-of-00001": "3d6d4bd777eb7af8efe7ccae0804ffbc58cdb9aac946db08b01e7e5f41eb70eb",
}
_FLASH = "equflashv2_ggnn"
_RELEASES = {
    "068ce25767d5064fae41ffac352484ae59a8544ee671607a09dffdc6d62402a2": _FLASH,
    "28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be": "mattersim_v1_1m",
    "e3df9fa708725e3d453140646c7d1838324b347a3d1214cf1440522146f872b5": "mattersim_v1_5m",
}


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _release(path):
    if path.is_dir():
        if not all(_sha256(path / name) == expected for name, expected in _BUNDLE.items()):
            raise ValueError("Expected the original MP-2021.2.8-EFS bundle.")
        return _MP, _BUNDLE["m3gnet.data-00000-of-00001"]
    digest = _sha256(path)
    return _RELEASES.get(digest), digest


def _fixed_cell(path):
    """Read the shared snapshot format before building either model's neighbor list."""
    with np.load(path, allow_pickle=False) as d:
        cell, z, frames = d["cell"], d["z"], d["R"]
        if (cell.shape != (3, 3) or cell.dtype.kind not in "fiu" or not np.isfinite(cell).all()
                or np.linalg.matrix_rank(cell.astype(float)) != 3):
            raise ValueError("Expected a nonsingular, finite fixed cell.")
        if "pbc" in d and (d["pbc"].shape not in ((), (3,)) or not (d["pbc"] == 1).all()):
            raise ValueError("Expected a fully periodic fixed cell.")
        if (z.ndim != 1 or not z.size or z.dtype.kind not in "iu" or z.min() < 1 or z.max() > 118
                or frames.ndim != 3 or not len(frames) or frames.shape[1:] != (len(z), 3)
                or frames.dtype.kind not in "fiu" or not np.isfinite(frames).all()):
            raise ValueError("Expected nonempty z[N] and finite R[frames, N, 3].")
    return frames, z, cell


def _frames(paths, selected=None):
    for path in paths:
        digest = _sha256(path)
        frames, z, cell = _fixed_cell(path)
        for index in range(len(frames)) if selected is None else selected:
            if not 0 <= index < len(frames):
                raise ValueError(f"Frame {index} outside {path}.")
            yield dict(source=path.name, sha256=digest, frame=index), Atoms(
                numbers=z, positions=frames[index], cell=cell, pbc=True,
            )


def _gg_graph(key, atoms, device):
    import torch
    from ase.neighborlist import neighbor_list

    i, j, images = neighbor_list("ijS", atoms, 6.)
    rows = np.column_stack([i, j, images]).astype("<i8")
    key.update(pairs=len(i), edges=hashlib.sha256(rows.tobytes()).hexdigest())
    z = torch.as_tensor(atoms.numbers, device=device)

    def real(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

    return dict(Ra=real(atoms.positions), Za=z, idx_i=torch.as_tensor(i, device=device),
                idx_j=torch.as_tensor(j, device=device), offsets=real(images @ atoms.cell.array),
                cell=real(atoms.cell.array), N=[len(z)], batch_seg=torch.zeros_like(z),
                natoms=z.new_tensor([len(z)]), ptr=z.new_tensor([0, len(z)]), cell_offsets=real(images))


def _port_fields(graph):
    return {k: v for k, v in graph.items() if k not in ("cell_offsets", "ptr", "natoms")}


def _mp_publisher(path, variables):
    import m3gnet
    from m3gnet.models import M3GNet, Potential
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    model = M3GNet.from_dir(str(path.resolve()))
    potential = Potential(model=model)
    reader = tf.train.load_checkpoint(str(path / "m3gnet"))
    with variables.open("xb") as stream:
        np.savez(stream, **{k: reader.get_tensor(k) for k in reader.get_variable_to_shape_map()
                            if k.endswith("/.ATTRIBUTES/VARIABLE_VALUE")})

    def step(atoms):
        graph = model.graph_converter(atoms).as_tf().as_list()
        e, f, s = potential.get_efs_tensor(graph, include_stresses=True)
        # M3GNet multiplies the strain derivative by this factor to report GPa.
        stress = s.numpy().reshape(3, 3).astype(float) / 160.21766208
        return dict(E=e.numpy().item(), Fa=f.numpy().tolist(), stress=stress.tolist())

    return step, dict(m3gnet=m3gnet.__version__, tensorflow=tf.__version__, variables=_sha256(variables))


def _publisher(path, device):
    from mattersim.forcefield import MatterSimCalculator

    calc = MatterSimCalculator(load_path=str(path), device=device, compute_stress=True)

    def step(atoms):
        atoms.calc = calc
        return dict(E=float(atoms.get_potential_energy()), Fa=atoms.get_forces().tolist(),
                    stress=atoms.get_stress(voigt=False).tolist())

    return step


def load_port(name, path, device, bound, variables=None):
    import torch

    from enerzyme.models.mp.fusion import compile_layers
    from scripts.audits.contacts.audit_public_variants import build, load_matter, load_mp

    if name == _FLASH:
        from scripts.audits.contacts.audit_public_variants import load_flash
        from scripts.audits.contacts.uno_crystal_models import Flash

        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        model = build(name).float()
        load_flash(model, Flash(raw).float().eval())
        if bound:
            compiled = build(name, bound=True).float()
            compiled.load_state_dict(model.state_dict(), strict=True)
            model = compiled
    else:
        model = build(name, bound=bound).float()
        if name == _MP:
            config = json.loads((path / "m3gnet.json").read_text())
            if isinstance(config, str):
                config = json.loads(config)
            with np.load(variables, allow_pickle=False) as tensors:
                load_mp(model, tensors, config.get("config", config))
        else:
            load_matter(model, torch.load(path, map_location="cpu", weights_only=True))
    return compile_layers(model.to(device).requires_grad_(False))


def material_graph(atoms, device):
    import torch

    from enerzyme.data.neighbor_list import cutoff_neighbor_list

    def real(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    i, j, offsets = cutoff_neighbor_list(atoms.positions, 5., atoms.cell.array, True)
    z = torch.tensor(atoms.numbers, dtype=torch.long, device=device)
    return dict(Ra=real(atoms.positions), Za=z, N=[len(z)], batch_seg=torch.zeros_like(z),
                idx_i=torch.tensor(i, device=device), idx_j=torch.tensor(j, device=device),
                cell=real(atoms.cell.array), offsets=real(offsets))


def _serializable(out):
    return dict(E=out["E"].item(), Fa=out["Fa"].tolist(), stress=out["stress"].tolist())


def _port(name, path, device, bound, variables=None):
    from enerzyme.models.mp.stress import energy_forces_stress

    model = load_port(name, path, device, bound, variables)

    def step(item):
        fields = _port_fields(item) if name == _FLASH else material_graph(item, device)
        out = energy_forces_stress(model, fields)
        if name == _FLASH:
            # GGNN reports the symmetric strain derivative.
            out["stress"] = (out["stress"] + out["stress"].T) / 2
        return _serializable(out)

    return step


def _max_error(name, actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Mismatched or nonfinite {name}.")
    return float(np.max(np.abs(a - b)))


def _errors(result, reference):
    return {k: _max_error(k, result[k], reference[k]) for k in ("E", "Fa", "stress")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="MP bundle directory, MatterSim or EquFlashV2 OAM file")
    parser.add_argument("trajectory", type=Path, nargs="+")
    parser.add_argument("--frames", type=int, nargs="+", help="zero-based indices per input, default all")
    parser.add_argument("--ggnn", type=Path, help="GGNN checkout root for OAM export")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=Path, help="write upstream JSON Lines and, for MP only, a sibling .npz")
    mode.add_argument("--reference", type=Path, help="compare with upstream JSON Lines")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native", action="store_true", help="use named blocks in the comparison")
    args = parser.parse_args()
    model, digest = _release(args.release)
    if model is None or args.export and args.native:
        parser.error("Choose a supported release. --native requires --reference.")
    if model == _MP and args.export and args.device != "cpu":
        parser.error("Use CPU for TensorFlow export.")
    variables = (args.export or args.reference).with_suffix(".npz") if model == _MP else None
    if bool(args.ggnn) != bool(args.export and model == _FLASH):
        parser.error("Use --ggnn only and always when exporting EquFlashV2.")
    if args.frames and len(set(args.frames)) != len(args.frames):
        parser.error("Select distinct frames.")
    env = dict(device=args.device, ase=version("ase"))
    if model != _MP or args.reference:
        import torch

        env["torch"] = torch.__version__
    frames = _frames(args.trajectory, args.frames)
    if model == _FLASH:
        frames = ((key, _gg_graph(key, atoms, args.device)) for key, atoms in frames)
    if args.export:
        if args.export.exists() or args.export == variables:
            parser.error("Use a fresh JSON Lines output path.")
        if model == _MP:
            step, details = _mp_publisher(args.release, variables)
        elif model == _FLASH:
            from scripts.audits.contacts.ggnn_reference import publisher

            raw = torch.load(args.release, map_location="cpu", weights_only=True, mmap=True)
            evaluate, details = publisher(args.ggnn, raw, args.device)

            def step(item):
                return _serializable(evaluate(item))
        else:
            step, details = _publisher(args.release, args.device), {"mattersim": version("mattersim")}
        with args.export.open("x") as out:
            for key, item in frames:
                row = dict(**key, model=model, release=digest, **env, **details, **step(item))
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
        return
    variables_hash = _sha256(variables) if variables else None
    step = _port(model, args.release, args.device, not args.native, variables)
    with args.reference.open() as f:
        for (key, item), ref in zip(frames, map(json.loads, f), strict=True):
            if variables_hash != ref.get("variables"):
                raise ValueError("Different exported TensorFlow variables.")
            if digest != ref["release"] or ref["model"] != model or any(v != ref[k] for k, v in key.items()):
                raise ValueError("Different input, frame order or checkpoint.")
            row = dict(**key, model=model, release=digest, **env, backend="native" if args.native else "recipe",
                       upstream={k: v for k, v in ref.items() if k not in (*key, "E", "Fa", "stress", "release", "model")},
                       max_abs=_errors(step(item), ref))
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
