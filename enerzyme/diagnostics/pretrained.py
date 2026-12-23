"""Convert public potentials and check rotations, fixed poses or short trajectories."""

import argparse
from contextlib import nullcontext
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile


RELEASE_DIGESTS = {
    "mace-polar-1-s": "e4495612037b3b3312633182882a38a694ecac9ea0be2b9889ac0b2a84a99510",
    "mace-polar-1-m": "fab8b8713c832f31a2a853aaa22fd638be8a369cbf5095e6b3e982a18d10e93a",
    "mace-polar-1-l": "9f65f8dc6ddaff1d631e299cb531376a7da5e68d1bef04f34a2d5073d5ef114b",
    "so3lr-tauri-s-2606": "7b8681c26a5a1198ef6c32cdd21a945659912f603b7469abccdb97828fcd1269",
    "so3lr-tauri-m-2606": "7293f2c12e0d807f73c0d7f2b70c5bee5779af815dae9feacd2091b031753426",
    "so3lr-tauri-l-2606": "0b5998bfd45929f344dd55174f542a4cfde6582458749477fcb6ad9e1d1d3d64",
}


TAURI_CONFIG_DIGESTS = {
    "so3lr-tauri-s-2606": "a82018995b78205212efd50465ca3e49394fb29ffa0624184eec1fae78022261",
    "so3lr-tauri-m-2606": "e6cbf62cd03131ba1a1ad762d2925ffb3bc6946c8f305210185021f6b8068f30",
    "so3lr-tauri-l-2606": "36bdbdc33e523e2ae2b3ace1db8ba8cabe252c47e446e494570e7b1c99f2f238",
}


def verify_release(path, expected):
    # Both original formats contain pickled Python objects. Check before decoding.
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected release checkpoint at {path}: {digest}")
    return data


def tauri_source(source, model):
    from so3lr.model_registry import resolve_model

    path = Path(source)
    spec = resolve_model(str(path.parent if path.is_file() else path))
    verify_release(spec.dir / "params.pkl", RELEASE_DIGESTS[model])
    verify_release(spec.dir / "hyperparameters.json", TAURI_CONFIG_DIGESTS[model])
    return str(spec.dir)


def convert(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.model.startswith("mace-"):
        data = verify_release(Path(args.source), RELEASE_DIGESTS[args.model])
        import torch

        model = torch.load(BytesIO(data), map_location="cpu", weights_only=False)
        tensors = dict(model=args.model, state=model.state_dict(),
                       learned=[name for name, _ in model.named_parameters()])
        with args.output.open("xb") as out:
            torch.save(tensors, out)
    else:
        import numpy as np
        import jax

        with jax.enable_x64():
            from so3lr.flash.loader import load_params
            from so3lr.mlff.nn.embed.embed_sparse import nlh_reference_distance

            params, static = load_params(tauri_source(args.source, args.model), precision="float64")
            arrays = {"rmin": nlh_reference_distance(), "static/model": args.model}

        def flatten(prefix, values):
            for key, value in values.items():
                name = prefix + key
                if isinstance(value, dict):
                    flatten(name + "/", value)
                else:
                    arrays[name] = np.asarray(value)

        flatten("", params)
        flatten("static/", {k: v for k, v in static.items() if k != "dtype"})
        if any(np.asarray(t).dtype.hasobject for t in arrays.values()):
            raise ValueError("Unexpected object in Tauri export.")
        with args.output.open("xb") as out:
            np.savez(out, **arrays)
    print(f"Converted {args.model} to {args.output}")


def add_arguments(subparsers):
    parser = subparsers.add_parser("pretrained", description=__doc__, help=__doc__)
    parser.add_argument("--reader", type=Path, help="publisher environment's Python executable")
    parser.add_argument("operation", choices=("convert", "rotations", "record", "compare"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    parser.set_defaults(pretrained_parser=parser)


def run(args):
    if args.reader:
        import subprocess

        if args.operation == "compare":
            args.pretrained_parser.error("Use the local environment to compare the two numerical records.")
        try:
            return subprocess.run([args.reader, "-IB", Path(__file__).absolute(),
                                   args.operation, *args.arguments], check=False).returncode
        except OSError as exc:
            args.pretrained_parser.error(str(exc))
    return main([args.operation, *args.arguments])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme pretrained", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("convert", help="extract tensors from a pinned publisher release")
    export.add_argument("model", choices=RELEASE_DIGESTS)
    export.add_argument("source", help="MACE release file or SO3LR registry name or directory")
    export.add_argument("output", type=Path, help="new .pt (MACE) or .npz (Tauri) file")
    export.set_defaults(func=convert)
    if __package__:
        from .trajectory import add_actions
    else:
        # A publisher environment has its own packages. Only load the
        # adjacent, standalone reader in this isolated Python process.
        from runpy import run_path
        add_actions = run_path(str(Path(__file__).with_name("trajectory.py")))["add_actions"]
    add_actions(sub, RELEASE_DIGESTS)
    args = parser.parse_args(argv)
    try:
        precision = nullcontext()
        if args.action in ("record", "rotations"):
            if args.backend == "enerzyme":
                if not __package__:
                    parser.error("Run the Enerzyme backend without --reader.")
            elif args.model.startswith("mace-"):
                if args.backend == "upstream-flash":
                    parser.error("Only Tauri supports upstream-flash.")
                verify_release(Path(args.checkpoint), RELEASE_DIGESTS[args.model])
            else:
                args.checkpoint = tauri_source(args.checkpoint, args.model)
                # Both modes use double precision for the coordinates. Keep
                # x64 enabled through the trajectory, including lazy JIT calls.
                if args.precision in ("float64", "mixed"):
                    import jax

                    precision = jax.enable_x64()
            if args.action == "rotations":
                if args.backend == "enerzyme":
                    digest = hashlib.sha256()
                    with Path(args.checkpoint).open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(chunk)
                    args.checkpoint_sha256 = digest.hexdigest()
                else:
                    args.checkpoint_sha256 = RELEASE_DIGESTS[args.model]
        with precision:
            return args.func(args) or 0
    except (OSError, ValueError, RuntimeError, TypeError, ImportError, KeyError, IndexError, StopIteration,
            BadZipFile, EOFError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
