"""Export numeric tensors in a separate environment with the publisher's checkpoint reader."""

import argparse
import hashlib
from pathlib import Path


def verify_release(path, expected):
    # Both original formats contain pickled Python objects. Check before decoding.
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected release checkpoint at {path}: {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("mace-polar-1-s", "so3lr-tauri-m-2606"))
    parser.add_argument("source")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.model == "mace-polar-1-s":
        import torch

        verify_release(
            Path(args.source),
            "e4495612037b3b3312633182882a38a694ecac9ea0be2b9889ac0b2a84a99510",
        )
        model = torch.load(args.source, map_location="cpu", weights_only=False)
        if type(model).__name__ != "PolarMACE" or len(model.interactions) != 1:
            raise ValueError("Expected the published MACE-POLAR-1-S checkpoint")
        torch.save(
            dict(
                model=args.model,
                state=model.state_dict(),
                learned=[name for name, _ in model.named_parameters()],
            ),
            args.output,
        )
    else:
        import numpy as np
        import jax

        jax.config.update("jax_enable_x64", True)
        from so3lr.flash.loader import load_params
        from so3lr.model_registry import resolve_model

        source = Path(args.source)
        if source.is_file():
            source = source.parent
        spec = resolve_model(str(source))
        verify_release(
            spec.dir / "params.pkl",
            "7293f2c12e0d807f73c0d7f2b70c5bee5779af815dae9feacd2091b031753426",
        )
        params, static = load_params(str(source), precision="float64")
        from so3lr.mlff.nn.embed.embed_sparse import nlh_reference_distance

        arrays = {"rmin": nlh_reference_distance()}

        def flatten(prefix, values):
            for key, value in values.items():
                name = prefix + key
                if isinstance(value, dict):
                    flatten(name + "/", value)
                else:
                    arrays[name] = np.asarray(value)

        flatten("", params)
        flatten("static/", {k: v for k, v in static.items() if k != "dtype"})
        np.savez(args.output, **arrays)


if __name__ == "__main__":
    main()
