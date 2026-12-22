"""Export numeric tensors in a separate environment with the publisher's checkpoint reader."""

import argparse
import hashlib
from pathlib import Path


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
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected release checkpoint at {path}: {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=RELEASE_DIGESTS)
    parser.add_argument("source")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.model.startswith("mace-"):
        import torch

        verify_release(Path(args.source), RELEASE_DIGESTS[args.model])
        model = torch.load(args.source, map_location="cpu", weights_only=False)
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
        verify_release(spec.dir / "params.pkl", RELEASE_DIGESTS[args.model])
        verify_release(spec.dir / "hyperparameters.json", TAURI_CONFIG_DIGESTS[args.model])
        params, static = load_params(str(source), precision="float64")
        from so3lr.mlff.nn.embed.embed_sparse import nlh_reference_distance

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
        np.savez(args.output, **arrays)


if __name__ == "__main__":
    main()
