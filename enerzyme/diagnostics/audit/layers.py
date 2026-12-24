"""Inspect the registry and each preset's configured layer stack on the CPU."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from ..harness import build


def inventory():
    """Each preset appears once per layer name regardless of the number of instances."""
    from enerzyme.models.presets import available_architectures, default_params

    users = defaultdict(list)
    counts = defaultdict(int)
    stacks = {}
    for name in available_architectures():
        _, layers = default_params(name)
        stack = [layer["name"] for layer in layers]
        stacks[name] = stack
        for kind in stack:
            counts[kind] += 1
        for kind in dict.fromkeys(stack):
            users[kind].append(name)
    return {
        "presets": len(stacks),
        "stacks": stacks,
        "layers": {kind: {"calls": counts[kind], "presets": names} for kind, names in sorted(users.items())},
    }


def plans(names):
    from enerzyme.models.mp.fusion import explain_layers

    return {name: explain_layers(build(name)) for name in names}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit layers", description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inventory", action="store_true", help="show layer counts across the registry (default)")
    source.add_argument("--plans", action="store_true", help="inspect the selected models without running inference")
    parser.add_argument("--only", nargs="+", help="one or more presets for --plans")
    parser.add_argument("--out", type=Path, help="write a new JSON file instead of stdout")
    args = parser.parse_args(argv)
    if args.plans != bool(args.only):
        parser.error("Use --plans and --only together.")
    result = plans(args.only) if args.plans else inventory()
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as stream:
            print(text, file=stream)
    else:
        print(text)
