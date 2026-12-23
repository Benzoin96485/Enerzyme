"""Lazy command dispatch for developer audits of built-in presets and IR."""

import argparse
from importlib import import_module

_CHECKS = {
    "reports": "locate the largest errors and inspect saved certification results",
    "presets": "report symmetry, gradient and static IR contracts for named models",
    "orbits": "compare untrained native and recipe E/F under transformations",
    "roundoff": "check CPU forward and coordinate VJP coverage on matched synthetic inputs",
    "contracts": "audit the operator vocabulary against packaged recipes",
    "rewrites": "verify selected static and search-space rewrites",
    "migration": "compare backends and export an editable preset template",
    "coverage": "inspect the pipeline, basis reads and training backends",
    "search": "compare the rewrite candidates reached at different budgets",
    "forces": "compare eager and compiled energy, forces and parameter gradients",
    "response": "probe force response at known coordinate derivative cuts",
    "mesh": "calibrate and replay periodic mesh evaluation on a triclinic control",
    "layers": "inspect the registry or explain individual preset layer stacks",
    "e3nn": "compare scripted, eager and traced e3nn contractions",
}


def add_arguments(subparsers):
    parser = subparsers.add_parser(
        "audit", help="inspect presets, recipes, compiler rewrites and execution",
        description="Choose an audit. Append --help after the name for its arguments.",
        epilog="\n".join(f"  {name:12} {description}" for name, description in _CHECKS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("check", choices=tuple(_CHECKS))
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)


def run(args):
    if args.check not in _CHECKS:
        raise ValueError("Unknown audit")
    return import_module(f".{args.check}", __name__).main(args.arguments) or 0
