"""List or copy installed configurations, a sample trajectory and the recipe schema."""

from importlib.resources import files


def catalog():
    root = files("enerzyme").joinpath("config")
    result = {item.name: item for item in root.iterdir() if item.name.endswith((".yaml", ".extxyz"))}
    for group in ("recipes", "pretrained_md"):
        result.update({group + "/" + item.name: item for item in root.joinpath(group).iterdir()
                       if item.name.endswith(".yaml") or item.name == "recipe.schema.json"})
    return result


def add_arguments(subparsers):
    from pathlib import Path

    parser = subparsers.add_parser("examples", description=__doc__, help="list or copy installed model and data examples")
    parser.add_argument("name", nargs="?", help="name from the list, e.g. recipes/vector.yaml")
    parser.add_argument("--match", help="only list filenames containing this text")
    parser.add_argument("--output", type=Path, help="write a new file instead of printing its contents")
    parser.add_argument("--with-schema", action="store_true",
                        help="also place recipe.schema.json beside a standalone recipe")
    parser.set_defaults(examples_parser=parser)


def run(args):
    parser = args.examples_parser
    items = catalog()
    if args.name is None:
        if args.output or args.with_schema:
            parser.error("Choose an example to copy.")
        names = [n for n in sorted(items) if not args.match or args.match.casefold() in n.casefold()]
        if not names:
            parser.error("No matching examples. Run 'enerzyme examples' for a full list.")
        print("\n".join(names))
        return 0
    if args.match or args.name not in items:
        parser.error("Choose one exact filename from 'enerzyme examples'. Use --match when listing examples.")
    if args.with_schema and not (args.output and args.name.startswith("recipes/") and args.name.endswith(".yaml")):
        parser.error("--with-schema needs a standalone YAML recipe and --output.")
    if not args.output:
        print(items[args.name].read_text(encoding="utf-8"), end="")
        return 0
    try:
        schema_path = args.output.with_name("recipe.schema.json")
        schema = items["recipes/recipe.schema.json"].read_bytes() if args.with_schema else None
        if schema and (args.output == schema_path or (schema_path.exists() and schema_path.read_bytes() != schema)):
            parser.error(f"Conflicting schema at {schema_path}. Choose a new directory.")
        content = items[args.name].read_bytes()
        with args.output.open("xb") as f:
            f.write(content)
        if schema and not schema_path.exists():
            with schema_path.open("xb") as f:
                f.write(schema)
    except OSError as error:
        parser.error(str(error))
    return 0
