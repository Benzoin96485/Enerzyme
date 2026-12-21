"""Map the shipped V3 recipe parameter owners to the native stack."""

from enerzyme.models.equiformer_v3.recipe import RecipeAttention


def native_name(name):
    if not name.startswith("blocks."):
        return name
    _, index, local = name.split(".", 2)
    op, key = local.removeprefix("fn.op_").split(".", 1)
    if index == "0":
        prefix = "embed" if op == "projection" else "embed.degree"
        return f"{prefix}.{op}.{key}"
    if op == "norm":
        return f"head.norm.{key}"
    block = f"blocks.{int(index) - 1}.module"
    if op in ("norm_1", "norm_2"):
        return f"{block}.{op}.{key}"
    ffn = {
        "up": "so3_linear_1",
        "scalar_mlp": "scalar_mlp.0.linear",
        "gate": "grid_mlp.gating_linear",
        "grid_linear_1": "grid_mlp.grid_linear_1",
        "grid_linear_2": "grid_mlp.grid_linear_2",
        "down": "so3_linear_2",
    }
    if op in ffn:
        return f"{block}.ffn.{ffn[op]}.{key}"
    return f"{block}.ga.{RecipeAttention.native_name(local)}"
