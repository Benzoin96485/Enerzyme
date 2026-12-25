"""Compare EquiformerV2 spherical sampling with the pinned upstream implementation.

The default witness uses one degree-two channel. The optional ethanol
control substitutes both upstream transformer blocks into the same
differentiable force field. It keeps the Enerzyme frames and energy
head. The OC20 model's separate force head is outside this comparison.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from test.helpers.equiformer_fixture import upstream_modules
from test.helpers.equiformer_v2_parity_utils import FIXTURE_ROOT, build_so3_grids_v2, match_recipe


def witness(resolution=None):
    """Compare coefficients and the gradient of half their squared norm."""
    from activation import SeparableS2Activation as Upstream
    from enerzyme.models.mp.equivariant.s2.activation import SeparableS2Activation

    # Real harmonics in degree-major order. The order-one pair rotates
    # with (cos, sin) = (3/5, 4/5), and order two sees twice the angle.
    x = torch.tensor([1, 2, 0, 1, 2, -1, 1, -2, 2], dtype=torch.double).view(1, 9, 1) / 2
    action = torch.eye(9, dtype=x.dtype)
    for i, j, c, s in ((1, 3, 15, 20), (5, 7, 15, 20), (4, 8, -7, 24)):
        action[i, i] = action[j, j] = c / 25
        action[i, j], action[j, i] = s / 25, -s / 25
    torch.testing.assert_close(action.T @ action, torch.eye(9, dtype=x.dtype))

    def sample(activation, grids):
        def evaluate(v):
            v = v.detach().requires_grad_()
            out = activation(x[:, 0], v, grids)
            (grad,) = torch.autograd.grad(0.5 * out.square().sum(), v)
            return out.detach(), grad

        return evaluate(x), evaluate(action @ x)

    a, b = build_so3_grids_v2(2, resolution)
    native = sample(SeparableS2Activation(2, 2), a.double())
    fixture = sample(Upstream(2, 2), b.double())
    row = dict(grid=[b[2][2].lat_resolution, b[2][2].long_resolution])
    for i, key in enumerate(("coefficients", "input_gradient")):
        row[key] = dict(
            native=float((native[1][i] - action @ native[0][i]).norm()),
            upstream=float((fixture[1][i] - action @ fixture[0][i]).norm()),
            mismatch=max(float((u[i] - v[i]).norm()) for u, v in zip(native, fixture, strict=True)),
        )
    return row


def _native(source):
    from enerzyme.diagnostics.harness import build
    from enerzyme.models.equiformer_v2.defaults import DEFAULT_BUILD_PARAMS, DEFAULT_LAYER_PARAMS
    from scripts.rotation_orbit.ethanol import WIDTH

    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    options = next(t for t in layers if t["name"] == "Core")["params"]
    options.update(
        sphere_channels=WIDTH,
        attn_hidden_channels=WIDTH,
        num_heads=4,
        attn_alpha_channels=WIDTH // 2,
        attn_value_channels=WIDTH // 4,
        ffn_hidden_channels=2 * WIDTH,
        edge_channels=WIDTH,
    )
    model = build("equiformer_v2", layers, dict(DEFAULT_BUILD_PARAMS, dim_embedding=WIDTH)).double().eval()
    match_recipe(model, source, to_native=True)
    return model


class _UpstreamBlock(torch.nn.Module):
    def __init__(self, base, local, world):
        super().__init__()
        from eqv2_so3 import CoefficientMappingModule, SO3_Rotation
        from transformer_block import TransBlockV2

        from scripts.rotation_orbit.ethanol import WIDTH as c

        self.rotation = SO3_Rotation(2)
        self.block = TransBlockV2(
            sphere_channels=c,
            attn_hidden_channels=c,
            num_heads=4,
            attn_alpha_channels=c // 2,
            attn_value_channels=c // 4,
            ffn_hidden_channels=2 * c,
            output_channels=c,
            lmax_list=[2],
            mmax_list=[2],
            SO3_rotation=[self.rotation],
            mappingReduced=CoefficientMappingModule([2], [2]),
            SO3_grid=build_so3_grids_v2(2, local)[1],
            max_num_elements=95,
            edge_channels_list=[32, c, c],
            attn_activation="scaled_silu",
            ffn_activation="scaled_silu",
        )
        if local != world:
            self.block.ffn.SO3_grid = build_so3_grids_v2(2, world)[1]
        self.double()
        dst, src = (dict(m.named_parameters()) for m in (self.block, base))
        if dst.keys() != src.keys():
            raise ValueError("Mismatched transformer parameters.")
        with torch.no_grad():
            for key, p in dst.items():
                p.copy_(src[key].reshape_as(p))

    def forward(self, x, z, radial, edges, batch, rotation, num_graphs):
        from eqv2_so3 import SO3_Embedding

        # set_wigner in the publisher model detaches the rotations.
        # Supply the very same differentiable matrices on both sides.
        self.rotation.wigner = rotation[0].wigner
        self.rotation.wigner_inv = rotation[0].wigner_inv
        self.rotation.device, self.rotation.dtype = x.device, x.dtype
        inputs = SO3_Embedding(0, [2], x.embedding.size(-1), x.device, x.dtype)
        inputs.set_embedding(x.embedding)
        inputs.set_lmax_mmax([2], [2])
        x.embedding = self.block(inputs, z, radial, edges, batch).embedding
        return x


def _substitute(model, local=None, world=None):
    result = deepcopy(model)
    for layer in result.blocks:
        layer.module = _UpstreamBlock(layer.module, local, world)
    return result.eval()


def _gaps(values, baseline):
    rotation = (values - values[:1]).flatten(1).norm(dim=1)
    drift = (values - baseline).flatten(1).norm(dim=1)
    return dict(
        rotation_max=float(rotation.max()),
        pose=int(rotation.argmax()),
        identity_change=float(drift[0]),
        max_change=float(drift.max()),
    )


def trained(paths, offsets, count, size=4):
    from enerzyme import rebuild_precision_tables
    from enerzyme.certification._witness import evaluate, rotations
    from scripts.rotation_orbit.ethanol import TRAIN, batch, digest, load

    data, source = load(*paths, family="v2")
    native = _native(source)
    controls = dict(
        recipe=source,
        native=native,
        upstream_blocks=_substitute(native),
        upstream_local12=_substitute(native, 12),
        upstream_world12=_substitute(native, world=12),
    )
    for n in (12, 18, 24):
        controls[f"upstream_both{n}"] = _substitute(native, n, n)
    for order in (None, 11, 17, 23):
        controls[f"fp64_order{order}" if order else "fp64_same"] = rebuild_precision_tables(
            source, quadrature_order=order
        )[0]

    poses = torch.stack([torch.eye(3, dtype=torch.double), *rotations(count)])
    for offset in offsets:
        x = batch(data, [TRAIN + offset])[0]
        rows = {}
        for name, model in controls.items():
            groups = (evaluate(model, x, part) for part in poses.split(size))
            values = [torch.cat(t).reshape(count + 1, -1) * data["scale"] for t in zip(*groups, strict=True)]
            if name == "recipe":
                baseline = values
            rows[name] = {k: _gaps(v, b) for k, v, b in zip(("E", "Fa"), values, baseline, strict=True)}
        yield dict(
            validation=offset,
            index=int(data["ids"][TRAIN + offset]),
            checkpoint=digest(paths[1]),
            rotations=count,
            seed=419,
            batch_size=size,
            fields=["kcal/mol", "kcal/mol/Å"],
            reference="Enerzyme V2 recipe, fixed frames and energy gradient convention",
            cases=rows,
        )


def main():
    from scripts.rotation_orbit.ethanol import VALIDATION

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ethanol", nargs=2, type=Path, metavar=("DATA", "CHECKPOINT"))
    parser.add_argument("--validation", nargs="+", type=int)
    parser.add_argument("--rotations", type=int, default=64)
    args = parser.parse_args()
    offsets = args.validation or [0]
    if not args.ethanol and args.validation:
        parser.error("--validation requires --ethanol.")
    if args.rotations < 1 or not all(0 <= i < VALIDATION for i in offsets):
        parser.error("Use positive rotations and validation offsets from 0 to 49.")
    torch.set_num_threads(1)
    pin = (FIXTURE_ROOT / "COMMIT_SHA").read_text().strip()
    with upstream_modules(FIXTURE_ROOT):
        rows = (
            trained(args.ethanol, offsets, args.rotations)
            if args.ethanol
            else (witness(n) for n in (None, 12, 18, 24))
        )
        for row in rows:
            print(json.dumps(dict(pin=pin, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
