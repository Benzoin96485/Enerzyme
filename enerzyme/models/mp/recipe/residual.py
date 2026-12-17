"""Shared pre-activation residual transforms and direct atomic readouts."""

import torch
from torch import nn

from ..head import ReadoutHead
from ..nn.mlp import DenseLayer, ResidualMLP, ResidualStack
from .ir import _name, _require
from .powers import activation_params


_WEIGHTS = ("orthogonal", "semi_orthogonal_glorot", "xavier_uniform")
_STACK_KEYS = {"depth", "activation", "activation_params", "learnable", "init", "zero_last", "dropout"}
_PROJECTION_KEYS = {"output_init", "bias"}


def check_residual(options, width, *, projection):
    keys = _STACK_KEYS | (_PROJECTION_KEYS if projection else set())
    _require(isinstance(options, dict) and options.keys() <= keys, "invalid residual options")
    depth = options.get("depth")
    _require(type(depth) is int and depth >= 0, "invalid residual depth")
    _require("activation" in options and options["activation"] in
             ("shifted_softplus", "swish", "relu_like", "tanh_like", "silu", None), "unsupported residual activation")
    _require(not ("activation_params" in options and "learnable" in options),
             "use either activation_params or learnable")
    if options["activation"] in ("silu", None):
        _require("activation_params" not in options and not options.get("learnable"), "unexpected activation parameters")
    if "activation_params" in options:
        activation_params(options["activation_params"], width)
    for key in ("learnable", "zero_last", "bias"):
        _require(type(options.get(key, False)) is bool, f"{key} must be boolean")
    init = options.get("init", "orthogonal")
    _require(init in _WEIGHTS, "unsupported residual initializer")
    _require(not (depth and width == 1 and init == "semi_orthogonal_glorot"), "Glorot requires nonzero variance")
    _require(options.get("output_init", "zero") in ("zero", "orthogonal", "xavier_uniform"), "invalid output_init")
    dropout = options.get("dropout", 0)
    _require(type(dropout) in (int, float) and 0 <= dropout < 1, "expected 0 <= dropout < 1")


def check_readout(options, width):
    _require(isinstance(options, dict), "readout must be a mapping")
    fields = options.get("fields")
    _require(
        isinstance(fields, list)
        and fields
        and all(_name(k) and k not in ("nh_loss", "l2_penalty") for k in fields)
        and len(set(fields)) == len(fields),
        "readout needs distinct output fields",
    )
    mode = options.get("mode")
    _require(mode in ("final", "per_block", "sum_taps"), "invalid readout mode")
    if "block_keep_prob" in options:
        keep = options["block_keep_prob"]
        _require(
            mode == "sum_taps" and type(keep) in (int, float) and 0 <= keep <= 1,
            "block_keep_prob requires sum_taps and a probability in [0, 1]",
        )
    kind = options.get("type")
    _require(kind in ("linear", "residual_mlp"), "invalid readout type")
    size = options.get("ensemble_size", 1)
    _require(type(size) is int and size >= 1, "ensemble_size must be positive")
    for key in ("bias", "nh_loss", "l2_penalty"):
        _require(type(options.get(key, False)) is bool, f"{key} must be boolean")
    _require(not options.get("nh_loss") or mode == "per_block", "nh_loss requires per_block")
    _require(
        not options.get("l2_penalty") or (mode == "per_block" and kind == "residual_mlp"),
        "l2_penalty requires a per_block residual_mlp",
    )
    extra = options.keys() - {"mode", "fields", "type", "ensemble_size", "nh_loss", "l2_penalty", "block_keep_prob"}
    if kind == "linear":
        _require(extra <= {"bias"}, "unexpected linear readout options")
    else:
        check_residual({k: options[k] for k in extra}, width, projection=True)


def residual(width, options, output=None, ensemble=1):
    learnable = options.get("learnable", False)
    init = options.get("init", "orthogonal")
    params = {}
    if "activation_params" in options:
        params = activation_params(options["activation_params"], width)
    elif options["activation"] not in ("silu", None):
        params = {"dim_feature": width if learnable else 1, "learnable": learnable}
    kwargs = dict(
        num_residual=options["depth"],
        activation_fn=options["activation"],
        activation_params=params,
        initial_weight1=init,
        initial_weight2="zero" if options.get("zero_last", True) else init,
        dropout_rate=options.get("dropout", 0.0),
    )
    if output is None:
        return ResidualStack(width, **kwargs)
    return ResidualMLP(
        width,
        output,
        **kwargs,
        initial_weight_out=options.get("output_init", "zero"),
        use_bias_out=options.get("bias", True),
        shallow_ensemble_size=ensemble,
    )


class ChannelScale(nn.Module):
    """Learn a shared scalar or one per channel, without mixing components."""

    def __init__(self, width, initial=1.0):
        super().__init__()
        shape = () if width is None else (width,)
        if isinstance(initial, dict):
            self.weight = nn.Parameter(nn.init.normal_(torch.empty(shape), std=initial["std"]))
        else:
            self.weight = nn.Parameter(torch.full(shape, float(initial)))

    def forward(self, x):
        return self.weight * x


def direct_readout(options, source, width, steps):
    fields = options["fields"]
    ensemble = options.get("ensemble_size", 1)

    def make_projection():
        if options["type"] == "residual_mlp":
            return residual(width, options, len(fields), ensemble)
        bias = options.get("bias", True)
        if ensemble > 1:
            return DenseLayer(width, len(fields), use_bias=bias, shallow_ensemble_size=ensemble)
        return nn.Linear(width, len(fields), bias=bias)

    if options["mode"] == "per_block":
        # Tied message blocks may still have a distinct prediction at each step.
        projections = {"readouts": [make_projection() for _ in range(steps)]}
    else:
        projections = {"readout": make_projection()}
    return ReadoutHead(
        **projections,
        mode=options["mode"],
        source=source,
        fields=fields,
        ensemble_size=ensemble,
        block_keep_prob=options.get("block_keep_prob", 1.0),
        nh_loss=options.get("nh_loss", False),
        l2_penalty=options.get("l2_penalty", False),
    )
