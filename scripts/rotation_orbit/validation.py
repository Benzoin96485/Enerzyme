"""Compare stored V3 grids on all validation frames, holding learned weights fixed."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from enerzyme.certification._witness import rotations
from enerzyme.models.mp.calibration import _copy_model
from enerzyme.models.mp.precision_tables import _grids
from enerzyme.models.mp.recipe import analyze_roundoff, measure_force_response

from .backend import environment
from .ethanol import BATCH, TRAIN, VALIDATION, batch, digest, forward, load


def tables(model, precise):
    """Switch only known S² tables, respecting each operator's own grid specification."""
    grids = [row for row in _grids(model) if row[0] == "spherical"]
    if not grids:
        raise ValueError("No supported S² tables. Omit --table to use the stored constants.")
    for _, name, key, current, old, new in grids:
        if not (torch.equal(current, old.double()) or torch.equal(current, new)):
            raise ValueError(f"Unrecognized coefficients at {name}.{key}. Use the stored constants.")
    with torch.no_grad():
        for _, _, _, current, old, new in grids:
            current.copy_(new if precise else old)


def predictions(model, inputs, scale, q=None, *, autocast=False):
    # Rotate before quantizing the coordinates. Compare outputs in FP64,
    # including the force pullback, regardless of the execution format.
    if q is not None:
        inputs = dict(inputs, Ra=inputs["Ra"] @ q, offsets=inputs["offsets"] @ q)
    param = next(model.parameters())
    prepared = {k: (v.to(param) if v.is_floating_point() else v.to(param.device)) if torch.is_tensor(v) else v
                for k, v in inputs.items()}
    with torch.autocast("cuda", dtype=torch.float16) if autocast else nullcontext():
        out = forward(model, prepared)
    f = out["Fa"].detach().cpu().double()
    if q is not None:
        f = f @ q.T
    return out["E"].detach().cpu().double().reshape(-1)*scale, f.reshape(len(inputs["N"]), -1, 3)*scale


def validation_rows(data, model, count, *, device=torch.device("cpu"), dtype=torch.double,
                    autocast=False, size=BATCH):
    if count <= 0 or not 1 <= size <= VALIDATION:
        raise ValueError("Expected a positive number of rotations and a valid batch size.")
    if autocast and (device.type != "cuda" or dtype != torch.float32):
        raise ValueError("Use CUDA and FP32 weights for FP16 autocast.")
    info = environment(device)
    qs = list(rotations(count))
    scale = data["scale"]
    # Rebuild only once, while the source is still in CPU double precision.
    # The stored arm must keep the exact coefficients read from the checkpoint.
    pair = (model, _copy_model(model))
    tables(pair[1], True)
    for net in pair:
        net.to(device, dtype).eval()
    for ids in torch.arange(TRAIN, TRAIN + VALIDATION).split(size):
        inputs, labels = batch(data, ids)
        rows = [dict(index=int(data["ids"][i]), original_index=int(data["old_indices"][i]), rotations=count,
                     environment=info, batch=len(ids), dtype=str(dtype), forward_autocast="float16" if autocast else None)
                for i in ids]
        for precise, net in enumerate(pair):
            start = time.perf_counter()
            e, f = predictions(net, inputs, scale, autocast=autocast)
            witnesses = [predictions(net, inputs, scale, q, autocast=autocast) for q in qs]
            elapsed = time.perf_counter()-start
            energy_delta = torch.stack([(rot_e - e).abs() for rot_e, _ in witnesses]).amax(0)
            force_delta = torch.stack([(rot_f - f).flatten(1).norm(dim=1) for _, rot_f in witnesses]).amax(0)
            energy_error = (e - scale * labels["E"]).abs()
            force_error = (f - scale * labels["Fa"].view_as(f)).abs().flatten(1).mean(1)
            if not precise:
                stored_e, stored_f = e, f
            for i, row in enumerate(rows):
                row["fp64" if precise else "stored"] = dict(
                    E_abs=float(energy_error[i]), Fa_mae=float(force_error[i]), nominal_E=float(e[i]),
                    nominal_Fa_norm=float(f[i].norm()), max_E_rotation=float(energy_delta[i]),
                    max_Fa_rotation=float(force_delta[i]), average_ms=1000*elapsed/(len(ids)*(count+1)))
                if precise:
                    row.update(E_change=float(abs(stored_e[i] - e[i])),
                               Fa_change=float((stored_f[i] - f[i]).norm()))
        yield from rows


def local_response(data, model, index):
    inputs, _ = batch(data, [TRAIN + index])
    result = measure_force_response(model, inputs)
    return dict(index=int(data["ids"][TRAIN+index]), scale=data["scale"], normalized=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=("grids", "response", "roundoff"), default="grids")
    parser.add_argument("--rotations", type=int, default=16)
    parser.add_argument("--validation", type=int, default=0)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--size", type=int, default=BATCH)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--autocast", action="store_true", help="Grid sweep with FP16 CUDA autocast.")
    parser.add_argument("--elementary-units", type=int, help="Also test a conditional rounding model.")
    args = parser.parse_args()
    if not 0 <= args.validation < VALIDATION:
        parser.error("Expected a validation offset in [0, 50).")
    if args.mode != "grids" and (args.device != "cpu" or args.autocast or args.size != BATCH):
        parser.error("The fixed-branch diagnostics operate on one CPU input without autocast.")
    if args.mode == "response" and args.dtype != "float64":
        parser.error("Run the fixed-branch response control in FP64.")
    if args.mode != "roundoff" and args.elementary_units is not None:
        parser.error("The elementary function budget applies to roundoff analysis.")
    torch.set_num_threads(1)
    data, model = load(args.data, args.checkpoint)
    if args.mode == "grids":
        rows = validation_rows(data, model, args.rotations, device=torch.device(args.device),
                               dtype=getattr(torch, args.dtype), autocast=args.autocast, size=args.size)
    elif args.mode == "response":
        rows = [local_response(data, model, args.validation)]
    else:
        dtype = getattr(torch, args.dtype)
        i = TRAIN + args.validation
        inputs, _ = batch(data, [i], dtype=dtype)
        stats = analyze_roundoff(model.to(dtype), inputs, bits=320, split_vjp=True,
                                 elementary_units=args.elementary_units)
        rows = [dict(index=int(data["ids"][i]), scale=data["scale"], normalized=stats)]
    checkpoint = digest(args.checkpoint)
    for row in rows:
        print(json.dumps(dict(checkpoint=checkpoint, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
