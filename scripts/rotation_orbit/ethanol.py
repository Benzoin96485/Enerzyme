"""Fixed-budget rMD17 development checkpoint for the rotation and backend audits."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from enerzyme.diagnostics.harness import build, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_equiformer_v3.yaml"
RECIPES = {"v3": CONFIG, "v2": CONFIG.with_name("recipe_equiformer_v2.yaml")}
SEED = 105
WIDTH = 16
TRAIN = 250
VALIDATION = 50
BATCH = 4
STEPS = 1000
ENERGY_WEIGHT = .05
SOURCE = {
    "rmd17_ethanol.npz": "0824d78c687b8ede25f7162c54c5c6434cfe37f9f859ee8f223c60379d7d5cf9",
    "index_train_01.csv": "67f2c51e7c00bbc1f9fc5ba90863e5d526e6bca0d885bb68f9a1df4a5b7825cb",
    "index_test_01.csv": "65bfd73039f32a73586b84d799b96cea4fb4809a642611a7e8e8d94b9a5982f8",
}


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def partition(pool, test):
    """Hold out the last 50 of a seeded permutation of the *training* pool."""
    for index in (pool, test):
        if (index.shape != (1000,) or index.dtype.kind not in "iu" or len(np.unique(index)) != len(index)
                or index.min() < 0 or index.max() >= 100000):
            raise ValueError("Invalid rMD17 ethanol split.")
    if np.intersect1d(pool, test).size:
        raise ValueError("Training and test indices overlap.")
    order = np.random.default_rng(SEED).permutation(pool)
    return order[:TRAIN], order[-VALIDATION:]


def prepare(root, output):
    path = root / "npz_data" / "rmd17_ethanol.npz"
    split = root / "splits"
    training = split / "index_train_01.csv"
    testing = split / "index_test_01.csv"
    source = {f.name: digest(f) for f in (path, training, testing)}
    if source != SOURCE:
        raise ValueError("Expected the published rMD17 ethanol data and split 01.")
    train, validation = partition(*(np.loadtxt(f, dtype=np.int64, delimiter=",") for f in (training, testing)))
    selected = np.concatenate([train, validation])
    with np.load(path, allow_pickle=False) as archive:
        data = {k: torch.from_numpy(archive[k][selected]) for k in ("coords", "energies", "forces", "old_indices")}
        data["z"] = torch.from_numpy(archive["nuclear_charges"]).long()
    data["energies"] = data["energies"].double().reshape(-1)
    if (data["coords"].shape != (len(selected), 9, 3) or data["forces"].shape != data["coords"].shape
            or data["energies"].shape != (len(selected),)
            or not torch.equal(data["z"].sort().values, torch.tensor([1]*6 + [6, 6, 8]))
            or any(not t.isfinite().all() for t in data.values())):
        raise ValueError("Invalid ethanol samples.")
    data["ids"] = torch.from_numpy(selected)
    data["source"] = source
    data["mean"] = data["energies"][:TRAIN].mean().item()
    data["scale"] = data["forces"][:TRAIN].double().square().mean().sqrt().item()
    if not data["scale"] > 0:
        raise ValueError("Expected nonzero training forces.")
    torch.save(data, output)
    return dict(source=data["source"], train=train.tolist(), validation=validation.tolist(),
                old_indices=data["old_indices"].tolist(), mean=data["mean"], scale=data["scale"])


def recipe(optimize=True, *, family="v3", config=None):
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("The control initializes in FP32 before promotion.")
    layers, params = recipe_pipeline(config or RECIPES[family])
    params.update(dim_embedding=WIDTH, optimize=optimize)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return build("recipe", layers, params).double().eval()


def batch(data, ids, device="cpu", dtype=torch.double):
    """Use all directed non-self pairs. Every selected pair must be inside the cutoff."""
    k, n = len(ids), len(data["z"])
    x = data["coords"][ids].double()
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    distances = (x[:, i] - x[:, j]).norm(dim=-1)
    if not ((distances > 0) & (distances < 5.)).all():
        raise ValueError("Expected a strictly interior ethanol graph.")
    offsets = torch.arange(k)[:, None]*n
    i, j = ((v + offsets).reshape(-1).to(device) for v in (i, j))
    inputs = dict(Ra=x.reshape(-1, 3).to(device, dtype), Za=data["z"].repeat(k).to(device),
                  idx_i=i, idx_j=j, batch_seg=torch.arange(k, device=device).repeat_interleave(n),
                  offsets=torch.zeros(len(i), 3, dtype=dtype, device=device), N=[n]*k)
    targets = dict(E=(data["energies"][ids].double() - data["mean"]) / data["scale"],
                   Fa=data["forces"][ids].double().reshape(-1, 3) / data["scale"])
    return inputs, {name: t.to(device, dtype) for name, t in targets.items()}


def forward(model, inputs):
    return model(dict(inputs, Ra=inputs["Ra"].detach().clone().requires_grad_()))


def losses(out, labels):
    return ((out["E"].reshape_as(labels["E"]) - labels["E"]).square().mean(),
            (out["Fa"] - labels["Fa"]).square().mean())


def validate(model, data):
    model.eval()
    errors = {"E": [], "Fa": []}
    for ids in torch.arange(TRAIN, TRAIN + VALIDATION).split(BATCH):
        inputs, labels = batch(data, ids)
        out = forward(model, inputs)
        for key in errors:
            errors[key].append((out[key].detach().reshape_as(labels[key]) - labels[key]).abs().flatten())
    return {k: torch.cat(v).mean().item() * data["scale"] for k, v in errors.items()}


def train(path, output, *, family="v3", config=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = recipe(family=family, config=config)
    initial = validate(model, data)
    print(json.dumps(dict(step=0, validation_mae=initial)), flush=True)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.0001)
    generator = torch.Generator().manual_seed(SEED + 1)
    start = time.perf_counter()
    for step in range(1, STEPS+1):
        ids = torch.randperm(TRAIN, generator=generator)[:BATCH]
        inputs, labels = batch(data, ids)
        optimizer.zero_grad(set_to_none=True)
        energy, force = losses(forward(model, inputs), labels)
        loss = force + ENERGY_WEIGHT * energy
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 100 == 0 or step == 1:
            print(json.dumps(dict(step=step, batch_loss=loss.item(), seconds=time.perf_counter()-start)), flush=True)
    seconds = time.perf_counter() - start
    final = validate(model, data)
    report = dict(seed=SEED, channels=WIDTH, steps=STEPS, batch=BATCH, samples=TRAIN, validation=VALIDATION,
                  family=family, config=digest(config or RECIPES[family]), data=digest(path),
                  source=data["source"], torch=str(torch.__version__),
                  params=sum(p.numel() for p in model.parameters()), seconds=seconds, initial_mae=initial,
                  validation_mae=final, mean=data["mean"], scale=data["scale"])
    torch.save(dict(metadata=report, state=model.state_dict()), output)
    return dict(checkpoint=digest(output), **report)


def load(path, checkpoint, *, family="v3", config=None):
    pack = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = pack["metadata"]
    if (meta["data"] != digest(path) or meta["config"] != digest(config or RECIPES[family]) or meta["channels"] != WIDTH
            or meta["source"] != SOURCE or meta.get("family", "v3") != family):
        raise ValueError("Checkpoint and input or recipe mismatch.")
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = recipe(family=family, config=config)
    model.load_state_dict(pack["state"], strict=True)
    return data, model


def export(path, checkpoint, output, *, family="v3", config=None):
    """Make the trained example usable with the ordinary Enerzyme commands."""
    from tempfile import TemporaryDirectory

    import yaml

    from enerzyme.certification import load_model
    from enerzyme.certification.inputs import model_digest
    from enerzyme.models.mp.recipe.ir import load_model_document

    config = config or RECIPES[family]
    data, source = load(path, checkpoint, family=family, config=config)
    document, entry = load_model_document(config)
    entry["build_params"].update(dim_embedding=WIDTH, optimize=True)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as staging:
        folder = Path(staging) / "audit"
        folder.mkdir()
        model = folder / "model.yaml"
        model.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf8")
        tensors = model_digest(source)
        if model_digest(load_model(model, checkpoint=checkpoint)) != tensors:
            raise ValueError("The exported model changed the weights or evaluation tables.")
        frames = folder / "validation.jsonl"
        with frames.open("x", encoding="utf8") as file:
            for i in range(TRAIN, TRAIN + VALIDATION):
                x, _ = batch(data, [i])
                # The public molecular graph builder uses this same ordered
                # complete graph with zero offsets for each molecule.
                values = {k: x[k].tolist() for k in ("Za", "Ra")}
                print(json.dumps(values, allow_nan=False), file=file)
        # Keep label-free validation graphs for certify. assess also reads
        # the original total energies and Cartesian forces in physical units.
        labels = folder / "validation.npz"
        part = slice(TRAIN, TRAIN + VALIDATION)
        np.savez(labels, R=data["coords"][part].numpy(), z=data["z"].numpy(),
                 E=data["energies"][part].numpy(), F=data["forces"][part].numpy())
        info = dict(family=family, checkpoint=digest(checkpoint), tensors=tensors, data=digest(path),
                    config=digest(model), validation=digest(frames), labels=digest(labels), ids=data["ids"][part].tolist(),
                    mean=data["mean"], scale=data["scale"], units=["kcal/mol", "kcal/mol/Å"])
        (folder / "metadata.json").write_text(json.dumps(info, allow_nan=False, indent=2)+"\n", encoding="utf8")
        folder.rename(output)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "export"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new directory for export, file for prepare or train")
    parser.add_argument("--checkpoint", type=Path, help="trained weights, required for export")
    parser.add_argument("--recipe", choices=RECIPES, help="two-block V2 or V3 control (default v3)")
    parser.add_argument("--config", type=Path, help="exact recipe YAML used to train a versioned control")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if (args.command == "export") != (args.checkpoint is not None):
        parser.error("Use --checkpoint with export only. Export requires a checkpoint.")
    if args.command == "export":
        result = export(args.source, args.checkpoint, args.output, family=args.recipe or "v3", config=args.config)
    elif args.command == "prepare":
        if args.recipe or args.config:
            parser.error("Use the same prepared data for both recipes. Select --recipe when training.")
        result = prepare(args.source, args.output)
    else:
        result = train(args.source, args.output, family=args.recipe or "v3", config=args.config)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
