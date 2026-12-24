"""Probe one local switch at a time, with optional controls from trusted source trees.

Run as a module in Enerzyme, or as a standalone file with --source pointing to
a pinned upstream checkout. No network access or model downloads are needed.
The optional PiMA control uses the upstream torch_cluster radius graph.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


CAMP = "0a21e98da73de98969868ff3379efaf0b49aee46"
TENSORNET2 = "a3baa4d865d65893505523d4f954b3ef1845ae7e"
PIMA = "6ce79abfdf8747e674012822a0288966119bb8ff"
STEPS = (1e-3, 1e-5, 1e-7, 1e-9)


def _verified(path, digest, commit):
    source = path.read_text(encoding="utf-8").rstrip() + "\n"
    if hashlib.sha256(source.encode()).hexdigest() != digest:
        raise ValueError(f"Expected {path} at revision {commit}")
    return ast.parse(source)


def _load(node, scope):
    # Keep the inspected definitions intact, without importing unrelated training dependencies.
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<reference>", "exec"), scope)
    return scope[node.name]


def upstream_kernel(root, charges):
    from torch_cluster import radius_graph

    scope = dict(torch=torch, nn=torch.nn, radius_graph=radius_graph)
    if charges:
        path = root / "code/AI2BMD-PIMA_train/visnet/models"
        tree = _verified(path / "utils.py", "210a54e77d94b7ae2a7aa9dac4b2a7d126eefb42924621f20f2a9a575b09587e", PIMA)
        body = _verified(path / "visnet_block.py", "a2f1f9d291871cac3d1b34fcc9658dfa20fa91c62c762639d657de860eac7430", PIMA)
        # Only the unmasked induction branch, with the same graph for integration.
        call, = (n for n in ast.walk(body) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "radius_graph" and n.lineno == 190)
        settings = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg != "batch"}
        cutoff = settings["r"]
    else:
        path = root / "code/ViSNet-PIMA_test_on_Chig_and_MD22/visnet/models"
        tree = _verified(path / "utils.py", "84096aefcb7d50a813413c377ad914d0e4b208e87440373257fc33c3dc6086a5", PIMA)
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                if n.targets[0].id in ("IND_RADIUS", "IND_MAX_NEIGHBORS"):
                    scope[n.targets[0].id] = ast.literal_eval(n.value)
        cutoff = scope["IND_RADIUS"]
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    matrix = _load(classes["InteractionMatrix"], scope)(l=1)
    if charges:
        induction = _load(classes["IndMatrix"], scope)(l=1)

    def run(distance):
        pos = torch.tensor([[0., 0., 0.], [distance, 0., 0.]])
        batch = torch.zeros(2, dtype=torch.long)
        if charges:
            edges = radius_graph(pos, batch=batch, **settings)
            values = matrix(pos, edges)
            torch.testing.assert_close(values[:, -3:], induction(pos, edges))
        else:
            edges, values = matrix(pos, batch)
        if not edges.numel():
            return pos.new_zeros((3 + int(charges),) * 2)
        return values[edges[0] == 1].squeeze(0)

    return cutoff, run


def fields(source):
    for charges in (False, True):
        if source:
            cutoff, reference = upstream_kernel(source, charges)
            settings = [(cutoff, 0., reference)]
        else:
            from enerzyme.models.mp.nonlocal_.pima import multipole_kernel

            def native(cutoff, width):
                def run(distance):
                    return multipole_kernel(torch.tensor([[distance, 0., 0.]]), cutoff, charges, width)[0]
                return run

            settings = [(rc, width, native(rc, width)) for rc in (15., 30. if charges else 100.)
                        for width in (0., 1.)]
        for rc, width, kernel in settings:
            for h in STEPS:
                left, right = kernel(rc - h), kernel(rc + h)
                yield dict(charges=charges, radius=rc, width=width, h=h, left=left.tolist(),
                           right=right.tolist(), max_gap=(left - right).abs().max().item())


def balance(source):
    q = torch.tensor([[.1], [.3]])
    batch = torch.zeros(2, dtype=torch.long)
    target = torch.ones(2)
    if source:
        tree = _verified(source / "torchmdnet/models/tensornet2.py",
                         "9d1b44fa8107e8d93107c412d96953e3808a25bcefaf63151e7b8373b8b5a34d", TENSORNET2)
        owner, = (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ChargePredict")
        ops = {n.name: _load(n, dict(torch=torch, Tensor=torch.Tensor)) for n in owner.body
               if isinstance(n, ast.FunctionDef) and n.name in ("qeq", "mol_sum")}
        model = SimpleNamespace(static_shapes=False, dim_size=0)
        model.mol_sum = ops["mol_sum"].__get__(model)

        def evaluate(f, mode):
            return ops["qeq"](model, q, f, batch, target)

        choices = ("upstream",)
    else:
        from enerzyme.models.layers.electrostatics import CHARGE_BALANCE_MODES, neutral_charge_equilibration

        def evaluate(f, mode):
            return neutral_charge_equilibration(q, f.square(), target, batch, mode=mode)

        choices = CHARGE_BALANCE_MODES
    for mode in choices:
        for h in (0., 1e-9, 1e-7, 1e-5, 1e-4, 5e-4, 1e-3, .1, 1.):
            f = torch.tensor([[h], [0.]], requires_grad=True)
            value = evaluate(f, mode)
            grad, = torch.autograd.grad(value[0, 0], f)
            yield dict(mode=mode, h=h, charge=value.flatten().tolist(),
                       deficit=1. - value.sum().item(), dq0_df0=grad[0, 0].item())


def _geometry(r):
    return torch.tensor([[-1.2, .2, .1], [0., 0., 0.], [r, 0., 0.], [r + 1.3, .06, -.4]])


def upstream_camp(root, seed):
    path = root / "src/camp/model"
    _verified(path / "atomic_moment.py", "cec26371256600a96b26f82c20718e23eb520cfed2b27c2cf4b8468ac11a1765", CAMP)
    _verified(path / "camp.py", "8e49d5ab9e2cf667a438dd72a8e77b6c3d46d83c05773036cbf4f27a0f63c838", CAMP)
    sys.path.insert(0, str(root / "src"))
    from camp.model.camp import CAMP as Network

    if Path(sys.modules[Network.__module__].__file__).resolve() != (path / "camp.py").resolve():
        raise RuntimeError("An installed CAMP package is shadowing the requested checkout")
    torch.manual_seed(seed)
    model = Network(2, max_u=32, max_v=2, num_average_neigh=4., num_layers=3, r_cut=5.).double().eval()

    def run(r):
        x = _geometry(r).requires_grad_(True)
        i, j = torch.where((torch.cdist(x, x) < 5.) & ~torch.eye(4, dtype=torch.bool))
        e = model(x[j] - x[i], torch.stack([i, j]), torch.tensor([0, 1, 0, 1]), torch.tensor([4]))
        f = -torch.autograd.grad(e.sum(), x)[0]
        return e.item(), f.detach()

    return run


def native_model(name, seed, backend, width, charges, cutoff, state=None):
    import numpy as np
    from enerzyme.diagnostics.harness import build, forward, make_batch
    from enerzyme.models.presets import default_params

    params, layers = default_params(name)
    params["block_backend"] = backend
    if name == "camp":
        radial = next(layer for layer in layers if layer["name"] == "CAMPRadial")
        radial["params"] = dict(switch_width=width)
    else:
        params["cutoff_lr"] = cutoff
        core = next(layer for layer in layers if layer["name"] == "Core")
        core["params"].update(pima_switch_width=width, pima_charge_charge=charges)
    torch.manual_seed(seed)
    model = build(name, layers, params).double().eval()
    if state is not None:
        model.load_state_dict(state, strict=True)

    def run(r):
        frame = dict(Ra=_geometry(r).numpy(), Za=np.array([1, 8, 1, 8]), Q=0., S=0., N=4)
        result = forward(model, make_batch([frame]), torch.float64)
        return result["E"].item(), result["Fa"].detach()

    return run, model.state_dict()


def _difference(a, b):
    return dict(E=abs(a[0] - b[0]), Fa=(a[1] - b[1]).norm().item())


def boundary(name, source, seed, backend):
    settings = ((5., False),) if name == "camp" else ((15., False), (15., True), (100., False), (30., True))
    for rc, charges in settings:
        if source:
            models = [(0., upstream_camp(source, seed))]
        else:
            hard, state = native_model(name, seed, backend, 0., charges, rc)
            smooth, _ = native_model(name, seed, backend, 1., charges, rc, state)
            models = [(0., hard), (1., smooth)]
        for width, run in models:
            info = dict(model=name, seed=seed, radius=rc, charges=charges, width=width,
                        backend="upstream" if source else backend)
            for h in STEPS:
                left, right = run(rc - h), run(rc + h)
                yield dict(info, h=h, E_left=left[0], E_right=right[0], **_difference(left, right))
            if width:
                for h in (.01, .25, .5, 1., 1.25):
                    yield dict(info, inside=h, drift=_difference(run(rc - h), hard(rc - h)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("camp", "charge", "field", "visnet_pima"))
    parser.add_argument("--source", type=Path, help="trusted CAMP, TorchMD-Net or AI2BMD checkout")
    parser.add_argument("--backend", choices=("native", "recipe"), default="native")
    parser.add_argument("--seed", type=int, default=105)
    args = parser.parse_args()
    if args.source and (args.case == "visnet_pima" or args.backend != "native"):
        parser.error("Use --source with camp, charge or field and no recipe backend")
    torch.set_default_dtype(torch.float64)
    if args.case == "charge":
        rows = balance(args.source)
    elif args.case == "field":
        rows = fields(args.source)
    else:
        rows = boundary(args.case, args.source, args.seed, args.backend)
    for row in rows:
        print(json.dumps(dict(case=args.case, upstream=bool(args.source), **row), allow_nan=False))


if __name__ == "__main__":
    main()
