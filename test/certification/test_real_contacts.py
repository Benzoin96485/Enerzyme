"""Small CPU controls for the trajectory audits. No checkpoints are required."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list

from scripts.audits.contacts.audit_aspirin_contacts import balance, scan
from scripts.audits.contacts.audit_real_contacts import Pairs, epsilon_effect, probe
from scripts.audits.contacts.audit_topology_limits import equflash_model, survivor
from scripts.audits.contacts.uno_crystal_models import release, resolved_product


def test_lattice_images_and_skin():
    atoms = Atoms("LiF", positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], cell=[2.0, 2.0, 2.0], pbc=True)
    pairs = Pairs(atoms, cutoff=2.2, skin=1.0)
    ids = pairs.active(atoms.positions)
    edges, offsets = pairs.directed(ids)
    i, j, s = neighbor_list("ijS", atoms, 2.2)
    expected = sorted(zip(i, j, map(tuple, s @ atoms.cell.array)))
    actual = sorted(zip(edges[1], edges[0], map(tuple, offsets)))
    assert actual == expected and len(actual) == len(set(actual)) == 28
    assert len(list(pairs.events([atoms.positions, atoms.positions]))) == 0
    with pytest.raises(ValueError, match="skin"):
        pairs.active(atoms.positions + 0.51)


def test_cross_twice_and_recover_jump():
    frames = np.array([[[0.0, 0.0, 0.0], [x, 0.6, 0.0]] for x in (-1.0, 1.0)])
    system = SimpleNamespace(pairs=Pairs(Atoms("HH", positions=frames[0]), cutoff=1.0))

    def evaluate(_, x):
        r2 = (x**2).sum(axis=(1, 2))
        return r2 + 3 * (r2 < 1.0), -2 * x

    events = scan(system, frames, evaluator=evaluate)
    assert [e["alpha"] for e in events] == pytest.approx([0.1, 0.9])
    assert [e["leaving"] for e in events] == [False, True]
    assert [e["probes"][-1]["jump"] for e in events] == pytest.approx([3.0, -3.0])
    d = balance(dict(U=np.array([10.0, 10.0]), K=np.zeros(2)), events)
    assert d["rms_residual"] == pytest.approx(0, abs=1e-12)


def test_exact_boundary_and_tangent():
    frames = np.array([[[0.0, 0.0, 0.0], [x, 0.0, 0.0]] for x in (1.2, 1.0, 0.9, 1.0, 1.2)])
    pairs = Pairs(Atoms("HH", positions=frames[0]), cutoff=1.0)
    events = list(pairs.events(frames))
    assert [(e["step"], e["alpha"], e["leaving"]) for e in events] == [(2, 0.0, False), (3, 1.0, True)]
    frames = np.array([[[0.0, 0.0, 0.0], [x, 1.0, 0.0]] for x in (-1.0, 1.0)])
    assert not list(pairs.events(frames))


def test_ignore_nonisolated_samples():
    frames = np.array([[[0.0, 0.0, 0.0], [x, 0.0, 0.0], [-x, 0.0, 0.0]] for x in (0.8, 1.2)])
    system = SimpleNamespace(pairs=Pairs(Atoms("HHH", positions=frames[0]), cutoff=1.0))
    events = scan(system, frames)
    assert len(events) == 2 and not any(p["isolated"] for r in events for p in r["probes"])
    assert balance(dict(U=np.zeros(2), K=np.zeros(2)), events) is None


def test_frozen_coordinates_change_only_reciprocal_pair():
    frames = np.array([[[0.0, 0.0, 0.0], [x, 0.0, 0.0]] for x in (0.9, 1.1)])

    def evaluate(x, ids, *, trace=False):
        return len(ids) * 3 + (x**2).sum(), -2 * x, None

    system = SimpleNamespace(pairs=Pairs(Atoms("HH", positions=frames[0]), cutoff=1.0), evaluate=evaluate)
    row = probe(system, frames, next(system.pairs.events(frames)))
    assert row["delta_E"] == 3.0 and row["max_dF"] == 0.0
    assert [p["eps"] for p in row["probes"]] == [1e-2, 1e-3]
    assert all(p["work_residual"] == pytest.approx(3.0) for p in row["probes"])


def test_crystal_displacement_rejects_short_excursion_inside_probe():
    # Pair 2-3 enters and leaves strictly inside both probes of the 0-1 exit.
    frames = np.array([[[0., 0., 0.], [.9 + .2*t, 0., 0.], [10., 0., 0.],
                        [10. + .5*(t - .5), 1. - 1e-8, 0.]] for t in (0., 1.)])
    pairs = Pairs(Atoms("H4", positions=frames[0]), cutoff=1.)
    event = next(e for e in pairs.events(frames) if e["i"] == 0)

    def evaluate(x, ids, *, trace=False):
        assert trace  # Only the same-position topology check is valid.
        return len(ids), np.zeros_like(x), None

    row = probe(SimpleNamespace(pairs=pairs, evaluate=evaluate), frames, event)
    assert row["delta_E"] == 1. and row["max_dF"] == 0.
    assert row["probes"] == [dict(eps=h, isolated=False) for h in (1e-2, 1e-3)]


@pytest.mark.parametrize("gap", [0.0, 1.0, 40.0, 1000.0])
def test_softmax_advantage_and_surviving_row(gap):
    logits = np.array([0.0, gap])[:, None, None]
    windows = np.array([1.0, 0.0])
    row = epsilon_effect(logits, windows, 1)
    assert (row["winners"], row["heads"]) == (int(gap > 0), 1)
    assert 0 <= row["max_delta_weight"] <= 1
    if gap < 1000:
        assert row["max_delta_weight"] == pytest.approx(survivor(0.0, gap, 1e-16), abs=4e-16)
    else:
        assert row["max_delta_weight"] == 1
    assert epsilon_effect(logits, windows, 1, eps=0.0)["max_delta_weight"] == 0


def test_weighted_attention_multiple_survivors():
    from enerzyme.models.mp.ops.attention import attention_weights

    logits = np.array([[0.0, 2.0], [1.0, 0.0], [40.0, -2.0]])
    w = np.array([0.4, 0.6, 0.0])

    def post(n):
        return attention_weights(
            torch.tensor(logits[:n]),
            torch.zeros(n, dtype=torch.long),
            1,
            normalization="graph_softmax",
            cutoff=torch.tensor(w[:n, None]),
            eps=1e-16,
        )

    row = epsilon_effect(logits, w, 2)
    assert row["max_delta_weight"] == pytest.approx((post(2) - post(3)[:2]).abs().max().item())
    with pytest.raises(ValueError, match="last-neighbor"):
        epsilon_effect(logits[:1], w[:1], 0)


def test_distinct_channelwise_couplings_and_order():
    from e3nn import o3

    state = o3.Irreps("2x0e+2x1o")
    sh = o3.Irreps("0e+1o")
    conv = resolved_product(state, sh, state)
    assert [(i.i_in1, i.i_in2, i.i_out) for i in conv.instructions] == [
        (0, 0, 0),
        (1, 1, 1),
        (0, 1, 2),
        (1, 0, 3),
    ]
    assert conv.weight_numel == 8
    gate = resolved_product(state[1:], state, state, gate=True)
    assert [(i.i_in1, i.i_in2, i.i_out) for i in gate.instructions] == [(0, 0, 1), (0, 1, 0)]
    assert gate.weight_numel == 4


def test_unexpected_checkpoint_rejected_before_loading(tmp_path):
    path = tmp_path / "not-a-checkpoint.pt"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        release(path, "flash")


def test_training_and_replay_share_guarded_recipe():
    from enerzyme.models.mp.recipe import explain_continuity

    reference = equflash_model(optimize=False)
    net = equflash_model(optimize=True)
    net.load_state_dict(reference.state_dict(), strict=True)
    assert net.recipe_plan["optimize"] and not reference.recipe_plan["optimize"]
    assert explain_continuity(net) == explain_continuity(reference)
    assert explain_continuity(net)["status"] == "guarded"


def test_propagation_and_report_use_saved_start(tmp_path):
    from scripts.audits.contacts.audit_aspirin_contacts import propagate
    from scripts.audits.contacts.report_real_contacts import molecules

    atoms = Atoms("HH", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    system = SimpleNamespace(
        z=atoms.numbers,
        mean=1.0,
        mass=atoms.get_masses()[:, None],
        pairs=Pairs(atoms),
        r=np.stack([atoms.positions] * 2),
        evaluate=lambda r, dtype: (0.0, np.zeros_like(r), 2),
    )
    propagate(system, "equflashv2", tmp_path, 1, start=1, seed=2027)
    rows = list(molecules(tmp_path))
    assert len(rows) == 2
    for row in rows:
        assert (row["frame"], row["velocity_seed"], row["events"]) == (1, 2027, 0)
        assert row["rms_delta_kcal_mol"] == 0 and row["max_jump_kcal_mol"] is None


def test_aspirin_only_does_not_request_other_data(tmp_path, monkeypatch):
    from scripts.audits.contacts import contact_md

    def mock(path, url, digest):
        assert url.endswith("md17_aspirin.npz")
        out = path
        a = np.zeros((6000, 1, 3))
        np.savez(out, R=a, F=a, E=a[:, 0, 0], z=[1])
        return out

    monkeypatch.setattr(contact_md, "checked", mock)
    contact_md.prepare(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["aspirin.npz"]
