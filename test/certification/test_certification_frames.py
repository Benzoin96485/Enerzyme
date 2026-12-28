"""Streaming, joint tests and safe recovery of long offline frame runs."""

import json
import sys

import pytest
import torch

from enerzyme import certify, certify_frames
from enerzyme.certification import load_model

WATER = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [.94, .05, 0.], [-.2, .97, .03]])
PAIR = dict(Za=[1, 1], Ra=[[0., 0., 0.], [.76, .04, 0.]])
SETTINGS = dict(method="sampled", pairs=1, init_seed=105, dtype=torch.double)


def test_fixed_graph_files_separate_labels_but_do_not_relax_python_inputs(tmp_path):
    import numpy as np

    from enerzyme.certification.frames import frames
    from enerzyme.certification.inputs import molecular_graph

    sample = dict(PAIR, E=1., Fa=[[1., 0., 0.], [-1., 0., 0.]])
    path = tmp_path / "poses.jsonl"
    path.write_text(json.dumps(sample) + "\n")
    array = path.with_suffix(".npz")
    np.savez(array, z=PAIR["Za"], R=[PAIR["Ra"]], E=[[1.]], F=[sample["Fa"]])
    model = load_model("schnet", init_seed=105, dtype=torch.double)
    expected = certify(model, PAIR, method="sampled", pairs=1)
    for dataset in (path, array):
        report, = certify_frames(model, dataset, method="sampled", pairs=1)
        assert report.metadata["graph_sha256"] == expected.metadata["graph_sha256"]
    with pytest.raises(ValueError, match="unsupported input"):
        list(certify_frames(model, [sample], method="sampled", pairs=1))
    for field, changed, match in (("E", [1., 2.], "E label"), ("Fa", [[1., 0., 0.]], "Fa label"),
                                  ("Fa", [[float("nan")]*3]*2, "finite"), ("Dij", [1., 1.], "unsupported input")):
        path.write_text(json.dumps({**sample, field: changed}))
        with pytest.raises(ValueError, match=match):
            molecular_graph(next(frames(path, [0], False))[1])
    np.savez(array, z=PAIR["Za"], R=[PAIR["Ra"]], cell=np.eye(3))
    with pytest.raises(ValueError, match="graph_radius"):
        next(frames(array, [0], False))


def test_one_build_reuse_and_report_recovery(tmp_path, monkeypatch):
    from enerzyme.certification import api, frames

    path = tmp_path / "trace.jsonl"
    model = load_model("schnet", init_seed=105)
    settings = dict(model=model, method="sampled", pairs=2, output=path)
    first, = certify_frames(dataset=[WATER], **settings)
    assert first.metadata["frame"] == 0
    digest = api.model_digest(model)
    assert first.metadata["tensors_sha256"] == digest
    prefix = path.read_bytes()
    calls = []
    evaluate = frames._evaluate

    def counted(model, data, *args, **options):
        calls.append(data)
        return evaluate(model, data, *args, **options)

    monkeypatch.setattr(frames, "_evaluate", counted)
    monkeypatch.setattr(api, "model_digest", lambda _: pytest.fail("metadata rehashed the checked model"))
    reports = list(certify_frames(dataset=iter([WATER, PAIR]), resume=True, **settings))
    assert calls == [PAIR] and first.to_json() == reports[0].to_json()
    assert reports[1].metadata["tensors_sha256"] == digest
    assert [r.metadata["frame"] for r in reports] == [0, 1]
    assert path.read_bytes().startswith(prefix)
    complete = path.read_bytes()
    again = list(certify_frames(dataset=[WATER, PAIR], resume=True, **settings))
    assert len(again) == 2 and calls == [PAIR]
    with pytest.raises(FileExistsError):
        list(certify_frames(dataset=[PAIR], **settings))
    for change in ({"dataset": [PAIR]}, {"dataset": [WATER]}, {"pairs": 3},
                   {"model": load_model("schnet", init_seed=106)}):
        with pytest.raises(ValueError, match="match|more frames"):
            list(certify_frames(**{**settings, "dataset": [WATER, PAIR], "resume": True, **change}))
    assert path.read_bytes() == complete


def test_trace_cache_is_scoped_to_one_stream_and_checked_on_resume(tmp_path):
    path = tmp_path / "cache.jsonl"
    model = load_model("schnet", init_seed=105, dtype=torch.float32)
    settings = dict(method="trace", reuse_trace=True, output=path)
    first, = certify_frames(model, [PAIR], **settings)
    again, second, third = certify_frames(model, [PAIR]*3, resume=True, **settings)
    assert first.to_json() == again.to_json()
    assert second.evidence["reuse"]["action"] == "captured"
    assert third.evidence["reuse"]["action"] == "reused"
    with pytest.raises(ValueError, match="match"):
        list(certify_frames(model, [PAIR]*3, resume=True, method="trace", output=path))
    with pytest.raises(ValueError, match="reuse_trace"):
        list(certify_frames(model, [PAIR], reuse_trace=True, method="sampled"))


@pytest.mark.parametrize("reuse", [False, True])
def test_checkpoint_edits_between_frames_do_not_enter_an_earlier_run(tmp_path, reuse):
    path = tmp_path / "run.jsonl"
    model = load_model("schnet", init_seed=105, dtype=torch.float32)
    reports = certify_frames(model, [PAIR]*2, method="trace", output=path, reuse_trace=reuse)
    assert next(reports).metadata["frame"] == 0
    with torch.no_grad():
        next(model.parameters()).add_(1)
    with pytest.raises(ValueError, match="changed during"):
        next(reports)
    assert len(path.read_text().splitlines()) == 1


@pytest.mark.parametrize("resume", [False, True])
def test_journal_rechecks_the_model_after_graph_conversion(tmp_path, resume):
    model = load_model("schnet", init_seed=105)
    path = tmp_path / "frames.jsonl"
    settings = dict(method="sampled", pairs=1, output=path)
    if resume:
        list(certify_frames(model, [PAIR], **settings))

    class Edited(dict):
        def __getitem__(self, key):
            if key == "Ra":
                next(model.parameters()).detach().add_(1.)
            return super().__getitem__(key)

    prefix = path.read_bytes() if resume else b""
    with pytest.raises(ValueError, match="changed during"):
        list(certify_frames(model, [Edited(PAIR)], resume=resume, **settings))
    assert path.read_bytes() == prefix


def test_interrupted_run_and_incomplete_or_edited_record(tmp_path):
    path = tmp_path / "report.jsonl"

    def interrupted():
        yield WATER
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        list(certify_frames("schnet", interrupted(), output=path, **SETTINGS))
    initial = path.read_text()
    assert initial.endswith("\n") and len(initial.splitlines()) == 1
    for damaged in (initial[:-1], initial.replace('"status": "sampled"', '"status": "certified"'), "{}\n"):
        path.write_text(damaged)
        with pytest.raises(ValueError, match="Incomplete|checksum|intact"):
            list(certify_frames("schnet", [WATER], output=path, resume=True, **SETTINGS))
        assert path.read_text() == damaged


def test_options_checked_before_journal_creation_and_runtime_checked_on_resume(tmp_path, monkeypatch):
    from enerzyme.models.mp import precision_identity

    path = tmp_path / "trace.jsonl"
    with pytest.raises(ValueError, match="symmetry"):
        list(certify_frames("schnet", [PAIR], output=path, group="E(3)", **SETTINGS))
    assert not path.exists()
    report, = certify_frames("schnet", [PAIR], output=path, **SETTINGS)
    assert report.metadata["runtime"]["numpy"]
    monkeypatch.setattr(precision_identity, "_versions", lambda: dict(numpy="incompatible"))
    with pytest.raises(ValueError, match="runtime"):
        list(certify_frames("schnet", [PAIR], output=path, resume=True, **SETTINGS))


@pytest.mark.parametrize("metadata", [
    "spin=0", "spin=2.5", "spin=T", "spin=2 multiplicity=1", "Q=1", "S=1", "charge=0 Q=1",
])
def test_extxyz_rejects_ambiguous_electronic_state(tmp_path, metadata):
    from enerzyme.certification.frames import frames

    path = tmp_path / "trimer.extxyz"

    def read(info):
        path.write_text(f"2\n{info}\nH 0 0 0\nH 0.7 0 0\n")
        return next(frames(path, None, False))[1]

    state = read("charge=1 spin=3 multiplicity=3")
    assert (state["Q"], state["S"]) == (1, 2)
    with pytest.raises(ValueError, match="multiplicity"):
        read(metadata)


def test_extxyz_preserves_voigt_and_full_stress_on_each_frame(tmp_path):
    import numpy as np
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from enerzyme.certification.frames import frames

    path = tmp_path / "cells.extxyz"
    atoms = Atoms("H2", positions=PAIR["Ra"], cell=[16] * 3, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=2., stress=np.arange(6.))
    write(path, atoms)
    # Extended XYZ writes matrices in column-major order. Stress can be the only label.
    cell = 'Lattice="16 0 0 0 16 0 0 0 16"'
    with path.open("a") as stream:
        stream.write(f'2\n{cell} stress="1 4 7 2 5 8 3 6 9"\nH 0 0 0\nH 1 0 0\n')
        stream.write(f'2\n{cell}\nH 0 0 0\nH 1 0 0\n')
    first, second, third = (g for _, g in frames(path, None, True, with_labels=True, graph_radius=5., stress=True))
    assert first["E"] == 2.
    np.testing.assert_array_equal(first["stress"], [[0, 5, 4], [5, 1, 3], [4, 3, 2]])
    np.testing.assert_array_equal(second["stress"], np.arange(1, 10).reshape(3, 3))
    assert "stress" not in third


def test_frame_selection_is_streaming_and_follows_input_order():
    def stream():
        yield WATER
        yield PAIR
        yield WATER
        raise AssertionError("requested indices are already complete")

    reports = list(certify_frames("schnet", stream(), indices=[2, 0], **SETTINGS))
    assert [r.metadata["frame"] for r in reports] == [0, 2]
    assert all(r.metadata["dtypes"] == ["torch.float64"] for r in reports)
    for bad in ([], [1, 1], [-1], [3], [True], [.0]):
        with pytest.raises(ValueError):
            list(certify_frames("schnet", [WATER], indices=bad, **SETTINGS))
    for invalid in (dict(joint=True), dict(resume=True), dict(method="static")):
        with pytest.raises(ValueError):
            list(certify_frames("schnet", [WATER], **{**SETTINGS, **invalid}))


def test_one_probability_statement_across_the_selected_graphs(tmp_path):
    path = tmp_path / "joint.jsonl"
    opts = dict(method="risk", tolerance={"Fa": .1}, max_probability=.5, init_seed=105)
    one = certify("schnet", [WATER, PAIR], **opts)
    two, = certify_frames("schnet", [PAIR, WATER, PAIR], indices=[1, 2], joint=True, output=path, **opts)
    assert two.evidence == one.evidence
    assert two.metadata["frames"] == [1, 2]
    assert two.evidence["frames"] == 2 and two.evidence["pairs"] == 5
    assert [g["atoms"] for g in two.metadata["graphs"]] == [3, 2]
    assert json.loads(path.read_text())["status"] == "statistical_pass"
    with pytest.raises(ValueError, match="joint=True"):
        list(certify_frames("schnet", [WATER, PAIR], frame_sampling="uniform", **opts))
    with pytest.raises(ValueError, match="at least one graph"):
        certify("schnet", [], **opts)


def test_cli_risk_exit_and_resume(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    data = tmp_path / "data.json"
    data.write_text(json.dumps([PAIR, WATER]))
    output = tmp_path / "report.jsonl"
    args = ["enerzyme", "certify", "schnet", "--init-seed", "105", "--dataset", str(data)]

    def run(*options):
        monkeypatch.setattr(sys, "argv", [*args, *options])
        return main()

    test = ["--method", "risk", "--tolerance", "Fa=.1", "--require-statistical-pass",
            "--joint-frames", "--all-frames", "--json", "--max-probability", ".5"]
    assert run(*test) == 0
    assert json.loads(capsys.readouterr().out)["metadata"]["frames"] == [0, 1]
    assert run(*test, "--frame-sampling", "uniform") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["evidence"]["frame_pairs"] == 5 and "mean risk" in result["scope"]
    assert run(*test, "--pairs", "1") == 1
    sampled = ["--method", "sampled", "--pairs", "1", "--output", str(output)]
    capsys.readouterr()
    assert run(*sampled) == 0
    assert not capsys.readouterr().out
    assert run(*sampled, "--resume", "--all-frames", "--json") == 0
    assert capsys.readouterr().out == output.read_text()
    assert len(output.read_text().splitlines()) == 2
    for invalid in ([*test, "--require-pass"], [*test, "--resume"], [*sampled, "--joint-frames"],
                    [*sampled, "--require-statistical-pass"], [*test[:5], "--frame-sampling", "uniform"]):
        with pytest.raises(SystemExit, match="2"):
            run(*invalid)


def test_saved_trace_reports_locate_maxima_by_dataset_index(tmp_path, capsys):
    from enerzyme.certification import read_reports, summarize_reports
    from enerzyme.diagnostics.audit.reports import main

    path = tmp_path / "results.jsonl"
    results = list(certify_frames("schnet", [PAIR, PAIR, WATER, PAIR], method="trace", split_vjp=True,
                                  init_seed=105, dtype=torch.float32, indices=[1, 2, 3], output=path))
    assert [r.to_json() for r in read_reports(path)] == [r.to_json() for r in results]
    summary = summarize_reports(path)
    assert summary["statuses"] == {"estimated": {"count": 3, "first_frame": 1}}
    assert summary["records"] == 3 and summary["last_frame"] == 3
    for name in ("forward", "reverse"):
        gaps = [r.evidence["saved_forward"][name]["frobenius"] for r in results]
        peak = summary["maxima"][f"Fa.{name}.estimated"]
        assert peak == {"count": 3, "value": max(gaps), "frame": 1+gaps.index(max(gaps))}
    capsys.readouterr()
    main([str(path)])
    text = capsys.readouterr().out
    assert "Fa.estimated" in text and "present in 3/3" in text
    main([str(path), "--json"])
    assert json.loads(capsys.readouterr().out) == summary
    main([str(path), "--json", "--frame", "2"])
    assert json.loads(capsys.readouterr().out) == json.loads(results[1].to_json())
    limits = {"Fa": 0., "forward_Fa": 1., "reverse_Fa": 1.}
    args = [opt for k, v in limits.items() for opt in ("--error-budget", f"{k}={v}")]
    summary = summarize_reports(path, error_budget=limits)
    assert summary["error_budget"]["reverse_Fa"]["estimated"]["within"]["count"] == 3
    main([str(path), *args, "--json"])
    assert json.loads(capsys.readouterr().out) == summary
    main([str(path), *args, "--frame", "2", "--json"])
    result = json.loads(capsys.readouterr().out)
    assert result["report"] == json.loads(results[1].to_json())
    assert result["error_budget"] == results[1].compare_errors(limits)
    main([str(path), *args])
    text = capsys.readouterr().out
    assert "estimated  within  3/3" in text and "is empirical" in text
    for invalid in ("Fa=1.", "Fa2=0", "dispatch_Fa=1"):
        with pytest.raises(SystemExit, match="2"):
            main([str(path), *args, "--error-budget", invalid])
    with pytest.raises(SystemExit, match="2"):
        main([str(path), "--frame", "0"])


def test_saved_report_integrity_is_checked_through_the_last_line(tmp_path, capsys):
    from enerzyme.certification import read_reports, summarize_reports
    from enerzyme.diagnostics.audit.reports import main

    path = tmp_path / "results.jsonl"
    a, b = certify_frames("schnet", [PAIR, WATER], output=path, **SETTINGS)
    left, right = path.read_text().splitlines(keepends=True)
    assert summarize_reports(path)["maxima"]["rotation_Fa.sample_max"]["value"] == max(
        x.checks["rotation_Fa"]["max"] for x in (a, b))
    other = tmp_path / "different.jsonl"
    list(certify_frames("schnet", [PAIR, WATER], indices=[1], output=other, **dict(SETTINGS, pairs=2)))
    for text, reason in (("", "empty"), (left*2, "increasing"), (right+left, "increasing"),
                         (left+other.read_text(), "request"), (left+right[:-1], "Incomplete"),
                         (left+right.replace('"sampled"', '"certified"'), "checksum"),
                         (left + "{}\n", "intact"), ("[]\n", "intact")):
        path.write_text(text)
        with pytest.raises(ValueError, match=reason):
            list(read_reports(path))
        capsys.readouterr()
        with pytest.raises(SystemExit, match="2"):
            main([str(path), "--frame", "0"])
        assert capsys.readouterr().out == ""


def test_standalone_and_partial_summaries_keep_separate_scopes(tmp_path, capsys):
    from enerzyme.certification import CertificationReport, read_reports, summarize_reports
    from enerzyme.certification.journal import _digest
    from enerzyme.diagnostics.audit.reports import main

    path = tmp_path / "results.jsonl"
    standalone = certify("schnet", init_seed=105)
    path.write_text(standalone.to_json()+"\n")
    assert next(read_reports(path)).to_json() == standalone.to_json()
    assert summarize_reports(path)["checks"]["E"]["certified"]["count"] == 1
    path.write_text(path.read_text()*2)
    with pytest.raises(ValueError, match="one certification"):
        summarize_reports(path)

    def rows(method, items):
        with path.open("w") as out:
            for frame, (status, checks) in enumerate(items):
                row = CertificationReport(method, status, "scope", checks,
                                          metadata=dict(frame=frame, graph_sha256="a"*64, request_sha256="9"*64))
                row.metadata["record_sha256"] = _digest(row.to_dict())
                print(row.to_json(), file=out)
        return summarize_reports(path)

    rigorous = rows("rigorous", [
        ("unsupported", {}),
        ("undetermined", {"Fa": dict(status="undetermined", lower=.08, upper=.2)}),
        ("violated", {"Fa": dict(status="violated", lower=.12, upper=.14)}),
    ])
    assert rigorous["checks"]["Fa"]["violated"]["first_frame"] == 2
    assert rigorous["maxima"]["Fa.upper"] == dict(value=.2, frame=1, count=2)
    assert rigorous["maxima"]["Fa.lower"] == dict(value=.12, frame=2, count=2)
    original = path.read_bytes()
    rotation = summarize_reports(path, rotation_budget={"Fa": .14})
    outcomes = rotation["rotation_budget"]["Fa"]["orbit"]
    assert outcomes == {"certified": dict(count=1, first_frame=2),
                        "undetermined": dict(count=1, first_frame=1),
                        "unavailable": dict(count=1, first_frame=0)}
    assert rotation["checks"] == rigorous["checks"]
    main([str(path), "--rotation-budget", "Fa=.14", "--json"])
    assert json.loads(capsys.readouterr().out) == rotation
    main([str(path), "--frame", "2", "--rotation-budget", "Fa=.14"])
    text = capsys.readouterr().out
    assert "orbit  certified" in text and "rounding is excluded" in text
    main([str(path), "--frame", "2", "--rotation-budget", "Fa=.12", "--json"])
    result = json.loads(capsys.readouterr().out)
    assert result["rotation_budget"]["Fa"]["orbit"] == "undetermined"
    assert result["report"]["status"] == "violated"
    args = [str(path), "--rotation-budget", "Fa=.0625", "--change-budget", "Fa=.015625"]
    main([*args, "--json"])
    joint = json.loads(capsys.readouterr().out)
    assert joint == summarize_reports(path, rotation_budget={"Fa": .0625}, change_budget={"Fa": .015625})
    replacement = joint["rotation_budget"]["Fa"]["replacement"]
    assert replacement["statuses"] == dict(unavailable=dict(first_frame=0, count=1),
                                           undetermined=dict(first_frame=1, count=1),
                                           incompatible=dict(first_frame=2, count=1))
    assert replacement["maxima"] == dict(change_lower=dict(count=2, frame=2, value=(.12-.0625)/2),
                                         diameter_lower=dict(count=2, frame=2, value=.12-.03125))
    main(args)
    text = capsys.readouterr().out
    assert "replacement  incompatible  1/3  first at frame 2" in text
    assert "Required change if the diameter limit holds" in text
    main([*args, "--frame", "0"])
    assert "replacement  unavailable" in capsys.readouterr().out
    main([*args, "--frame", "2", "--json"])
    pair = json.loads(capsys.readouterr().out)["rotation_budget"]["Fa"]["replacement"]
    assert pair["status"] == "incompatible" and pair["change_lower"] == (.12-.0625)/2
    main([*args, "--frame", "2"])
    assert "replacement  incompatible" in capsys.readouterr().out
    assert path.read_bytes() == original
    with pytest.raises(SystemExit, match="2"):
        main([str(path), "--error-budget", "Fa=.12", "--rotation-budget", "Fa=.14"])
    with pytest.raises(ValueError, match="either"):
        summarize_reports(path, error_budget={"Fa": .12}, rotation_budget={"Fa": .14})
    with pytest.raises(ValueError, match="requires"):
        summarize_reports(path, change_budget={"Fa": .12})
    for flags in ([], ["--frame", "2"], ["--error-budget", "Fa=.1"], ["--rotation-budget", "E=.3"]):
        with pytest.raises(SystemExit, match="2"):
            main([str(path), "--change-budget", "Fa=.1", *flags])
    vjp = rows("vjp", [
        ("unknown", {"reverse_Fa": dict(observed=dict(resolved=False, frobenius=.01))}),
        ("conditional_on_saved_forward", {"reverse_Fa": dict(observed=dict(resolved=True, frobenius=.005),
                                                              conditional=dict(frobenius=.5))}),
    ])
    assert vjp["checks"]["reverse_Fa"]["unresolved_reference"]["first_frame"] == 0
    assert vjp["maxima"]["reverse_Fa.conditional"] == dict(value=.5, frame=1, count=1)
    assert vjp["maxima"]["reverse_Fa.observed_upper"] == dict(value=.01, frame=0, count=2)
    outcomes = summarize_reports(path, error_budget={"reverse_Fa": .005})["error_budget"]["reverse_Fa"]
    assert outcomes["observed"] == {"undetermined": dict(count=1, first_frame=0),
                                    "within": dict(count=1, first_frame=1)}
    assert outcomes["conditional_on_saved_forward"] == {"unavailable": dict(count=1, first_frame=0),
                                                        "undetermined": dict(count=1, first_frame=1)}
    with pytest.raises(ValueError, match="reverse_Fa"):
        summarize_reports(path, error_budget={"Fa": .005})


def test_missing_split_on_one_frame_keeps_total_and_preserves_denominator(tmp_path):
    from enerzyme.certification import CertificationReport, summarize_reports
    from enerzyme.certification.journal import _digest

    path = tmp_path / "partial.jsonl"
    with path.open("w") as out:
        for frame, saved in enumerate((
            dict(status="unknown", reason="No verified seed."),
            dict(forward=dict(frobenius=.001), reverse=dict(frobenius=.003)),
        )):
            report = CertificationReport(
                "roundoff", "observed", "one pose",
                {"Fa": dict(observed=dict(frobenius=.004, resolved=True))},
                {"saved_forward": saved},
                metadata=dict(frame=frame, graph_sha256="a"*64, request_sha256="9"*64),
            )
            report.metadata["record_sha256"] = _digest(report.to_dict())
            print(report.to_json(), file=out)
    result = summarize_reports(path, error_budget=dict(Fa=.005, forward_Fa=.005, reverse_Fa=.005))
    budget = result["error_budget"]
    assert budget["Fa"]["observed"] == {"within": dict(count=2, first_frame=0)}
    for field in ("forward_Fa", "reverse_Fa"):
        assert budget[field]["observed"] == {"unavailable": dict(count=1, first_frame=0),
                                             "within": dict(count=1, first_frame=1)}
    assert budget["reverse_Fa"]["conditional_on_saved_forward"] == {
        "unavailable": dict(count=2, first_frame=0)}
    assert result["maxima"]["Fa.reverse.observed_upper"]["count"] == 1


def test_saved_rotation_budgets_preserve_exact_boundaries_and_reject_statistical_reuse():
    from math import nextafter
    from enerzyme.certification import CertificationReport

    r = CertificationReport("rigorous", "bounded", "test", {"E": dict(lower=.1, upper=.2)})
    assert r.compare_rotations({"E": .2})["E"]["orbit"] == "certified"
    assert r.compare_rotations({"E": nextafter(.2, 0.)})["E"]["orbit"] == "undetermined"
    assert r.compare_rotations({"E": .1})["E"]["orbit"] == "undetermined"
    assert r.compare_rotations({"E": nextafter(.1, 0.)})["E"]["orbit"] == "violated"
    for invalid in (None, [], {}, {"Fa": 1.}, {"X": 1}, {"E": -1}, {"E": float("nan")}, {"E": True}):
        with pytest.raises(ValueError):
            r.compare_rotations(invalid)
    for method in ("sampled", "risk", "roundoff", "static"):
        with pytest.raises(ValueError, match="rigorous"):
            CertificationReport(method, "test", "test", r.checks).compare_rotations({"E": .2})


def test_replacement_has_two_conditional_floors_and_exact_strict_comparison():
    from math import nextafter
    from enerzyme.certification import CertificationReport

    tiny = nextafter(0., 1.)
    r = CertificationReport("rigorous", "bounded", "test", dict(E=dict(lower=1., upper=2.),
                                                                Fa=dict(lower=tiny, upper=1.)))

    def compare(rotation, change):
        return r.compare_rotations({"E": rotation}, change_budget={"E": change})["E"]["replacement"]

    assert compare(.5, .25) == dict(change_threshold=.25, status="undetermined",
                                     change_lower=.25, diameter_lower=.5)
    assert .5 + 2*nextafter(.25, 0.) == 1.
    assert compare(.5, nextafter(.25, 0.))["status"] == "incompatible"
    assert compare(2.**-55, 2.**-56)["change_lower"] == nextafter(.5, 0.)
    assert compare(2.**-55, 2.**-56)["diameter_lower"] == nextafter(1., 0.)
    assert compare(1., 1.e308)["diameter_lower"] == 0.
    assert compare(1.e308, 1.)["change_lower"] == 0.
    both = r.compare_rotations(dict(E=1., Fa=0.), change_budget=dict(Fa=0., E=1.))
    assert both["Fa"]["replacement"] == dict(status="incompatible", change_threshold=0.,
                                               change_lower=0., diameter_lower=tiny)
    assert both["E"]["replacement"]["status"] == "undetermined"
    for invalid in ([], {}, {"E": True}, {"E": -1.}, {"E": float("inf")}, {"Fa": 1}, {"E": 1, "Fa": 1}):
        with pytest.raises(ValueError):
            r.compare_rotations({"E": .1}, change_budget=invalid)


def test_trace_budgets_separate_dispatch_and_total():
    from enerzyme.certification import CertificationReport

    r = CertificationReport("trace", "estimated", "test", {"Fa": dict(frobenius=.1)},
                            {"dispatch": {"Fa": dict(frobenius=.01)}, "saved_forward": {}})
    result = r.compare_errors({"Fa": .01, "dispatch_Fa": .01})
    assert result["Fa"] == dict(threshold=.01, estimated="above")
    assert result["dispatch_Fa"] == dict(threshold=.01, estimated="within")
    with pytest.raises(ValueError, match="dispatch_E"):
        r.compare_errors({"dispatch_E": .01})
    with pytest.raises(ValueError, match="split-vjp"):
        r.compare_errors({"forward_Fa": .01})


def test_arithmetic_budgets_compare_bounds_by_scope_and_exclude_posterior_caps():
    from enerzyme.certification import CertificationReport

    def bound(total, reverse):
        return dict(status="conditional_on_saved_forward", Fa=dict(frobenius=total),
                    reverse=dict(frobenius=reverse))

    check = dict(observed=dict(frobenius_lower=.04, frobenius=.05), conditional=dict(frobenius=.25))
    saved = dict(forward=dict(frobenius_lower=.02, frobenius=.03),
                 reverse=dict(frobenius_lower=.02, frobenius=.02),
                 propagated=bound(.5, .47), transfer=bound(.09, .06),
                 capped_transfer=bound(.06, .03))
    r = CertificationReport("roundoff", "conditional", "test", {"Fa": check},
                            {"saved_forward": saved})
    a = r.compare_errors({"Fa": .09, "forward_Fa": .02, "reverse_Fa": .04})
    assert a["Fa"] == dict(threshold=.09, observed="within", conditional="undetermined",
                           conditional_on_saved_forward="within")
    assert a["forward_Fa"] == dict(threshold=.02, observed="undetermined")
    assert a["reverse_Fa"] == dict(threshold=.04, observed="within",
                                   conditional_on_saved_forward="undetermined")
    assert r.compare_errors({"Fa": .039})["Fa"]["observed"] == "exceeded"
    assert r.compare_errors({"Fa": .04})["Fa"]["observed"] == "undetermined"
    assert r.compare_errors({"Fa": .25})["Fa"]["conditional"] == "within"
    for invalid in (None, [], {}, {"Fa": -1}, {"E": 1.}, {"X": 1}, {"Fa": float("nan")}, {"Fa": True}):
        with pytest.raises(ValueError):
            r.compare_errors(invalid)
    with pytest.raises(ValueError, match="arithmetic"):
        CertificationReport("sampled", "measured", "test").compare_errors({"Fa": .05})
    broken = CertificationReport("roundoff", "unknown", "test", {"Fa": check})
    with pytest.raises(ValueError, match="split-vjp"):
        broken.compare_errors({"reverse_Fa": .1})
    check["observed"]["frobenius_lower"] = .06
    with pytest.raises(ValueError, match="enclosure"):
        r.compare_errors({"Fa": .05})


def test_bound_ratios_pair_same_frame_and_scope_without_caps_or_unresolved_gaps(tmp_path, capsys):
    from enerzyme.certification import CertificationReport, summarize_reports
    from enerzyme.certification.journal import _digest
    from enerzyme.diagnostics.audit.reports import main

    def gap(lower, upper, resolved=True):
        return dict(frobenius_lower=lower, frobenius=upper, resolved=resolved)

    def bound(total, reverse):
        return dict(status="conditional_on_saved_forward", Fa=dict(frobenius=total),
                    reverse=dict(frobenius=reverse))

    path = tmp_path / "bounds.jsonl"
    with path.open("w") as out:
        for frame, (observed, limit) in enumerate([
            (gap(.5, 1.), 40.), (gap(.04, .05), 10.),
            (gap(0., 0.), 1.), (gap(0., .01), 90.),
            (gap(.01, .05, False), 100.), (gap(1.e-320, 1.e-319), 10.),
        ]):
            checks = {"Fa": dict(observed=observed, conditional=dict(frobenius=limit))}
            saved = dict(reverse=gap(.02, .025), propagated=bound(3., .5), transfer=bound(5., .25),
                         capped_transfer=bound(1., .1))
            row = CertificationReport("roundoff", "conditional", "one pose", checks, {"saved_forward": saved},
                                      metadata=dict(frame=frame, graph_sha256="a"*64, request_sha256="9"*64))
            row.metadata["record_sha256"] = _digest(row.to_dict())
            print(row.to_json(), file=out)
    result = summarize_reports(path)
    assert result["maxima"]["Fa.conditional"] == dict(value=100., frame=4, count=6)
    assert result["bound_ratios"] == {
        "Fa.conditional": dict(value=200., frame=1, count=2, bound=10., observed_upper=.05),
        "Fa.conditional_on_saved_forward": dict(value=60., frame=1, count=2, bound=3., observed_upper=.05),
        "Fa.reverse.conditional_on_saved_forward": dict(value=10., frame=0, count=6, bound=.25, observed_upper=.025),
    }
    main([str(path), "--json"])
    assert json.loads(capsys.readouterr().out) == result
    main([str(path)])
    text = capsys.readouterr().out
    assert "200x at frame 1" in text and "comparable in 2/6" in text
    assert "10x at frame 0" in text and "comparable in 6/6" in text
