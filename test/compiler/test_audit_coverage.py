"""Coverage evidence must keep planner decisions separate from observed inputs."""

import pytest
import torch

from enerzyme.diagnostics.audit.coverage import BasisReads, audit_examples, audit_presets, probe_basis, summarize
from enerzyme.diagnostics.audit.forces import GraphRecorder, projection_graphs


def test_failed_compiler_attempt_is_not_a_compiled_projection():
    graph = torch.fx.symbolic_trace(lambda x, w: torch.nn.functional.linear(x, w))

    def compile_graph(gm, inputs):
        if recorder.attempts == 1:
            raise RuntimeError("retry")
        return gm.forward

    recorder = GraphRecorder(compile_graph)
    with pytest.raises(RuntimeError, match="retry"):
        recorder.lower(graph, [])
    assert not recorder.graphs
    assert recorder.lower(graph, []) == graph.forward
    assert recorder.attempts == 2
    assert len(recorder.graphs) == projection_graphs(recorder.graphs) == 1


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_recorder_preserves_eager_force_backend(backend):
    from torch._dynamo.backends.registry import lookup_backend
    from enerzyme.models.layers.compiled_grad import _backend_may_use_inductor

    class Guarded(torch.nn.Linear):
        def forward(self, x):
            if torch.compiler.is_compiling() and _backend_may_use_inductor():
                return x
            return super().forward(x)

    torch.compiler.reset()
    try:
        recorder = GraphRecorder(lookup_backend(backend))
        model = Guarded(2, 3)
        x = torch.ones(1, 2)
        torch.testing.assert_close(recorder.compile(model)(x), model(x))
        assert projection_graphs(recorder.graphs) == 1
    finally:
        torch.compiler.reset()


def test_index_operations_alone_do_not_prove_model_compilation():
    graphs = [{"learned_operators": []}, {"learned_operators": ["index_add_", "scatter_add_"]}]
    assert projection_graphs(graphs) == 0
    graphs.append({"learned_operators": ["linear", "bmm"]})
    assert projection_graphs(graphs) == 1


def test_basis_read_identity_and_sharing():
    a, b = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2, bias=False)
    model = torch.nn.ModuleList([a, b])
    basis = torch.randn(4, 3)
    reads = BasisReads(model)
    reads.sources.append(("rbf", basis))
    with reads:
        a(basis)
        a(basis)
        b(basis.clone())
        b(basis.view_as(basis))
    assert reads.groups == {(0, True): {"0.weight"}}
    with reads:
        b(basis)
    assert reads.groups[(0, False)] == {"1.weight"}


def test_inactive_radial_provider_does_not_count_as_a_probe():
    class Pipeline(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layer = torch.nn.Identity()
            layer._output_fields = {"rbf"}
            layer._name_mapping = {"rbf": "basis"}
            self.pre_sequence = torch.nn.Sequential(layer)

        def forward(self, inputs):
            if self.emit:
                inputs["basis"] = inputs["Ra"].new_zeros((len(inputs["idx_i"]), 3))
            self.pre_sequence(inputs)
            return {"E": inputs["Ra"].sum(), "Fa": torch.zeros_like(inputs["Ra"])}

    model = Pipeline()
    model.emit = False
    assert probe_basis(model, "example") is None
    model.emit = True
    assert probe_basis(model, "example") == []


def test_preset_coverage_counts_and_probe():
    with torch.random.fork_rng(devices=[]):
        rows = audit_presets(["dimenet", "schnet", "penne", "recipe", "uma_qs"], probe=True, contractions=True)
    summary = summarize(rows)
    assert summary["contraction_probes"] == 3
    assert "schnet" in summary["with_contractions"]
    assert summary["contraction_sites"] >= rows["schnet"]["contractions"]["c,c->c"] > 0
    assert summary["registered"] == 5
    assert summary["named"] == summary["built"] == summary["composable"] == 3
    assert rows["recipe"]["recipe"] and not summary["recipe_cores"]
    backends = rows["dimenet"]["force_guards"]["training_backends"]
    assert backends["cpu_torch.float32"] == ("eager" if torch.__version__ < (2, 6) else "aot_eager")
    assert backends["cuda_torch.float32"] == "eager"
    assert summary["layer_matches"] == ["dimenet", "schnet"]
    assert summary["projection_groups"] == ["dimenet", "schnet"]
    assert list(summary["projection_requires_calibration"]) == ["dimenet"]
    assert summary["calibration_candidates"] == ["schnet", "penne"]
    assert "dense_pair_scores" in rows["schnet"]["calibration"].values()
    assert not summary["no_layer_candidate"]
    assert summary["basis_probes"] == 3
    assert not summary["ungrouped_basis_reads"]
    # The right weights attached to a different basis do not cover the observed reads.
    rows["dimenet"]["projection_fields"] = ("other",)
    assert summarize(rows)["ungrouped_basis_reads"] == {"dimenet": [13]}
    assert summary["presets_per_layer"]["RangeSeparationLayer"] == 3


def test_pipeline_recipes_contribute_to_coverage():
    with torch.random.fork_rng(devices=[]):
        report = audit_examples()
    assert report["examples"]["order_attention"]["contractions"]["ihd,ihd->h"] == 2
    assert report["examples"]["indexed_attention"]["contractions"]["ic,ijc,jc->c"] == 1
    coordination = report["examples"]["coordination_attention"]
    assert {"asinh", "graph_softmax", "graph_drop_path", "coordination", "coordination_scale"} <= set(coordination["ops"])
    polar = report["examples"]["polar_quadrature"]
    assert {"degree_projection", "channel_bias", "lebedev_product"} <= set(polar["ops"])
    assert "weighted_inverse_sum" in polar["explored"]
    examples = report["modelhub"]
    index = report["by_architecture"]
    assert index["dimenet++"] == ["recipe_dimenetpp"]
    assert index["m3gnet"] == ["recipe_m3gnet", "recipe_m3gnet_mp"]
    assert index["mattersim"] == ["recipe_mattersim", "recipe_mattersim_v1_1m", "recipe_mattersim_v1_5m"]
    assert index["newtonnet"] == ["recipe_newtonnet", "recipe_newtonnet_repo"]
    assert index["e2former_lsr"] == ["recipe_e2former_lsr"]
    assert index["cace"] == ["recipe_cace", "recipe_cace_ethanol"]
    assert index["grace"] == ["recipe_grace", "recipe_grace_fs"]
    assert {"exchange_cg", "shared_cg"} <= set(examples["recipe_grace"]["explored"])
    for row in (examples["recipe_equflash"], examples["recipe_equiformer"], report["examples"]["weighted_paths"]):
        assert {"project_uvu", "factor_uvu"} <= set(row["explored"])
        assert row["weighted_projection_groups"]["row"] > 0
    assert examples["recipe_equiformer"]["weighted_projection_groups"]["shared"] > 0
    assert report["examples"]["weighted_paths"]["weighted_projection_groups"] == {"row": 1}
    assert "reduce_product" in examples["recipe_equflash"]["explored"]
    mixing = report["examples"]["channel_mixing"]
    assert mixing["full_channel_products"] == {"row": 1}
    assert {"reduce_product", "project_uvw"} <= set(mixing["explored"])
    for name, kind in (("mace", "species"), ("botnet", "species"), ("nequip", "dense"), ("equiformer", "unit")):
        row = examples[f"recipe_{name}"]
        assert row["full_channel_products"][kind] > 0
        assert "project_uvw" in row["explored"]
    assert examples["recipe_grace"]["contraction_families"]["cg"] == 3
    assert examples["recipe_grace"]["coupling_paths"] > 3
    assert examples["recipe_grace"]["repeated_cg_inputs"] == {"sparse_cg": 17}
    assert examples["recipe_mace"]["contraction_families"]["symmetric"] > 1
    assert examples["recipe_tucip"]["contraction_families"]["gaussian"] >= 5
    assert report["examples"]["cartesian_correlation"]["contraction_families"]["cartesian"] == 1
    assert examples["recipe_grace_fs"]["force_guards"]["native_cpu_dtype"] == "torch.float32"
    assert not examples["recipe_grace"]["force_guards"]
    for name in ("reann", "equireann", "camp", "dpa4c", "dpa3", "facto", "hyff", "penne"):
        assert index[name] == [f"recipe_{name}"]
    for name in ("dpa4", "geodite", "e2former_v3", "e2former_v3_flash",
                 "gemnet", "gemnet-q", "gemnet-oc", "tensornet", "tensornet2",
                 "et", "visnet", "visnet_pima", "freecg", "quinnet", "alignn", "chgnet", "dimenet"):
        assert index[name] == ["recipe_" + name.replace("-", "_")]
    for name, operation in (
        ("et", "head_split"), ("visnet", "rejection_inner"), ("visnet_pima", "multipole_field"),
        ("quinnet", "learned_sum"), ("freecg", "group_sparse_cg"), ("dimenet", "bilinear"),
        ("alignn", "divide_offset"), ("chgnet", "row_residual"),
    ):
        assert operation in examples[f"recipe_{name}"]["ops"]
    assert {"dynamic_degree_mix", "focus_so2_linear", "attention"} <= set(examples["recipe_dpa4"]["ops"])
    assert {"polynomial_harmonics", "rejection_inner"} <= set(examples["recipe_geodite"]["ops"])
    assert {"matrix_split", "anticommutator", "equilibrate_charge"} <= set(examples["recipe_tensornet2"]["ops"])
    for name in ("gemnet", "gemnet_q", "gemnet_oc"):
        assert {"basis_projection", "angular_bilinear"} <= set(examples["recipe_" + name]["ops"])
    for name in ("e2former_v3", "e2former_v3_flash"):
        assert {"row_gather", "pair_radial_mlp", "bank_join"} <= set(examples["recipe_" + name]["ops"])
    assert {"cross_gram", "clamp"} <= set(examples["recipe_dpa3"]["ops"])
    assert {"repeat_channels", "coupled_rms"} <= set(examples["recipe_facto"]["ops"])
    assert {"stf_apply", "stf_outer", "species_mlp"} <= set(examples["recipe_hyff"]["ops"])
    assert {"site_step", "site_neighbors"} <= set(report["examples"]["mobile_sites"]["ops"])
    assert {"site_vectors", "windowed_sine", "pair_distance", "species_select"} <= set(examples["recipe_penne"]["ops"])
    assert examples["recipe_penne"]["cpu_training_options"] == {
        "cpp.max_horizontal_fusion_size": 1, "max_fusion_size": 1,
    }
    assert {"shell_scale", "shell_decay", "shell_gate"} <= set(examples["recipe_cace_ethanol"]["ops"])
    for name in ("e2former_v2", "equiformer_v2", "equiformer_v3", "botnet", "mace", "allegro"):
        assert index[name] == [f"recipe_{name}"]
    for name, rule in (
        ("mace", "indexed_contraction"),
        ("allegro", "weighted_channels_sum"),
        ("cace", "density_sum"),
        ("cace", "gate_before_density"),
        ("grace", "degree_modulate_sum"),
        ("dpa3", "triplet_projection"),
        ("grace_fs", "degree_modulate_sum"),
        ("camp", "dyad_sum"),
        ("penne", "incidence_sum"),
        ("dpa4c", "packed_moment_sum"),
        ("spinconv", "factor_species_gates"),
        ("spinconv", "spin_fft"),
        *((n, "gather_concat_projection") for n in ("allscaip", "dpa4c")),
        *((n, rule) for n in ("reann", "equireann") for rule in ("power_density", "symmetric_powers")),
        *((n, "scalar_tp_sum") for n in ("botnet", "nequip", "mace", "tace", "tece")),
    ):
        row = examples[f"recipe_{name}"]
        assert rule in row["explored"] and rule not in row["greedy"]
        assert not row["truncated"]
    for name in ("tensornet", "tensornet2"):
        # These searches can reach the configured candidate limit.
        row = examples[f"recipe_{name}"]
        assert "gather_concat_projection" in row["explored"]
        assert "gather_concat_projection" not in row["greedy"]
    assert report["unassigned"] == ["recipe_layers_example"]
    assert not report["without_example"]
    assert len(index) == 65
    assert index["tucip"] == ["recipe_tucip"]
    assert {"cloud_pairs", "gaussian_overlap", "move_cloud"} <= set(examples["recipe_tucip"]["ops"])
    assert set(examples["recipe_tucip"]["explored"]) == {"compact_cloud_pairs", "parallel_linear", "share_outer"}
    for name in ("xpainn", "nequix", "eqnorm", "equflash", "esen", "mace_polar", "allscaip", "spinconv"):
        assert index[name] == [f"recipe_{name}"]
    assert {"irreps_scale", "irreps_norm", "irreps_dot"} <= set(examples["recipe_xpainn"]["ops"])
    assert {"spin_convolution", "species_gates", "expert_sum"} <= set(examples["recipe_spinconv"]["ops"])
    assert {stem for group in index.values() for stem in group} == set(examples) - set(report["unassigned"])
    assert "angular" in report["examples"]
    assert "channel_max" in report["examples"]["alignment_attention"]["ops"]
    assert "matrix_product" in report["examples"]["chiral_moment"]["ops"]
    assert {"cartesian_couple", "cartesian_linear", "cartesian_project", "cartesian_conditioned", "cartesian_zeros"} <= set(
        report["examples"]["cartesian_correlation"]["ops"]
    )
    assert "feature_norm" in examples["recipe_alignn"]["ops"]
    assert "gated_concat" in examples["recipe_chgnet"]["greedy"]
    assert "gated_mlp" in examples["recipe_m3gnet"]["ops"]
    assert "gated_mlp" not in report["missing_ops"]
    for key in ("recipe_dimenet", "recipe_dimenetpp"):
        assert "endpoint_concat" in examples[key]["greedy"]
    assert [len(g) for g in examples["recipe_dimenetpp"]["projections"]] == [9]
    assert "sparse_head_dot" in examples["recipe_mattersim"]["greedy"]
    assert examples["recipe_mattersim"]["projection_fields"] == ("rbf", "recipe_gaussian")
    for name in ("so3krates", "so3lr", "efa", "so3lr_efa"):
        row = examples[f"recipe_{name}"]
        assert [len(g) for g in row["projections"]] == [6]
        assert row["projection_fields"] == ("rbf",)
        assert {"sphc_gate", "sphc_invariants", "head_linear"} <= set(row["ops"])
        assert ("euclidean_attention" in row["ops"]) == name.endswith("efa")
        assert "sparse_weighted_sum" in row["greedy"]
    assert "dropout" in report["examples"]["windowed_attention"]["ops"]
    assert "electronic" in report["examples"]
    assert {"frame_reduce", "sum_sender", "mean_receiver"} <= set(report["examples"]["frame_response"]["ops"])
    assert {"irreps_square", "irreps_uuu", "density_normalize"} <= set(report["examples"]["cluster_correlation"]["ops"])
    assert {"irreps_batch_norm", "irreps_shifted_layer_norm", "softplus", "relu", "leaky_relu"} <= set(
        report["examples"]["moment_normalization"]["ops"]
    )
    assert {"abs", "where_lt", "silut"} <= set(report["examples"]["pair_response"]["ops"])
    assert {"slot_invariants", "slot_mean"} <= set(report["examples"]["slot_invariants"]["ops"])
    assert {"mish", "species_linear", "sparse_cg"} <= set(report["examples"]["species_feedback"]["ops"])
    assert not report["missing_ops"]
    for family in report["operator_contracts"].values():
        assert family["missing"] == family["stale"] == family["unreviewed"] == []
    assert "map_before_inverse" in report["examples"]["so2_bottleneck"]["explored"]
    assert not report["unobserved_rules"]
    for name, count in (("physnet", 5), ("spookynet", 9)):
        row = examples[f"recipe_{name}"]
        assert [len(g) for g in row["projections"]] == [count]
        assert "gather_weighted_sum" in row["greedy"]
        assert "residual_stack" in row["ops"]
        assert not row["truncated"]
    assert "performer" in examples["recipe_spookynet"]["ops"]
    assert "channel_scale" in examples["recipe_physnet"]["ops"]
    for name, count in (("leftnet", 5), ("alphanet", 4), ("nequip", 4)):
        row = examples[f"recipe_{name}"]
        assert [len(g) for g in row["projections"]] == [count]
        assert row["projection_fields"] == ("rbf",)
        assert not row["truncated"]
        if name != "nequip":
            assert "frame_pair" in row["ops"] and "scaled_transport_sum" in row["explored"]
    assert {"complex_contract", "mps_phase", "rotary"} <= set(examples["recipe_alphanet"]["ops"])
    assert examples["recipe_alphanet"]["projection_requires_calibration"] == ("float32",)
    assert examples["recipe_alphanet"]["force_guards"]["native_cpu_dtype"] == "torch.float32"
    assert not examples["recipe_leftnet"]["projection_requires_calibration"]
    assert {"irreps_linear", "irreps_gate", "irreps_tp", "irreps_fc"} <= set(examples["recipe_nequip"]["ops"])
    for name, rewrite in (
        ("newtonnet", "gather_weighted_sum"),
        ("newtonnet_repo", "transport_sum"),
        ("equiformer", "irreps_weighted_sum"),
    ):
        row = examples[f"recipe_{name}"]
        assert [len(g) for g in row["projections"]] == [3]
        assert row["projection_fields"] == ("rbf",)
        assert rewrite in row["greedy"]
        assert not row["truncated"]
    assert "prune_irreps_sum" in examples["recipe_equiformer"]["explored"]
    assert "prune_irreps_sum" not in examples["recipe_equiformer"]["greedy"]
    assert examples["recipe_equiformer"]["force_guards"] == {"native_cpu": True}
    for name in ("escn", "tece", "visnet_lsrm"):
        row = examples[f"recipe_{name}"]
        assert [len(g) for g in row["projections"]] == [2]
        assert row["projection_fields"] == ("rbf",)
        assert not row["truncated"]
    escn = examples["recipe_escn"]
    assert {"so2_split", "so2_complex", "so2_merge", "s2_grid", "s2_project"} <= set(escn["ops"])
    assert "grid_after_concat" in escn["explored"] and "grid_after_concat" not in escn["greedy"]
    assert not examples["recipe_equflashv2"]["projections"]
    assert {"radial_mlp", "irreps_channelwise", "irreps_bilinear_split", "irreps_rms_norm", "irreps_unpack"} <= set(
        examples["recipe_equflashv2"]["ops"]
    )
    tece = examples["recipe_tece"]
    assert {"so2_uv", "rotary_dot", "so2_product", "irreps_square", "irreps_conditioned"} <= set(tece["ops"])
    assert "rotated_sum" in tece["greedy"] and "rotate_before_weight" in tece["explored"]
    assert "project_before_gather" in tece["greedy"]
    tace = examples["recipe_tace"]
    assert {"irreps_tp", "irreps_square", "irreps_conditioned"} <= set(tace["ops"])
    assert tace["greedy"] == ["endpoint_concat", "project_before_gather"]
    for key in ("recipe_e2former", "recipe_e2former_lsr"):
        row = examples[key]
        assert {"degree_bilinear", "neighbor_softmax", "wigner_sum", "replace_scalar"} <= set(row["ops"])
        assert "neighbor_degree_sum" in row["greedy"]
        assert "neighbor_qk" in row["explored"] and "neighbor_qk" not in row["greedy"]
        assert row["variants"] == 3 and not row["truncated"]
        assert ("fragment_mean" in row["ops"]) == key.endswith("_lsr")
    assert not examples["recipe_e2former"]["force_guards"]
    assert examples["recipe_e2former"]["cpu_training_options"] == {"pattern_matcher": False}
    assert examples["recipe_e2former_lsr"]["force_guards"] == {
        "training_backends": {"cpu_torch.float32": "aot_eager", "cpu_torch.float64": "aot_eager"}
    }
    assert not examples["recipe_e2former_lsr"]["cpu_training_options"]
    axial = examples["recipe_e2former_v2"]
    assert {"axial_product", "path_mix", "neighbor_value_sum"} <= set(axial["ops"])
    assert axial["variants"] == 7 and not axial["truncated"]
    assert set(axial["explored"]) - set(axial["greedy"]) == {"neighbor_qk", "paired_neighbor_sum"}
    for name in ("equiformer_v2", "equiformer_v3"):
        assert {"zonal_inverse", "rotated_sum", "species_projection"} <= set(examples[f"recipe_{name}"]["greedy"])
    assert {"irreps_tp", "irreps_fc", "irreps_to_sphere"} <= set(examples["recipe_botnet"]["ops"])
    lsr = examples["recipe_visnet_lsrm"]
    assert {"fragment_mean", "fragment_sender", "fragment_receiver", "sum_fragment_edges", "exp_normal"} <= set(
        lsr["ops"]
    )
    assert list(lsr["projection_requires_calibration"]) == ["float32"]
    assert lsr["force_guards"] == {"native_cpu": True, "native_cpu_dtype": "torch.float32"}
