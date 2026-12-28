# Enerzyme

<h1>
<p align="center">
    <img src="docs/_static/enerzyme.png" alt="Enerzyme logo" width="300"/>
</p>
</h1>

<a href="https://doi.org/10.5281/zenodo.21018798"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.21018798.svg" alt="DOI"></a>

Towards next-generation computational enzymatic catalysis with neural network potentials.

## Start here

[Install Enerzyme](docs/getting_started/installation.rst), then try the packaged SchNet example on CPU. It uses untrained weights and a small molecule.

```bash
enerzyme assess schnet --block-backend recipe
enerzyme examples water.extxyz --output water.extxyz
enerzyme assess schnet --block-backend recipe --dataset water.extxyz --repeats 5
```

The first command checks the design. The second saves example geometries. The last measures fixed-pose errors and timing on one graph. Accuracy against reference labels needs fitted weights.

- [Evaluate a new design](docs/user_guide/models/recipe_assessment.rst) with a named model, recipe file or Python dictionary. Compare errors, topology changes and compute costs on the same inputs.
- **Check a trained potential.** The [water walkthrough](docs/user_guide/models/recipe_certification.rst) continues with checkpoints, multiple frames and error budgets.
- **Check precision.** [Trace an FP32 force](docs/user_guide/models/recipe_trace.rst) to separate forward and backward errors. [Select inference precision](docs/user_guide/models/recipe_rotation_selection.rst) under separate rotation, prediction-change and arithmetic budgets.
- **Use a named model.** Keep `architecture`, `layers` and `Core.params`. [Run a two-interaction PaiNN](example/L3-COMT-aselmdb-smoke/config/train_otf_batch_painn.yaml) or follow the [guide to optional compiler settings](docs/user_guide/models/named_models.rst). Inspect your own configuration with `enerzyme recipe train.yaml --ff FF01`.
- **Design a new interaction.** The [compiler tutorial](docs/user_guide/models/recipe_tutorial.rst) walks through scalar messages, vectors, attention and SO(2) rotations. [Combine the last two in one YAML file](example/compiler/attention_so2.yaml) and run an [executable check of energies, forces and gradients](example/compiler/verify.py).

See the [installed diagnostics and experimental scripts](scripts/README.md), [tests](test/README.md) and [documentation guide](docs/README.md).

## Supported model architectures

|   Model   |   Type   | Energy and force prediction | Charge and dipole prediction | Fully modulized | Shallow ensemble |                                           Reference paper                                           |               Reference code               |
| :-------: | :------: | :-------------------------: | :--------------------------: | :-------------: | :--------------: | :-------------------------------------------------------------------------------------------------: | :----------------------------------------: |
|  PhysNet  | internal |             ✅             |              ✅              |       ✅       |        ✅        | [J. Chem. Theory Comput. 2019, 15 (6), 3678–3693.](https://pubs.acs.org/doi/full/10.1021/acs.jctc.9b00181) | [Github](https://github.com/MMunibas/PhysNet) |
| SpookyNet | internal |             ✅             |              ✅              |       ✅       |        ✅        |          [Nat. Commun. 2021, 12(1), 7273](https://www.nature.com/articles/s41467-021-27504-0)          | [Github](https://github.com/OUnke/SpookyNet) |
|  AlphaNet | internal |             ✅             |         via readout         |       ✅       |   via readout   | [npj Comput. Mater. 2025, arXiv:2501.07155](https://arxiv.org/abs/2501.07155) | [zmyybc/AlphaNet](https://github.com/zmyybc/AlphaNet) checkpoints do not load |
|   MACE   | internal |             ✅             |         via readout         |       ✅       |   via readout   |                   [NeurIPS 2022, arXiv:2206.07697](https://arxiv.org/abs/2206.07697)                   |   [Github](https://github.com/ACEsuit/mace) checkpoints do not load   |
|  BOTNet  | internal |             ✅             |         via readout         |       ✅       |   via readout   | [Nat. Mach. Intell., doi:10.1038/s42256-024-00956-x](https://doi.org/10.1038/s42256-024-00956-x) | [gncs/botnet](https://github.com/gncs/botnet) checkpoints do not load |
| MACE-POLAR-1 | internal |             ✅             | spin charge and dipole |       ✅       |        ❌        | [Batatia et al. 2026](https://github.com/ACEsuit/mace) | [mace](https://github.com/ACEsuit/mace) + [graph_electrostatics](https://github.com/WillBaldwin0/graph_electrostatics), open-boundary GTO. [Convert public weights for the separate ASE calculator](docs/getting_started/pretrained_md.rst) |
|   TACE   | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2509.14961](https://arxiv.org/abs/2509.14961) / [Cartesian-3j](https://arxiv.org/abs/2512.16882) | [tace](https://github.com/xvzemin/tace) |
|   TECE   | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2607.10664](https://arxiv.org/abs/2607.10664) | [tace](https://github.com/xvzemin/tace) |
|   eSCN   | internal |             ✅             |         via readout         |       ✅       |   via readout   | [NeurIPS 2023, arXiv:2302.03655](https://arxiv.org/abs/2302.03655) | [fairchem v1 escn](https://github.com/facebookresearch/fairchem/tree/fairchem_core-1.10.0/src/fairchem/core/models/escn) |
|   eSEN   | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2502.12147](https://arxiv.org/abs/2502.12147) | [fairchem v1 esen](https://github.com/facebookresearch/fairchem/tree/fairchem_core-1.10.0/src/fairchem/core/models/esen) |
|  NequIP  | internal |             ✅             |         via readout         |       ✅       |   via readout   |          [Nat. Commun. 2022, 13(1), 2453](https://www.nature.com/articles/s41467-022-29939-5)          | [Github](https://github.com/mir-group/nequip) |
| Allegro | internal |             ✅             |         via readout         |       ✅       |   via readout   |          [Nat. Commun. 2023, 14, 579](https://www.nature.com/articles/s41467-023-36329-y)          | [Github](https://github.com/mir-group/allegro) |
|   UMA   | external |             ✅             |              ✅              |       ✅       |        ❌        | Meta UMA / eSCN-MD checkpoint wrapper (`uma_qs`; not native eSEN) | [fairchem](https://github.com/FAIR-Chem/fairchem) |
| AllScAIP | internal |             ✅             |              ✅              |       ✅       |        ❌        | **Experimental 魔改** — not recommended as a primary model yet | fairchem-inspired |
|  XPaiNN  | external |             ✅             |              ❌              |       ❌       |        ❌        | [J. Chem. Theory Comput. 2024, 20, 21, 9500–9511](https://pubs.acs.org/doi/10.1021/acs.jctc.4c01151) | [Github](https://github.com/X1X1010/XequiNet) |
|  SchNet  | internal |             ✅             |              ✅              |       ❌       |  ✅       |  [NeurIPS 2017, arXiv: 1706.08566](https://arxiv.org/abs/1706.08566) | [Github](https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/nn/models/schnet.py) |
|  PaiNN   | internal |             ✅             |    dipole / polarizability   |       ✅       |   via readout   | [ICML 2021, arXiv:2102.03150](https://arxiv.org/abs/2102.03150) | [SchNetPack](https://github.com/atomistic-machine-learning/schnetpack) |
| ET (TorchMD-NET) | internal |             ✅             |    dipole / polarizability   |       ✅       |   via readout   | [ICLR 2022, arXiv:2202.02541](https://arxiv.org/abs/2202.02541) | [torchmd-net](https://github.com/torchmd/torchmd-net) checkpoints do not load |
|  ViSNet  | internal |             ✅             |    dipole / polarizability   |       ✅       |   via readout   | [Nat. Commun. 2024, 15, 313](https://doi.org/10.1038/s41467-023-43720-2) | [AI2BMD](https://github.com/microsoft/AI2BMD/tree/ViSNet) checkpoints do not load |
| PENNe | internal | ✅ | atomic charges and virtual sites | ✅ | ❌ | [Dick et al., arXiv:2612.04288](https://arxiv.org/abs/2612.04288) | [example](enerzyme/config/penne_layers_example.yaml) |
| ViSNet-PIMA | internal |             ✅             |    dipole / polarizability   |       ✅       |   via readout   | [Nat. Mach. Intell. 2026](https://doi.org/10.1038/s42256-026-01367-w) | [AI2BMD](https://github.com/WangGroup-AI/AI2BMD/tree/ViSNet-PIMA) · [example](enerzyme/config/visnet_pima_layers_example.yaml) |
|  FreeCG  | internal |             ✅             |    dipole / polarizability   |       ✅       |   via readout   | [arXiv:2407.02263](https://arxiv.org/abs/2407.02263) | [FreeCG](https://github.com/ShihaoShao-GH/FreeCG) checkpoints do not load |
|  QuinNet | internal |             ✅             |    dipole / polarizability   |       ✅       |   via readout   | [NeurIPS 2023](https://github.com/Zun-Wang/QuinNet) | [QuinNet](https://github.com/Zun-Wang/QuinNet) checkpoints do not load |
| ViSNet-LSRM | internal |             ✅             |    dipole / polarizability   |       ✅       |   via readout   | [ICLR 2024](https://github.com/liyy2/LSR-MP) | [LSR-MP](https://github.com/liyy2/LSR-MP) checkpoints do not load |
| NewtonNet | internal |             ✅             |    dipole / polarizability   |       ✅       |   via readout   | [Digital Discovery 2022, arXiv:2108.02913](https://arxiv.org/abs/2108.02913) | [THGLab/NewtonNet](https://github.com/THGLab/NewtonNet) checkpoints do not load |
|  REANN   | internal |             ✅             | charge dipole / derivative polarizability |       ✅       |   via readout   | [J. Chem. Phys. 2022, 156, 114801](https://doi.org/10.1063/5.0080766) | [zhangylch/REANN](https://github.com/zhangylch/REANN) checkpoints do not load |
| EquiREANN | internal |             ✅             | charge dipole / derivative polarizability |       ✅       |   via readout   | [J. Phys. Chem. A 2024, 128, 11061](https://doi.org/10.1021/acs.jpca.4c06669) | [bjiangch/EquiREANN](https://github.com/bjiangch/EquiREANN) checkpoints do not load |
|  LEFTNet | internal |             ✅             |         via readout         |       ✅       |   via readout   | [NeurIPS 2023, arXiv:2304.04757](https://arxiv.org/abs/2304.04757) | [yuanqidu/LeftNet](https://github.com/yuanqidu/LeftNet) checkpoints do not load |
| TensorNet | internal |             ✅             |      vector via skew       |       ✅       |   via readout   | [NeurIPS 2023, arXiv:2306.06482](https://arxiv.org/abs/2306.06482) | [torchmd-net](https://github.com/torchmd/torchmd-net) checkpoints do not load |
| TensorNet2 | internal |             ✅             | vector via skew; NQE charges |       ✅       |   via readout   | [arXiv:2601.00581](https://arxiv.org/abs/2601.00581) | [torchmd-net](https://github.com/torchmd/torchmd-net) checkpoints do not load |
| EquFlash | internal |             ✅             |         via readout         |       ✅       |   via readout   | SamsungDS GGNN EquFlash | [GGNN](https://github.com/SamsungDS/GGNN) |
|  FACTO   | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2611.03276](https://arxiv.org/abs/2611.03276) | no public code; FP32 reference in this repo |
|  GRACE   | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2508.17936](https://arxiv.org/abs/2508.17936) | reimplementation; TensorPotential is ASL and is not vendored |
|   CACE   | internal |             ✅             |         via readout         |       ✅       |   via readout   | [npj Comput. Mater. 2024, 10, 157](https://doi.org/10.1038/s41524-024-01332-4) | [cace](https://github.com/BingqingCheng/cace) (CC BY-NC; not vendored) |
|   CAMP   | internal |             ✅             |         via readout         |       ✅       |   via readout   | [npj Comput. Mater. 2025, 11, 128](https://doi.org/10.1038/s41524-025-01623-4) | [wengroup/camp](https://github.com/wengroup/camp) (not vendored) |
| Geodite | internal |             ✅             |         via readout         |       ✅       |   via readout   | [J. Chem. Theory Comput. 2026, doi:10.1021/acs.jctc.6c00712](https://doi.org/10.1021/acs.jctc.6c00712) | [IBM materials](https://github.com/IBM/materials/tree/main/models/pos_egnn/mlip) |
| GemNet-T/Q | internal |             ✅             |         via readout         |       ✅       |   via readout   | [NeurIPS 2021, arXiv:2106.08903](https://arxiv.org/abs/2106.08903) | reimplementation; [gemnet_pytorch](https://github.com/TUM-DAML/gemnet_pytorch) is Hippocratic and is not vendored |
| GemNet-OC | internal |             ✅             |         via readout         |       ✅       |   via readout   | [TMLR 2022, arXiv:2204.02782](https://arxiv.org/abs/2204.02782) | reimplementation of [fairchem ocp2.0 GemNet-OC](https://github.com/facebookresearch/fairchem/tree/ocp2.0/ocpmodels/models); checkpoints do not load |
|  M3GNet  | internal |             ✅             |         via readout         |       ✅       |   via readout   | [Nat. Comput. Sci. 2022, 2, 718](https://doi.org/10.1038/s43588-022-00349-3) | [matgl](https://github.com/materialyzeai/matgl) |
| MatterSim | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2405.04967](https://arxiv.org/abs/2405.04967) | M3GNet extended with the paper Graphormer encoder; [mattersim](https://github.com/microsoft/mattersim) v1 checkpoints do not load |
|  CHGNet  | internal |             ✅             |      magmom via readout     |       ✅       |   via readout   | [Nat. Mach. Intell. 2023, 5, 1031](https://doi.org/10.1038/s42256-023-00716-3) | [chgnet](https://github.com/CederGroupHub/chgnet) checkpoints do not load |
|  ALIGNN  | internal |             ✅             |         via readout         |       ✅       |   via readout   | [npj Comput. Mater. 2021, 7, 185](https://doi.org/10.1038/s41524-021-00650-1) | [alignn](https://github.com/usnistgov/alignn) checkpoints do not load |
| SpinConv | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2106.09575](https://arxiv.org/abs/2106.09575) | [fairchem ocp2.0 spinconv](https://github.com/facebookresearch/fairchem/blob/ocp2.0/ocpmodels/models/spinconv.py) checkpoints do not load |
| Equiformer | internal |             ✅             |              ✅              |       ✅       |   via readout   | [ICLR 2023, arXiv:2206.11990](https://arxiv.org/abs/2206.11990) | [Github](https://github.com/atomicarchitects/equiformer) |
| EquiformerV2 | internal |             ✅             |         via readout         |       ✅       |   via readout   | [ICLR 2024, arXiv:2306.12059](https://arxiv.org/abs/2306.12059) | [Github](https://github.com/atomicarchitects/equiformer_v2) |
| EquFlashV2 | internal |             ✅             |         via readout         |       ✅       |   via readout   | SamsungDS GGNN EquFlashV2 (e3nn reimplementation; reference code is CC BY-NC-SA) | [GGNN](https://github.com/SamsungDS/GGNN) |
|  Nequix  | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2508.16067](https://arxiv.org/abs/2508.16067) | [nequix](https://github.com/atomicarchitects/nequix) |
|  EQNorm  | internal |             ✅             |         via readout         |       ✅       |   via readout   | Chen, Fu, Yang, and Chen, [Matbench Discovery](https://matbench-discovery.materialsproject.org/models/eqnorm-mptrj) | [eqnorm](https://github.com/yzchen08/eqnorm) checkpoints do not load |
| E2Former | internal |             ✅             |         via readout         |       ✅       |   via readout   | [NeurIPS 2025, arXiv:2501.19216](https://arxiv.org/abs/2501.19216) | [E2Former](https://github.com/liyy2/E2Former) |
| E2Former-V2 | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2601.16622](https://arxiv.org/abs/2601.16622) | [UBio-MolFM](https://github.com/IQuestLab/UBio-MolFM) |
| E2Former-V3 [Standard](enerzyme/config/e2former_v3_layers_example.yaml) / [Flash](enerzyme/config/e2former_v3_flash_layers_example.yaml) | internal | ✅ | via readout | ✅ | via readout | [arXiv:2611.27111](https://arxiv.org/abs/2611.27111) | [UBio-MolFM](https://github.com/IQuestLab/UBio-MolFM) |
| E2Former-LSR | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2601.03774](https://arxiv.org/abs/2601.03774) | [UBio-MolFM E2Former-LSR](https://github.com/IQuestLab/UBio-MolFM) |
| So3krates | internal |             ✅             |         via readout         |       ✅       |   via readout   | [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/bdcbe343e1768256db0c6480abd226bb-Abstract-Conference.html) | [So3krates-torch](https://github.com/TCPUniLU/So3krates-torch) |
|   SO3LR   | internal |             ✅             |              ✅              |       ✅       |   via readout   | [JACS 2025](https://pubs.acs.org/doi/10.1021/jacs.4c17015) | [so3lr](https://github.com/general-molecular-simulations/so3lr) · [Tauri weights and rotation checks](docs/getting_started/pretrained_md.rst) |
| EFA / SO3LR+EFA | internal |             ✅             |     via readout / SO3LR     |       ✅       |   via readout   | [arXiv:2412.08541](https://arxiv.org/abs/2412.08541) | [euclidean_fast_attention](https://github.com/thorben-frank/euclidean_fast_attention) |
|  DPA4C   | internal |             ✅             |         via readout         |       ✅       |   via readout   | [arXiv:2608.19041](https://arxiv.org/abs/2608.19041) | [deepmd-kit](https://github.com/deepmodeling/deepmd-kit) checkpoints do not load |

The [architecture registry](enerzyme/models/presets/builtin.py) maps each YAML name and alias to its preset. The preset constructs an embedding, message-passing blocks and a head using the [shared message-passing library](enerzyme/models/mp/). Each architecture retains its default parameters and layer stack. Geometry, physics, readouts and force differentiation remain available through the YAML layer interface.

### Choosing and optimizing a model

Use [`architecture: recipe`](docs/user_guide/models/recipe.rst) to define the operations inside each block in YAML. Start with the [two-cutoff Modelhub example](enerzyme/config/recipe_layers_example.yaml), or inspect a [standalone recipe](enerzyme/config/recipes/) with `python -m enerzyme.models.mp.recipe enerzyme/config/recipes/hybrid.yaml`. Add `--modelhub` to generate a configuration fragment.

Schema 2 adds [mixed-degree SO(2) convolution](enerzyme/config/recipes/so2_transport.yaml), [sparse attention](enerzyme/config/recipes/sparse_attention.yaml) and [EquiformerV3 graph attention](enerzyme/config/recipes/equivariant_attention.yaml). The [focus example](enerzyme/config/recipes/focus_attention.yaml) combines order-zero score biases and scalar queries with grouped spherical values.

The full [NewtonNet](enerzyme/config/recipe_newtonnet.yaml) and [Equiformer](enerzyme/config/recipe_equiformer.yaml) recipes expose latent force updates and attention on mixed irreps. Inspect the latter with `python -m enerzyme.models.mp.recipe enerzyme/config/recipe_equiformer.yaml --variants --algebra --max-variants 64`.

The [recipe catalog](docs/user_guide/models/recipe.rst) covers all 64 named presets. [eSEN](enerzyme/config/recipe_esen.yaml) separates SO(2) modulation and convolution. [AllScAIP](enerzyme/config/recipe_allscaip.yaml) exposes attention in both neighbor orderings. The [degree-normalized example](enerzyme/config/recipes/degree_normalized.yaml) reuses [SpinConv](enerzyme/config/recipe_spinconv.yaml)'s expert gates on a radial network.

All 64 named default architectures accept `block_backend: recipe` in the preset’s `build_params`. This runs a declarative interaction graph with the original checkpoint names and optimizer parameter order. The four spherical presets share a [local attention and optional EFA program](enerzyme/config/recipe_efa.yaml). [CACE](enerzyme/config/recipe_cace_ethanol.yaml) and [M3GNet](enerzyme/config/recipe_m3gnet.yaml) also bind their density and bond initializers. [MatterSim](enerzyme/config/recipe_mattersim.yaml) adds centrality and interleaved Graphormer attention while keeping its two radial bases separate. [ALIGNN](enerzyme/config/recipe_alignn.yaml) alternates directed atom and line graphs. [CHGNet](enerzyme/config/recipe_chgnet.yaml) shares filters across bond and angle updates and exposes the pre-final atom state for magnetic moments. [DimeNet](enerzyme/config/recipe_dimenet.yaml) and [DimeNet++](enerzyme/config/recipe_dimenetpp.yaml) bind the initial bonds, directed path updates and per-layer readouts. Seven presets [share tensor-product convolutions](enerzyme/models/mp/recipe/bind_irreps.py) and export their layer-specific irreps, path ordering and activation choices. [EQNorm](enerzyme/config/recipe_eqnorm.yaml) updates a separate scalar accumulator. [MACE-Polar](enerzyme/config/recipe_mace_polar.yaml) retains its open-boundary field readout. The [migration audit](enerzyme/diagnostics/audit/migration.py) compares each default stack with its independent examples.

All 64 named defaults have at least one rewrite candidate on their original weights with `block_backend: recipe` and algebra search enabled. [Inspect and calibrate the bound graph](docs/user_guide/models/recipe.rst#searching-a-bound-preset) on your target device. The search follows active readout taps, shared layers and separate local and nonlocal attention calls. The [validation report](test/fixtures/validation/recipe_stage_search.json) includes the workspace and replay results for DimeNet under two memory budgets.

[PhysNet](enerzyme/config/recipe_physnet.yaml) keeps its per-layer energy and charge predictions. [SpookyNet](enerzyme/config/recipe_spookynet.yaml) can combine orbital messages with Performer or EFA. [xPaiNN](enerzyme/config/recipe_xpainn.yaml) keeps the full input edge list and uses XequiNet for the embedding. The [moment normalization example](enerzyme/config/recipes/moment_normalization.yaml) combines batch and per-atom normalization without an external embedding.

[Allegro](enerzyme/config/recipe_allegro.yaml), [GRACE](enerzyme/config/recipe_grace.yaml), [REANN](enerzyme/config/recipe_reann.yaml) and [EquiREANN](enerzyme/config/recipe_equireann.yaml) export one program spanning multiple interaction steps. [LEFTNet](enerzyme/config/recipe_leftnet.yaml) builds a local frame once and passes it to each step. The [species feedback example](enerzyme/config/recipes/species_feedback.yaml) combines element-specific scalar and vector maps with a second neighbor exchange.

[DPA3](enerzyme/config/recipe_dpa3.yaml) can update nodes, bonds and angles in parallel or in sequence. [AllScAIP](enerzyme/config/recipe_allscaip.yaml) and [SpinConv](enerzyme/config/recipe_spinconv.yaml) expose the initial neighbor embedding to the same rewrite search as the updates. All nine [HyFF](enerzyme/config/recipe_hyff.yaml) variants support binding. The [coordination](enerzyme/config/recipes/coordination_attention.yaml) and [polar quadrature](enerzyme/config/recipes/polar_quadrature.yaml) examples use their operators in smaller, independent programs. Smaller examples show how to [pool invariant slot features](enerzyme/config/recipes/slot_invariants.yaml) and [choose a response from pair features](enerzyme/config/recipes/pair_response.yaml).

The [vector programs](enerzyme/models/mp/recipe/vector_templates.py) share scalar attention and vector transport across six presets, including fragment attention and polarizable multipoles. The [matrix programs](enerzyme/models/mp/recipe/tensor_templates.py) keep TensorNet2's intermediate charges and support both O(3) and SO(3). The E2Former family exposes [bounded atom and fragment attention](enerzyme/models/mp/recipe/e2former_templates.py) and [high- and low-width atom updates](enerzyme/models/mp/recipe/e2roles_templates.py). Export the live program with `enerzyme audit migration e2former_lsr --export-template lsr.yaml --out audit.json`. Smaller examples cover [alignment scores](enerzyme/config/recipes/alignment_attention.yaml), [signed volume](enerzyme/config/recipes/chiral_moment.yaml) and [Cartesian correlations](enerzyme/config/recipes/cartesian_correlation.yaml).

The four [SO(2) bindings](enerzyme/models/mp/recipe/bind_so2.py) export the actual layer widths and retained orders to schema 2. Their interaction graphs reuse the preset’s rotation matrices. In eSEN the embedding shares one cutoff window with all layers. EquiformerV2 and V3 expose the radial gate, score projection and weighted inverse rotation to the same graph search as standalone recipes. [DPA4 and DPA4C](enerzyme/models/mp/recipe/bind_focus.py) keep radial inputs outside the interaction. [TACE and TECE](enerzyme/models/mp/recipe/bind_cluster.py) export per-layer tensor products and higher-order correlations.

The [eSCN recipe](enerzyme/config/recipe_escn.yaml) exposes separate radial gates for each SO(2) order and pointwise updates on S² grids. The [EquFlashV2 recipe](enerzyme/config/recipe_equflashv2.yaml) exposes the channelwise tensor products and uses `copy_major: true` in both bilinear gates to preserve rotations and reflections.

In [TECE](enerzyme/config/recipe_tece.yaml) you can change the radial phase, head temperature and SO(2) product paths independently. [ViSNet-LSRM](enerzyme/config/recipe_visnet_lsrm.yaml) combines a short-range vector network with atom–fragment attention. Its fragment centers follow the coordinates during force differentiation.

[Spherical TACE](enerzyme/config/recipe_tace.yaml) exposes both orders of the element-conditioned expansion. [E2Former](enerzyme/config/recipe_e2former.yaml) and [E2Former-LSR](enerzyme/config/recipe_e2former_lsr.yaml) use the same attention instructions for atom and fragment neighbors. You can change how the model forms queries, modulates scores with distances and combines spherical values.

- [Basis functions](enerzyme/models/mp/basis/) implement radial functions, cutoff envelopes and spherical harmonics.
- [Equivariant operators](enerzyme/models/mp/equivariant/) handle flat irreducible representations, spherical arrays, SO(2) operations, rotation and tensor products.
- [Neural-network primitives](enerzyme/models/mp/nn/) provide gated Cartesian maps, normalization, activation and radial networks.
- [Message blocks](enerzyme/models/mp/message/) include scalar, vector, local-frame and spherical operations. [Long-range modules](enerzyme/models/mp/nonlocal_/) provide Performer, EFA, atom-fragment and dense attention.

The [developer guide](docs/developer_guide.rst) builds SchNet from a complete [training configuration](example/L3-COMT-aselmdb-smoke/config/train_otf_batch_schnet.yaml).

## Usage

See the Documentation at [ReadTheDocs](https://enerzyme.readthedocs.io/en/latest/) for getting started, user guide, API reference, and developer guide!

### Installation

For a first run, follow the [Linux CPU example](docs/getting_started/installation.rst#try-a-first-check-on-linux-cpu) or the [CUDA and other platform instructions](docs/getting_started/installation.rst#use-a-different-platform-or-cuda). Install a matching PyTorch and torch-scatter pair before installing Enerzyme.

Recommended environment for internal force fields

```
python==3.13.5
pip==25.2
setuptools==80.9.0
h5py==3.14.0
numpy==2.3.5
addict==2.4.0
tqdm==4.67.1
joblib==1.5.1
pandas==2.3.2
torch==2.8.0
scikit-learn==1.7.1
ase==3.27.0
transformers==4.55.4
torch-ema==0.3
pyyaml==6.0.2
torch-scatter==2.1.2
e3nn==0.5.6
torch-geometric==2.6.1
flask==3.1.2
waitress==3.0.2
```

Install the package from the repository root.

```bash
pip install -e .
```

For all-rotation bounds and CPU interval arithmetic use `python -m pip install -e '.[certification]'`. XPaiNN imports components from a specific [XequiNet revision](docs/getting_started/installation.rst#optional-xpainn-components). The PhysNet comparison against the upstream model needs TensorFlow in a compatible environment.

### Training

Energy (force) / Atomic Charge / Dipole moment fitting.

```bash
enerzyme train -c <configuration yaml file> -o <output directory>
```

Please see `enerzyme/config/train.yaml` for details and recommended configurations.

Enerzyme saves the preprocessed dataset, split indices, final `<configuration yaml file>`, and the best/last model to the `<output directory>`.

#### Active Learning Training

Please see `enerzyme/config/active_learning_train.yaml` for details and recommended configurations.

### Evaluation

Energy (force) / Atomic Charge / Dipole moment prediction.

```bash
enerzyme predict -c <prediction configuration yaml file> -o <output directory> -m <model directory> -mc <model configuration yaml file>
```

Please see `enerzyme/config/predict.yaml` for details.

Enerzyme reads the `<model directory>` for the model configuration, load the models, predict the results from all active models, save the predicted values as a pickle in the corresponding model subfolders, and report the results as a csv file in the `<output directory>`.

### Simulation

Supported simulation types:

- Constrained optimization. See `enerzyme/config/opt.yaml`
- Constrained flexible scan on the distance between two atoms. See `enerzyme/config/scan.yaml`
- Constrained Langevin MD. See `enerzyme/config/nvt_md.yaml`
- NEB. See `enerzyme/config/neb.yaml`
- Enhanced sampling with plumed. See `enerzyme/config/plumed.yaml`. (Requires py-plumed)

```bash
enerzyme simulate -c <simulation configuration yaml file> -o <output directory> -m <model directory> -mc <model configuration yaml file>
```

Enerzyme reads the `<model directory>` for the model configuration, load the models, do simulation, and report the results in the `<output directory>`.

### Fragment Extraction

Extract fragments based on local uncertainty from the prediction

```bash
enerzyme extract -c <extraction configuration yaml file> -o <output directory> -m <model directory> -mc <model configuration yaml file>
```

Please see `enerzyme/config/extract.yaml` for details.

### Data annotation

Label molecules with energies, forces and dipoles from QM calculation. Please get your QM engine's environment prepared first.

```bash
enerzyme annotate -c <configuration yaml file> -o <output directory> -t <temporary directory> -s <start index> -e <end index>
```

Please see `enerzyme/config/annotate.yaml` for details.

### Bond order assignment

Guess bond orders from pdb file. Compatible with [QuantumPDB](https://github.com/davidkastner/quantumPDB), where the pdb file should be the output of cluster building and the template sdf file should be ligands.sdf.

```bash
enerzyme bond -p <pdb file> -m <output mol file> -i <output image file> -t <template sdf file>
```

### Server mode

Open a server that respond to requests for prediction. It is more powerful to be combined with the [Enerzymette workflow manager](https://github.com/Benzoin96485/Enerzymette).

```bash
enerzyme listen -c <server configuration yaml file> -m <model directory> -o <output directory> -b <bind address> -mc <model configuration yaml file>
```

### Client mode

Send requests to the server for prediction.

```bash
enerzyme request -u <server url> -f <input file format> -i <input file> -k <model key>
```

### Copyright

Copyright (c) 2024-2026, Weiliang Luo, Kulik Group, MIT


#### Acknowledgements
 
Project based on the 
[Computational Molecular Science Python Cookiecutter](https://github.com/molssi/cookiecutter-cms) version 1.11.
