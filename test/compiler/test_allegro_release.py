"""The pinned numerical adapter also works without NequIP or any model archive."""

import hashlib
import json
from pathlib import Path
import zipfile

import pytest
import torch

from scripts.benchmarks.architectures import allegro_release as release
from scripts.benchmarks.architectures.nequip_reference import _species


def _index(size):
    return json.loads(Path(release.__file__).with_name("allegro_storage.json").read_text())[size]


def test_release_checks_content_before_opening_any_zip(tmp_path, monkeypatch):
    path = tmp_path / "fake.nequip.zip"
    with path.open("wb") as stream:
        stream.truncate(11969874)
    with pytest.raises(ValueError, match="SHA-256"):
        release.AllegroRelease(path)
    # Synthetic, pinned, numeric storage only. Reading these tensors must
    # neither require nor deserialize a packaged Python model.
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("fixture/model/eager_model.pkl", b"not a pickle")
        for _, number, kind, shape in _index("S"):
            width = {"f": torch.float32, "d": torch.float64}[kind]
            storage = torch.full(shape, number, dtype=width).numpy().tobytes()
            archive.writestr(f"fixture/.data/{number}.storage", storage)
    # Pad the beginning rather than the ZIP trailer so that the index
    # stays discoverable in the last 64 KiB.
    payload = path.read_bytes()
    path.write_bytes(bytes(11969874 - len(payload)) + payload)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(release._RELEASES, digest, ("S", "test"))
    _, _, _, tensors = release._storage(path)
    for key, number, kind, shape in _index("S"):
        assert tensors[key].shape == torch.Size(shape)
        assert tensors[key].dtype == (torch.float64 if kind == "d" else torch.float32)
        assert (tensors[key] == number).all()


@pytest.mark.parametrize("size, radius, depth, parameters", [("S", 5., 3, 1396940), ("L", 7., 4, 9723084)])
def test_oam_mapping_copies_every_layer_and_reindexes_sparse_species(size, radius, depth, parameters, monkeypatch):
    # Encoded row/column numbers distinguish channel order, transpose
    # and normalization. The species table jumps from Bi to Ac.
    state = {}
    for name, number, kind, shape in _index(size):
        dtype = torch.float64 if kind == "d" else torch.float32
        state[name] = torch.full(shape, number / 100., dtype=dtype)
    state["model.edge_norm._rmax_recip"].fill_(1 / radius)
    shift = state["model.per_type_energy_scale_shift.shifts"]
    shift[:, 0] = torch.arange(len(shift))
    tp = state["model.allegro.tps.0.weights"]
    tp[:] = torch.arange(tp.numel()).view_as(tp)
    last = f"model.allegro.latents.{depth - 1}.mlp.{4 if size == 'L' else 2}"
    state[last + ".weight"][0, 1] = 3.
    state[last + ".alpha"].fill_(.5)
    monkeypatch.setattr(release, "_storage", lambda _: (size, "test", "digest", state))
    published = release.AllegroRelease(None)
    with pytest.raises(ValueError, match="unknown Z"):
        published.validate([1, 84])
    assert published.cutoff == radius
    assert published.params["avg_num_neighbors"] == (1295.2495 if size == "S" else 9986.)
    assert published.options["BesselRBF"]["polynomial_p"] == 8
    assert published.options["EdgeEnergyReduce"]["pair_symmetry"] is True
    assert published.options["Core"]["parity"] is False
    for invalid in (14, [True], [14.0], torch.tensor([[1]])):
        with pytest.raises(ValueError, match="integer atomic numbers"):
            published.validate(invalid)
    model = published.model(torch.tensor([1, 83, 89, 94]))
    # Validation must also survive reuse on another system. Padded
    # rows must not silently contribute, even without any neighbor.
    pair = model.pre_sequence[3]
    empty = torch.empty(0, dtype=torch.long)
    assert "_species_mask" not in pair.state_dict()
    for z in (0, -1, 84, 88, 95):
        with pytest.raises(ValueError, match="allowed_Za"):
            model(dict(Ra=torch.zeros(1, 3, dtype=torch.float64, requires_grad=True), Za=torch.tensor([z]),
                       N=torch.tensor([1]), batch_seg=torch.tensor([0]), idx_i=empty, idx_j=empty))
    assert model.precision_input_dtype == torch.float64
    assert model.pre_sequence[2].bessel_weights.dtype == torch.float64
    assert model.post_sequence[2].shifts["Ea"].dtype == torch.float64
    assert model.post_sequence[2].shifts["Ea"][[1, 83, 89, 94]].tolist() == [0, 82, 83, 88]
    assert model.post_sequence[2].order == "scale_then_shift"
    assert len(model.blocks) == depth
    assert model.blocks[-1].latent.net[-1].weight[1, 0].item() == 1.5
    assert torch.equal(model.blocks[0].product.tp.weight, tp.T.flatten())
    # Padded rows in the two species embeddings are absent upstream.
    padding = model.pre_sequence[3].dim_edge * (model.pre_sequence[3].max_Za + 1 - len(shift))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == parameters + padding
    if size == "S":
        assert model.post_sequence[3].flavor == "lammps_metal"


def test_nequip_metadata_defines_the_order_not_the_atomic_number():
    class Atoms:
        type_names = ["Fe", "O", "Li"]

    assert _species(Atoms()) == (26, 8, 3)
    Atoms.type_names.append("Li")
    with pytest.raises(ValueError, match="unique"):
        _species(Atoms())
