"""Check the fixed branch and construct node and edge jets for interpreted recipes."""

from e3nn.o3 import Irreps
import torch
from torch import nn

from enerzyme.models.layers.atom_embedding import RandomAtomEmbedding
from enerzyme.models.layers.geometry import DistanceLayer, RangeSeparationLayer
from enerzyme.models.layers.gradient import ForceLayer
from enerzyme.models.layers.rbf import BernsteinRBFLayer, GaussianRBFLayer
from enerzyme.models.layers.readout import SimpleReadout
from enerzyme.models.layers.reduce import EnergyReduceLayer
from enerzyme.models.mp.basis.envelope import Envelope, cosine_transition
from enerzyme.models.mp.equivariant.rotation import SO3RotationFused
from enerzyme.models.mp.equivariant.rotation.wigner_jd import _Jd
from enerzyme.models.mp.fusion import _active
from enerzyme.models.mp.nn.mlp import DenseLayer
from enerzyme.models.mp.recipe.core import _FeatureOutputs, _RecipeEmbed
from enerzyme.models.mp.recipe.model_symmetry import _standard

from .frames import jd_residual
from .jets import constant, zeros
from .network import array, geometry, seed


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _layers(model, *, coordinates=False):
    pre = tuple(model.pre_sequence)
    post = tuple(model.post_sequence)
    radial = BernsteinRBFLayer if coordinates else GaussianRBFLayer
    require(tuple(map(type, pre)) == (DistanceLayer, RangeSeparationLayer, radial, RandomAtomEmbedding)
            and tuple(map(type, post)) == (SimpleReadout, EnergyReduceLayer, ForceLayer),
            f"Expected distances, range, {radial.__name__}, embeddings, dense energies, sum and forces.")
    distance, select, basis, atoms = pre
    readout, reduce, force = post
    require(all(_active(model, layer) for layer in (*pre, *post)),
            "Expected active layers in the selected evaluation branch.")
    require(distance._input_fields == {"Ra", "idx_i", "idx_j", "offsets"}
            and distance._output_fields == {"Dij", "vij"}
            and select._input_fields == {"Dij_lr", "idx_i_lr", "idx_j_lr", "vij_lr"}
            and select._output_fields == {"Dij_sr", "idx_i_sr", "idx_j_sr", "vij_sr", "cutoff_values_sr"}
            and basis._input_fields == ({"Dij_sr", "cutoff_values_sr"} if coordinates else {"Dij_sr"})
            and basis._output_fields == {"rbf"} and atoms._input_fields == {"Za"}
            and atoms._output_fields == {"atom_embedding"} and "atom_feature" in model._output_fields
            and readout._input_fields == {"atom_feature"} and readout._output_fields == {"Ea"}
            and reduce._input_fields == {"Ea", "N", "Za", "batch_seg"} and reduce._output_fields == {"E", "Ea"}
            and force._input_fields == {"E", "Ra"} and force._output_fields == {"Fa"},
            "Unexpected fields in the embedding, readout or force layers.")
    for layer in (model, *pre, *post):
        rename = {k: v for k, v in layer._name_mapping.items() if k != v}
        expected = {}
        if layer is distance:
            expected = dict(Dij="Dij_lr", vij="vij_lr")
        elif layer is select:
            expected = dict(idx_i_lr="idx_i", idx_j_lr="idx_j")
        require(rename == expected, f"Unverified field mapping for {type(layer).__name__}.")
    spec = model.recipe_spec
    require(all(not m.training and _standard(m) for m in model.modules()), "Use an uninstrumented eval model.")
    require(all(t.device.type == "cpu" and (not t.is_floating_point() or
                (t.dtype == torch.float64 and torch.isfinite(t).all()))
                for t in (*model.parameters(), *model.buffers())), "Expected finite CPU double constants.")
    if coordinates:
        # A precomputed window takes precedence over the basis' fallback cutoff.
        require(select.cutoff_fn is None or (select.cutoff_fn is cosine_transition and select.cuton == 0),
                "The Bernstein basis requires the cosine range window from zero.")
        require(basis.apply_cutoff_fn and basis.cutoff_fn is cosine_transition and basis.cutoff_sr == spec["cutoff"]
                and getattr(basis, "cuton", 0) == 0 and basis.n.tolist() == list(reversed(range(basis.num_rbf)))
                and basis.v.tolist() == list(range(basis.num_rbf)), "Unexpected Bernstein basis.")
    else:
        require(basis.flavor == "SchNet" and not basis.apply_cutoff_fn and not basis.use_fused_rbf
                and basis.basis_width_scalar is None, "Unexpected Gaussian basis.")
    require(distance._with_vector and not select.include_self and select.cutoff_sr == spec["cutoff"]
            and type(atoms.embedding) is nn.Embedding
            and atoms.embedding.max_norm is None, "Unexpected radial or embedding conventions.")
    require(type(model.embed) is _RecipeEmbed and model.embed.field == "atom_embedding"
            and not model.embed.add_fields and not model.embed.isolated_references
            and type(model.head) is _FeatureOutputs and model.head.source == "scalar"
            and model.head.output_mode == "feature" and model.head.scalar_field == "atom_feature"
            and model.head.flat_layout is None and all(k != "atom_feature" for k, *_ in model.head.outputs),
            "Expected a direct embedding and final scalar feature.")
    require(readout.head_type == "dense" and readout.ordered_output_fields == ["Ea"]
            and type(readout.head) is DenseLayer and readout.head.activation_fn is None
            and (readout.feature_irreps is None or
                 Irreps(readout.feature_irreps).simplify() == Irreps(f"{readout.head.weight.shape[1]}x0e"))
            and readout.head.shallow_ensemble_size == 1 and not reduce.include_affines
            and getattr(reduce, "atomic_scale", None) is None and getattr(reduce, "molecular_shift", None) is None
            and reduce.accumulation_precision == "native", "Expected one affine readout and plain atom sum.")
    return basis, atoms, readout.head


def _frame(model):
    spec = model.recipe_spec
    frame, = model.requires.rotations
    require(spec["edge_convention"] == model.requires.edge_convention == "swap"
            and frame.edge_sign == spec["sphere"]["edge_sign"] in (-1, 1),
            "Expected swapped endpoints and a matching edge sign.")
    backend = frame.backend
    require(type(backend) is SO3RotationFused and frame.lmax == frame.mmax == 2
            and backend.cartesian is None and not backend.use_rotation_mask
            and torch.equal(backend.wigner_index_to_m_array, torch.eye(9)[[0, 2, 6, 3, 7, 1, 5, 8, 4]])
            and torch.all(backend.wigner_inv_rescale == 1), "Different Wigner chart, layout or inverse gain.")
    for block in model.blocks:
        w = block.window
        require((block.frame is None or block.frame == frame)
                and (not block.needs_window or
                     (type(w) is Envelope and w.kind == "polynomial_p" and w.c3 is None
                      and w.exponent == spec.get("window_exponent") and w.cutoff == spec["cutoff"])),
                "Inconsistent moving frame or radial window.")
    return jd_residual(_Jd[1].numpy(), _Jd[2].numpy()), frame.edge_sign


class Graph:
    """One fixed set of directed edges. Offsets rotate with the geometry."""

    def __init__(self, model, data, *, orientation=None):
        coordinates = "sphc" in model.recipe_spec
        basis, atoms, self.readout = _layers(model, coordinates=coordinates)
        scalars = {"Q", "S"} & data.keys()
        require(set(data) - scalars == {"Ra", "Za", "idx_i", "idx_j", "offsets", "batch_seg", "N"},
                "Unsupported input fields or external frame/window override.")
        # _layers restricts the shell to a bare atom lookup and a scalar
        # head. Only allow fixed graph scalars that the core cannot read.
        if scalars:
            require(scalars.isdisjoint((*model.requires.fields, *model.requires.optional_fields))
                    and all(torch.is_tensor(data[k]) and data[k].shape == (1,)
                            and data[k].dtype == torch.double and data[k].device.type == "cpu"
                            and torch.isfinite(data[k]).all() for k in scalars),
                    "Expected unused, finite charge and spin metadata.")
        species, pos, offsets = data["Za"], data["Ra"], data["offsets"]
        src, dst = data["idx_i"], data["idx_j"]
        n = species.numel()
        require(n > 1 and data["N"] == [n] and data["batch_seg"].shape == (n,) and not data["batch_seg"].any()
                and species.shape == (n,) and src.ndim == 1 and src.shape == dst.shape
                and all(t.dtype == torch.long for t in (species, src, dst, data["batch_seg"]))
                and 0 <= species.min() and species.max() < atoms.embedding.num_embeddings
                and all(0 <= k < n for k in (*src.tolist(), *dst.tolist())), "Invalid single-graph indices.")
        require(pos.shape == (n, 3) and offsets.shape == (len(src), 3)
                and all(t.dtype == torch.double and t.device.type == "cpu" and torch.isfinite(t).all()
                        for t in (pos, offsets)), "Invalid positions or image offsets.")
        self.species = species.tolist()
        self.fixed_pose = orientation is not None
        xyz, shifts = array(pos), array(offsets)
        if self.fixed_pose:
            xyz, shifts = xyz @ orientation, shifts @ orientation
        self.pos = xyz
        self.dim = xyz.size
        x = [constant(array(atoms.weight[z]), self.dim) for z in self.species]
        self.initial = dict(x=x)
        self.windows, self.rbfs, self.fixed = [], [], {}
        self.incoming = [[] for _ in range(n)]
        if coordinates:
            from .sphc import coordinate_inputs
            self.senders, self.receivers = dst.tolist(), src.tolist()
            coordinate_inputs(self, model, basis, shifts)
            return
        jd, edge_sign = _frame(model)
        tables = (array(_Jd[1]), array(_Jd[2])) if self.fixed_pose else None
        self.senders, self.receivers = src.tolist(), dst.tolist()
        self.frames = []
        for k, (i, j, off) in enumerate(zip(self.senders, self.receivers, shifts, strict=True)):
            require(i != j, "Self edges are outside the frame domain.")
            frame, window, rbf = geometry(xyz, off, i, j, basis, jd, edge_sign=edge_sign,
                                          cutoff=model.recipe_spec["cutoff"],
                                          power=model.recipe_spec.get("window_exponent"), tables=tables)
            self.incoming[j].append(k)
            self.frames.append(frame)
            self.windows.append(window)
            self.rbfs.append(rbf)
        require(all(self.incoming), "Each receiver must have a nonempty neighborhood.")
        sphere = model.embed.extra["s"]
        # _RecipeEmbed copies equal-width scalar features into degree zero.
        # A different width needs an explicit projection in the source.
        s = ([seed(v) for v in x] if sphere.width == x[0].v.size
             else [constant(zeros(sphere.shape), self.dim) for _ in x])
        self.initial["s"] = s
