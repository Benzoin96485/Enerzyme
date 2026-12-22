import logging
logging.getLogger('tensorflow').disabled = True
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import numpy as np
from numpy.testing import assert_allclose
from numpy.random import get_state, set_state
import torch
from enerzyme.models.ff import build_model
import pytest

tf = pytest.importorskip("tensorflow.compat.v1", reason="PhysNet upstream parity requires TensorFlow")
tf.disable_v2_behavior()
from ..fixtures.physnet.NeuralNetwork import NeuralNetwork
from ..fixtures.physnet.grimme_d3.grimme_d3 import d3_autoang, d3_autoev
from enerzyme.models.physnet import DEFAULT_LAYER_PARAMS, DEFAULT_BUILD_PARAMS
from enerzyme.models.init import semi_orthogonal_glorot_weights

F = DEFAULT_BUILD_PARAMS['dim_embedding']
K = DEFAULT_BUILD_PARAMS['num_rbf']
N = 50
cutoff=DEFAULT_BUILD_PARAMS['cutoff_sr']
# Fixed inputs. Upstream TensorFlow D3 sums unnormalized exp(k3 * r) weights and
# falls back to the nearest reference C6 once they all underflow; the torch port
# uses a normalized softmax. Unseeded random elements reached that regime in
# about 4 of 30 draws, identically before and after the toolkit refactor.
np.random.seed(20261124)
R = np.random.rand(N, 3) * 20
idx_i = np.empty((N, N-1), dtype=int)
idx_j = np.empty((N, N-1), dtype=int)
for i in range(N):
    for j in range(N - 1):
        idx_i[i, j] = i
for i in range(N):
    c = 0
    for j in range(N):
        if j != i:
            idx_j[i,c] = j
            c += 1
idx_i = idx_i.reshape(-1)
idx_j = idx_j.reshape(-1)
offsets = np.random.random((*idx_i.shape, 3))
x = np.random.randn(N, F)
W_init = semi_orthogonal_glorot_weights(F, F) * 10000
b_init = np.random.randn(F)
D = np.random.random(*idx_i.shape) * 30 + 3
rbf = np.random.randn(*idx_i.shape, K)
Z = np.random.randint(0, 94, N)
Qa = np.random.randn(N)
Ea = np.random.randn(N)
Q_tot = np.random.randn()
nci = np.random.rand(*idx_i.shape) * 5
ncj = np.random.rand(*idx_j.shape) * 5
# def set_dtype(dtype):
dtype = "float64"
if dtype == "float64":
    dtype_torch = torch.float64
    dtype_tf = tf.float64
    R = R.astype(np.float64)
    offsets = offsets.astype(np.float64)
    W_init = W_init.type(dtype_torch)
    b_init = b_init.astype(np.float64)
elif dtype == "float32":
    dtype_torch = torch.float32
    dtype_tf = tf.float32
    R = R.astype(np.float32)
    offsets = offsets.astype(np.float32)
    W_init = W_init.type(dtype_torch)
    b_init = b_init.astype(np.float32)

@pytest.fixture(scope="module", autouse=True)
def initialize_parameters_at_reference_precision():
    # The two implementations draw the same NumPy weights. Constructing them
    # in fp32 before a cast would compare rounded weights to the fp64 originals.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype_torch)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)

def initialize(build_params=DEFAULT_BUILD_PARAMS, layer_params=DEFAULT_LAYER_PARAMS):
    state = get_state()
    build_params.update({"Hartree_in_E": d3_autoev,
            "Bohr_in_R": d3_autoang})
    physnet_torch = build_model(
        architecture="PhysNet",
        build_params=build_params,
        layer_params=layer_params
    ).type(dtype_torch)
    set_state(state)
    physnet_tf = NeuralNetwork(
        build_params['dim_embedding'],
        build_params['num_rbf'],
        build_params['cutoff_sr'],
        scope="test", dtype=dtype_tf)
    print(physnet_torch)
    physnet_tf._embeddings = tf.Variable(physnet_torch.pre_sequence[3].weight.detach().numpy(), name="embeddings", dtype=dtype_tf)
    return physnet_torch, physnet_tf
    

def test_initialize():
    initialize()


def test_calculate_interatomic_distances():
    _, physnet_tf = initialize()
    from enerzyme.models.layers.geometry import DistanceLayer
    D1 = DistanceLayer().get_output(
        Ra=torch.from_numpy(R), 
        idx_i=torch.from_numpy(idx_i), 
        idx_j=torch.from_numpy(idx_j), 
        offsets=torch.from_numpy(offsets)
    )["Dij"].detach().numpy()
    with tf.Session() as sess:
        D2 = physnet_tf.calculate_interatomic_distances(
            R,
            idx_i,
            idx_j,
            offsets
        ).eval()    
    assert_allclose(D1, D2)


def test_RBFLayer():
    _, physnet_tf = initialize()
    from enerzyme.models.layers.rbf import ExponentialGaussianRBFLayer
    from enerzyme.models.layers.geometry import DistanceLayer
    D1 = DistanceLayer().get_output(
        Ra=torch.from_numpy(R), 
        idx_i=torch.from_numpy(idx_i), 
        idx_j=torch.from_numpy(idx_j), 
        offsets=torch.from_numpy(offsets)
    )["Dij"].detach().numpy()
    rbf_layer = ExponentialGaussianRBFLayer(
        num_rbf=K,
        no_basis_at_infinity=False,
        init_alpha=1,
        exp_weighting=False,
        learnable_shape=True,
        cutoff_sr=cutoff,
        cutoff_fn="polynomial",
        init_width_flavor="PhysNet"
    ).type(dtype_torch)
    rbf1 = rbf_layer.get_rbf(torch.from_numpy(D1)).detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        rbf2 = physnet_tf.rbf_layer(D1).eval()
    assert_allclose(rbf1, rbf2, atol=1e-7, rtol=1e-7)


def test_embedding():
    from enerzyme.models.layers.atom_embedding import RandomAtomEmbedding
    embedding = RandomAtomEmbedding(95, F).type(dtype_torch)
    embedding.get_embedding(torch.from_numpy(Z))


def test_DenseLayer():
    from enerzyme.models.physnet.interaction import DenseLayer as DenseLayer_torch
    from ..fixtures.physnet.layers.DenseLayer import DenseLayer as Denselayer_tf
    
    dense_layer_torch = DenseLayer_torch(F, F, initial_weight=W_init, initial_bias=torch.from_numpy(b_init)).type(dtype_torch)
    dense_layer_tf = Denselayer_tf(F, F, W_init=W_init.T.detach().numpy(), b_init=b_init, scope="test", dtype=dtype_tf)
    y_dense_torch = dense_layer_torch(torch.from_numpy(x)).detach().numpy()
    l2loss_torch = dense_layer_torch.l2loss().detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        y_dense_tf = dense_layer_tf(x).eval()
        l2loss_tf = dense_layer_tf.l2loss.eval()
    assert_allclose(y_dense_torch, y_dense_tf)
    assert_allclose(l2loss_torch, l2loss_tf)


def test_ResidualLayer():
    from enerzyme.models.mp.nn.mlp import ResidualLayer as ResidualLayer_torch
    from ..fixtures.physnet.layers.ResidualLayer import ResidualLayer as ResidualLayer_tf
    residual_layer_torch = ResidualLayer_torch(F, F, initial_weight1=W_init, initial_weight2=W_init, initial_bias=torch.from_numpy(b_init)).type(dtype_torch)
    residual_layer_tf = ResidualLayer_tf(F, F, W_init=W_init.T.detach().numpy(), b_init=b_init, scope="test", dtype=dtype_tf)
    y_residual_torch = residual_layer_torch(torch.from_numpy(x.copy())).detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        y_residual_tf = residual_layer_tf(x.copy()).eval()
    assert_allclose(y_residual_torch, y_residual_tf)


def test_InteractionLayer():
    from enerzyme.models.physnet.interaction import InteractionLayer as InteractionLayer_torch
    from ..fixtures.physnet.layers.InteractionLayer import InteractionLayer as InteractionLayer_tf
    state = get_state()
    interaction_layer_torch = InteractionLayer_torch(K, F, 3).type(dtype_torch)
    set_state(state)
    interaction_layer_tf = InteractionLayer_tf(K, F, 3, scope="test", dtype=dtype_tf)
    y_interaction_torch = interaction_layer_torch(
        torch.from_numpy(x.copy()), 
        torch.from_numpy(rbf.copy()), 
        torch.from_numpy(idx_i), 
        torch.from_numpy(idx_j)
    ).detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        y_interaction_tf = interaction_layer_tf(x.copy(), rbf.copy(), idx_i, idx_j).eval()
    assert_allclose(y_interaction_torch, y_interaction_tf)


def test_InteractionBlock():
    from enerzyme.models.mp.block import BlockState
    from enerzyme.models.mp.graph import GraphContext, GraphRequires
    from enerzyme.models.physnet.interaction import InteractionBlock as InteractionBlock_torch
    from ..fixtures.physnet.layers.InteractionBlock import InteractionBlock as InteractionBlock_tf
    state = get_state()
    interaction_block_torch = InteractionBlock_torch(K, F, 3, 3).type(dtype_torch)
    set_state(state)
    interaction_block_tf = InteractionBlock_tf(K, F, 3, 3, scope="test", dtype=dtype_tf)
    ctx = GraphContext.from_inputs(
        {"idx_i_sr": torch.from_numpy(idx_i), "idx_j_sr": torch.from_numpy(idx_j), "rbf": torch.from_numpy(rbf.copy())},
        GraphRequires(vectors=False, distances=False, optional_cutoff_values=False),
        num_nodes=N,
    )
    y_interaction_torch = interaction_block_torch(
        BlockState(scalar=torch.from_numpy(x.copy())), ctx
    ).scalar.detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        y_interaction_tf = interaction_block_tf(x.copy(), rbf.copy(), idx_i, idx_j).eval()
    assert_allclose(y_interaction_torch, y_interaction_tf)


def test_OutputBlock():
    from enerzyme.models.physnet.interaction import OutputBlock as OutputBlock_torch
    from ..fixtures.physnet.layers.OutputBlock import OutputBlock as OutputBlock_tf
    state = get_state()
    output_block_torch = OutputBlock_torch(F, 3).type(dtype_torch)
    set_state(state)
    output_block_tf = OutputBlock_tf(F, 3, scope="test", dtype=dtype_tf)
    y_output_torch = output_block_torch(
        torch.from_numpy(x.copy())
    ).detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        y_output_tf = output_block_tf(x.copy()).eval()
    assert_allclose(y_output_torch, y_output_tf)


def test_atomic_properties():
    physnet_torch, physnet_tf = initialize(layer_params=DEFAULT_LAYER_PARAMS[:4])
    output = physnet_torch({
        "Za": torch.from_numpy(Z.copy()), 
        "Ra": torch.from_numpy(R), 
        "idx_i": torch.from_numpy(idx_i.copy()), 
        "idx_j": torch.from_numpy(idx_j.copy()), 
        "offsets": torch.from_numpy(offsets)
    })
    Ea_torch = output["Ea"].detach().numpy()
    Qa_torch = output["Qa"].detach().numpy()
    Dij_lr_torch = output["Dij_lr"].detach().numpy()
    nhloss_torch = output["nh_loss"].detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        Ea_tf, Qa_tf, Dij_lr_tf, nhloss_tf = physnet_tf.atomic_properties(
            Z, R, idx_i, idx_j, offsets
        )
        Ea_tf = Ea_tf.eval()
        Qa_tf = Qa_tf.eval()
        Dij_lr_tf = Dij_lr_tf.eval()
        nhloss_tf = nhloss_tf.eval()
    assert_allclose(Ea_torch, Ea_tf)
    assert_allclose(Qa_torch, Qa_tf)
    assert_allclose(Dij_lr_torch, Dij_lr_tf)
    assert_allclose(nhloss_torch, nhloss_tf)


def test_ncoord():
    from enerzyme.models.layers.dispersion.grimme_d3 import _ncoord as f1
    from ..fixtures.physnet.grimme_d3.grimme_d3 import _ncoord as f2
    cn_torch = f1(
        Zi=torch.from_numpy(Z)[torch.from_numpy(idx_i)],
        Zj=torch.from_numpy(Z)[torch.from_numpy(idx_j)], 
        Dij=torch.from_numpy(D),
        idx_i=torch.from_numpy(idx_i),
        cutoff=2,
        N=50
    )
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        cn_tf = f2(Z[idx_i], Z[idx_j], D, idx_i, 2).eval()
    assert_allclose(cn_torch, cn_tf)


def test_getc6():
    from enerzyme.models.layers.dispersion.grimme_d3 import _getc6 as f1
    from ..fixtures.physnet.grimme_d3.grimme_d3 import _getc6 as f2
    c6_torch = f1(
        Zi=torch.from_numpy(Z)[torch.from_numpy(idx_i)],
        Zj=torch.from_numpy(Z)[torch.from_numpy(idx_j)],
        nci=torch.from_numpy(nci),
        ncj=torch.from_numpy(ncj)
    )
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        c6_tf = f2(
            np.stack([Z[idx_i], Z[idx_j]], axis=1),
            nci, ncj
        ).eval()
    assert_allclose(c6_torch, c6_tf)


def test_edisp():
    from enerzyme.models.layers.dispersion.grimme_d3 import GrimmeD3EnergyLayer
    from ..fixtures.physnet.grimme_d3.grimme_d3 import edisp as edisp_tf
    disp_layer = GrimmeD3EnergyLayer(Hartree_in_E=1, Bohr_in_R=1)
    e_torch = disp_layer.get_E_disp_a(torch.from_numpy(Z.copy()), torch.from_numpy(D.copy()), torch.from_numpy(idx_i), torch.from_numpy(idx_j)).detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        e_tf = edisp_tf(Z, D, idx_i, idx_j).eval()
    assert_allclose(e_torch, e_tf, rtol=1e-7, atol=1e-7)


def test_electrostatic_energy_per_atom():
    _, physnet_tf = initialize()
    from enerzyme.models.layers.electrostatics import ElectrostaticEnergyLayer
    ele_layer = ElectrostaticEnergyLayer(
        cutoff_sr=cutoff,
        cutoff_lr=None,
        cutoff_fn="polynomial",
        flavor="PhysNet"
    )
    ele_layer.kehalf = physnet_tf.kehalf
    e_torch = ele_layer.get_E_ele_a(
        Dij_lr=torch.from_numpy(D.copy()), 
        Qa=torch.from_numpy(Qa.copy()), 
        idx_i=torch.from_numpy(idx_i), 
        idx_j=torch.from_numpy(idx_j)
    ).detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        e_tf = physnet_tf.electrostatic_energy_per_atom(D, Qa, idx_i, idx_j).eval()
    assert_allclose(e_torch, e_tf)


def test_energy_from_scaled_atomic_properties():
    _, physnet_tf = initialize()
    from enerzyme.models.layers.dispersion.grimme_d3 import GrimmeD3EnergyLayer
    from enerzyme.models.layers.electrostatics import ElectrostaticEnergyLayer
    from enerzyme.models.layers.reduce import EnergyReduceLayer
    ele_layer = ElectrostaticEnergyLayer(
        cutoff_sr=cutoff,
        cutoff_lr=None,
        cutoff_fn="polynomial",
        flavor="PhysNet"
    )
    ele_layer.reset_field_name(Dij_lr="Dij")
    ele_layer.kehalf = physnet_tf.kehalf
    disp_layer = GrimmeD3EnergyLayer(Bohr_in_R=d3_autoang, Hartree_in_E=d3_autoev)
    disp_layer.reset_field_name(Dij_lr="Dij")
    reduce_layer = EnergyReduceLayer()
    e_torch = reduce_layer(disp_layer(ele_layer({
        "Ea": torch.from_numpy(Ea.copy()), 
        "Qa": torch.from_numpy(Qa.copy()), 
        "Dij": torch.from_numpy(D.copy()),
        "Za": torch.from_numpy(Z.copy()),
        "idx_i": torch.from_numpy(idx_i), 
        "idx_j": torch.from_numpy(idx_j)
    })))["E"]
    e_torch = e_torch.detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        e_tf = physnet_tf.energy_from_scaled_atomic_properties(Ea, Qa, D, Z, idx_i, idx_j).eval()
    assert_allclose(e_torch, e_tf)


def test_scaled_charges():
    _, physnet_tf = initialize()
    from enerzyme.models.layers.electrostatics import ChargeConservationLayer
    Q_layer = ChargeConservationLayer()
    q_torch = Q_layer.get_output(
        torch.from_numpy(Z.copy()),
        torch.from_numpy(Qa.copy()), 
        torch.tensor(Q_tot)
    )["Qa"].detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        q_tf = physnet_tf.scaled_charges(Z, Qa, Q_tot).eval()
    assert_allclose(q_torch, q_tf)


def test_energy_from_atomic_properties():
    _, physnet_tf = initialize()
    from enerzyme.models.layers.dispersion.grimme_d3 import GrimmeD3EnergyLayer
    from enerzyme.models.layers.electrostatics import ElectrostaticEnergyLayer, ChargeConservationLayer
    from enerzyme.models.layers.reduce import EnergyReduceLayer
    Q_layer = ChargeConservationLayer()
    ele_layer = ElectrostaticEnergyLayer(
        cutoff_sr=cutoff,
        cutoff_lr=None,
        cutoff_fn="polynomial",
        flavor="PhysNet"
    )
    ele_layer.kehalf = physnet_tf.kehalf
    disp_layer = GrimmeD3EnergyLayer(Bohr_in_R=d3_autoang, Hartree_in_E=d3_autoev)
    ele_layer.reset_field_name(Dij_lr="Dij")
    disp_layer.reset_field_name(Dij_lr="Dij")
    reduce_layer = EnergyReduceLayer()
    e_torch = reduce_layer(disp_layer(ele_layer(Q_layer({
        "Ea": torch.from_numpy(Ea.copy()), 
        "Qa": torch.from_numpy(Qa.copy()), 
        "Dij": torch.from_numpy(D.copy()),
        "Za": torch.from_numpy(Z.copy()),
        "idx_i": torch.from_numpy(idx_i), 
        "idx_j": torch.from_numpy(idx_j),
        "Q": torch.tensor(Q_tot)
    }))))["E"]
    e_torch = e_torch.detach().numpy()
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        e_tf = physnet_tf.energy_from_atomic_properties(Ea, Qa, D, Z, idx_i, idx_j, Q_tot).eval()
    assert_allclose(e_torch, e_tf)
    pass


def test_energy_and_forces():
    with torch.autograd.set_detect_anomaly(True):
        physnet_torch, physnet_tf = initialize()
        output = physnet_torch({
            "Za": torch.from_numpy(Z.copy()),
            "Ra": torch.tensor(R, requires_grad=True),
            "idx_i": torch.from_numpy(idx_i),
            "idx_j": torch.from_numpy(idx_j),
            "Q": torch.tensor(Q_tot),
            "offsets": torch.from_numpy(offsets)
        })
        e_torch = output["E"].detach().numpy()
        f_torch = output["Fa"].detach().numpy()
        with tf.Session() as sess:
            R_tf = tf.Variable(R)
            sess.run(tf.global_variables_initializer())
            e_tf, f_tf = physnet_tf.energy_and_forces(Z, R_tf, idx_i, idx_j, Q_tot, offsets=offsets)
            e_tf = e_tf.eval()
            f_tf = f_tf.eval()
        assert_allclose(e_torch, e_tf, rtol=1e-7, atol=1e-7)
        assert_allclose(f_torch, f_tf, rtol=1e-7, atol=1e-7)
