"""One-bond DPA4 rotation witness. Run with --implementation deepmd without Enerzyme.

Use a CPU and a PyTorch build of DeePMD-kit with the SeZM namespace for
the upstream comparison. No checkpoints, datasets or training are needed.
"""

import argparse
import json
from types import SimpleNamespace

import torch


@torch.no_grad()
def probe(implementation, mmax=1):
    # A zero-depth stack with no degree mixer takes a frame-free shortcut
    # in DeePMD. Keep one residual layer and zero its learned update.
    opts = dict(lmax=2, mmax=mmax, channels=4, mixing_layers=1, n_atten_head=0, radial_so2_mode="none")
    dtype = torch.float64
    if implementation.startswith("deepmd"):
        import deepmd
        from deepmd.env import GLOBAL_CONFIG
        from deepmd.dpmodel.descriptor.dpa4_nn.so2 import SO2Convolution as ArrayConv
        from deepmd.pt.model.descriptor.sezm_nn.so2 import SO2Convolution
        from deepmd.pt.model.descriptor.sezm_nn.wignerd import WignerDCalculator

        if implementation == "deepmd.dpmodel":
            layer = ArrayConv(**opts, seed=17, trainable=True, precision="float64")
        else:
            layer = SO2Convolution(**opts, seed=17, trainable=True, dtype=dtype)
        if not layer.needs_local_frame:
            raise ValueError("DeePMD selected a frame-free path.")
        mixer = layer.so2_linears[0]
        for weight in (mixer.weight_m0, *mixer.weight_m):
            torch.as_tensor(weight).zero_()
        projections = layer.pre_focus_mix, layer.post_focus_mix
        wigner = WignerDCalculator(2, eps=0., dtype=dtype)
        gain = torch.as_tensor(layer.rotate_inv_rescale_full)
        version = GLOBAL_CONFIG.get("git_hash") or deepmd.__version__
    else:
        from enerzyme.models.dpa4.so2 import SO2Convolution
        from enerzyme.models.mp.equivariant.rotation.wigner_quaternion import WignerDCalculator

        torch.manual_seed(17)
        layer = SO2Convolution(**opts, inverse_rescale=implementation).double()
        for p in layer.so2_layers[0].parameters():
            p.zero_()
        projections = layer.pre_mix, layer.post_mix
        wigner = WignerDCalculator(2, eps=0.).double()
        gain, version = layer.inverse_gain, None
    if implementation != "deepmd.dpmodel":
        layer.eval()
    # Average identical channels, independent of initialization and matrix
    # orientation. A zero output projection would hide any rotation defect.
    for projection in (*projections, layer.radial_hidden_proj):
        if projection is not None:
            torch.as_tensor(projection.weight).fill_(.25)
            if getattr(projection, "bias", None) is not None:
                torch.as_tensor(projection.bias).zero_()

    q = torch.tensor([[1., 1., 0., 0.]], dtype=dtype)
    rotation = wigner(q / q.norm())[0][0]
    identity = torch.eye(9, dtype=dtype)
    torch.testing.assert_close(rotation.T @ rotation, identity, atol=1e-10, rtol=0.)
    x = torch.zeros(2, 9, 4, dtype=dtype)
    x[0, 6] = 1.  # the retained l=2, m=0 column
    radial = torch.ones(1, 3, 4, dtype=dtype)

    def apply(transform):
        # Rotate the source and bond by Q. The global-to-local frame
        # transforms by right multiplication with D(Q)^T.
        cache = SimpleNamespace(
            src=torch.tensor([0]), dst=torch.tensor([1]), edge_env=torch.ones(1, 1, dtype=dtype),
            inv_sqrt_deg=torch.ones(2, 1, 1, dtype=dtype), D_full=transform.T[None], Dt_full=transform[None],
            D_to_m_cache=None, Dt_from_m_cache=None,
        )
        if implementation == "deepmd.dpmodel":
            for name, value in vars(cache).items():
                if isinstance(value, torch.Tensor):
                    setattr(cache, name, value.numpy())
            return torch.as_tensor(layer.call((transform @ x).numpy(), cache, radial.numpy())[1])
        return layer(transform @ x, cache, radial)[1]

    base, moved = apply(identity), apply(rotation)
    if not base[4:].norm() > 1e-12:
        raise ValueError("Degree two is inactive. The rotation test would be vacuous.")
    # Negative control on the actual convolution. Bypassing the gain or
    # reading a different buffer would leave the degree-two message active.
    saved = gain.clone()
    try:
        gain[4:].zero_()
        null = apply(rotation)[4:].norm().item()
        if not null < 1.e-12:
            raise ValueError("The live degree-two gain did not control the message.")
    finally:
        gain.copy_(saved)
    error = (moved - rotation @ base).norm() / base.norm()
    defect = gain * rotation[:, 6] - rotation @ (gain * identity[:, 6])
    return dict(implementation=implementation, version=version, mmax=mmax, degree_two=gain[4:].tolist(),
                message_norm=base.norm().item(), zero_gain_norm=null,
                commutator=defect.norm().item(), relative_message_error=error.item())


def run(implementation):
    with torch.random.fork_rng(devices=[]):
        for mmax in (1, 2):
            yield probe(implementation, mmax)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=["deepmd", "enerzyme", "all"], default="enerzyme")
    pick = parser.parse_args().implementation
    names = ("retained", "degree") if pick != "deepmd" else ()
    if pick != "enerzyme":
        names += ("deepmd", "deepmd.dpmodel")
    for name in names:
        for row in run(name):
            print(json.dumps(row, allow_nan=False), flush=True)
