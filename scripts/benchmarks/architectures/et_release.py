"""The published TorchMD-ET MD17 aspirin weights on the shared vector benchmark."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
import yaml

from enerzyme.models.layers._base_layer import BaseFFLayer
from . import references, vector_reference as vector

ZIP_SHA256 = "2d1ef3f2783bca05b6281ea3524736a3f6d76b26ba1fcc8c416bbfabddb83ee5"
CKPT = "epoch=2139-val_loss=0.2543-test_loss=0.2317.ckpt"
CKPT_SHA256 = "08f1e23127f896f295afc467dbb0fdee276382f34992c68f9f61d5e9481fc0fb"


class _Key:
    def __new__(cls, *args, **kwargs):
        raise ValueError("Only callback names as dictionary keys are expected.")


class EarlyStopping(_Key):
    __module__ = "pytorch_lightning.callbacks.early_stopping"


class ModelCheckpoint(_Key):
    __module__ = "pytorch_lightning.callbacks.model_checkpoint"


def extract(archive):
    with Path(archive).open("rb") as stream:
        raw = stream.read(13885880 + 1)
    if sha256(raw).hexdigest() != ZIP_SHA256:
        raise ValueError("expected the pinned https://pub.htmd.org/et-md17.zip")
    with ZipFile(BytesIO(raw)) as z:
        payload = z.read(CKPT)
        hp = yaml.safe_load(z.read('hparams.yaml'))
    if sha256(payload).hexdigest() != CKPT_SHA256:
        raise ValueError("unexpected checkpoint")
    # Legacy Lightning class names occur only as keys. Never import the classes.
    with torch.serialization.safe_globals([EarlyStopping, ModelCheckpoint]):
        data = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if set(data["callbacks"]) != {EarlyStopping, ModelCheckpoint}:
        raise ValueError("unexpected legacy metadata")
    if data["hyper_parameters"] != hp:
        raise ValueError("hparams.yaml differs from checkpoint")
    return data["hyper_parameters"], data["state_dict"]


class _Affine(BaseFFLayer):
    """The publisher scales Ea before reduction, then shifts each E once."""
    def __init__(self, key, constant):
        super().__init__(input_fields={key}, output_fields={key})
        self.key = key
        self.register_buffer("constant", constant.detach().clone())

    def get_output(self, **values):
        y = values[self.key]
        return {self.key: y * self.constant if self.key == "Ea" else y + self.constant}


class AspirinRelease:
    """Reproduce the publisher's scale before reduction and its offset afterwards."""

    sha256 = ZIP_SHA256
    cutoff = 5.
    # The energy EMA coefficient is .05. Its history is detached.
    loss_weights = {"E": .01, "Fa": .8}

    def __init__(self, archive, *, centered=False):
        self.config, raw = extract(archive)
        self.centered = centered
        self.state = {k.removeprefix("model.").replace(".update_net.", ".update_net.layers."): v
                      for k, v in raw.items()}
        if len(self.state) != 109 or not all(torch.isfinite(p).all() for p in self.state.values()):
            raise ValueError("unexpected publisher state")
        self.mean = float(self.state["mean"])

    @vector._default(torch.float32)
    def reference(self):
        with vector._graph_import("torchmdnet.extensions", get_neighbor_pairs_kernel=references.missing,
                                  is_current_stream_capturing=torch.cuda.is_current_stream_capturing):
            from torchmdnet.models.model import create_model

        config = dict(self.config)
        model = create_model(config, mean=self.state["mean"].clone(), std=self.state["std"].clone())
        model.load_state_dict(self.state, strict=True)
        if config["vector_cutoff"] is not False:
            raise ValueError("the compatibility default changed")
        if self.centered:
            model.mean.zero_()
        return model

    @staticmethod
    def convert(ref, backend):
        net = vector.build("et", backend, release=True).to(ref.mean)
        pair = nn.ModuleList([ref.representation_model, ref.output_model])
        convert_gradients = vector.transfer("et", pair, net)
        net.post_sequence.insert(1, _Affine("Ea", ref.std))
        net.post_sequence.insert(3, _Affine("E", ref.mean))

        def pullback(grads):
            labels = ("representation_model", "output_model")
            return {labels[int(k[0])] + k[1:]: g for k, g in convert_gradients(grads).items()}

        return net, pullback

    def labels(self, data, positions):
        energies = np.asarray(data["E"], dtype=np.float32)
        forces = np.asarray(data["F"], dtype=np.float32)
        if (energies.shape not in ((len(positions),), (len(positions), 1)) or forces.shape != positions.shape
                or not np.isfinite(energies).all() or not np.isfinite(forces).all()):
            raise ValueError("Expected one finite E and matching F for each MD17 frame.")
        # The training archive first rounds the labels to float32. Keep those
        # exact labels even in the centered and widened cross-checks.
        energies = energies.reshape(-1, 1)
        if self.centered:
            energies = energies.astype(np.float64) - self.mean
        return energies, forces
