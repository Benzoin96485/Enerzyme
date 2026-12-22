"""Electronic state must follow molecule labels under arbitrary atom permutations."""

import pytest
import torch

from enerzyme.models.layers.electron_embedding import ElectronicEmbedding, NonlinearElectronicEmbedding


@pytest.mark.parametrize("layer_type", [ElectronicEmbedding, NonlinearElectronicEmbedding])
@pytest.mark.parametrize("attribute", ["charge", "spin"])
def test_electronic_state_uses_molecule_labels_even_when_totals_are_absent(layer_type, attribute):
    torch.manual_seed(23)
    layer = layer_type(4, 1, attribute=attribute).double()
    # Exercise the actual queries and keys even when the default residual is dormant.
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.normal_(std=0.35)
    x = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    group = torch.tensor([0, 0, 1, 2, 2])
    permutation = torch.tensor([4, 2, 0, 3, 1])
    key = "Q" if attribute == "charge" else "S"
    for totals in (torch.tensor([1., -2., 3.], dtype=x.dtype), None):
        expected = layer.get_electron_embedding(
            x, batch_seg=group, **{key: totals if totals is not None else x.new_zeros(3)}
        )
        result = layer.get_electron_embedding(x[permutation], batch_seg=group[permutation], **{key: totals})
        torch.testing.assert_close(result, expected[permutation])
        dx, = torch.autograd.grad(expected.square().sum(), x)
        dy, = torch.autograd.grad(result.square().sum(), x)
        torch.testing.assert_close(dx, dy)
    assert layer.get_electron_embedding(x[:0], batch_seg=group[:0]).shape == (0, 4)


def test_negative_electronic_logits_are_independent_of_other_molecules():
    layer = NonlinearElectronicEmbedding(2, 0).double()
    # Isolate the softmax with a nonzero value and two very negative logits.
    layer.resblock_k = layer.resblock_v = torch.nn.Identity()
    with torch.no_grad():
        layer.linear_q.weight.copy_(torch.eye(2))
        layer.featurize_k.bias.zero_()
        layer.featurize_k.weight.fill_(1)
        layer.featurize_v.weight.fill_(1)
    x = torch.tensor([[-80., -81.], [-81., -81.], [1., 1.]], dtype=torch.double, requires_grad=True)
    batch = torch.tensor([0, 0, 1])
    charge = x.new_ones(2)
    alone = layer.get_electron_embedding(x[:2], Q=charge[:1])
    assert alone.sum() > 1
    for mask in (None, torch.nn.functional.one_hot(batch).T):
        together = layer.get_electron_embedding(x, Q=charge, batch_seg=batch, mask=mask)
        torch.testing.assert_close(together[:2], alone)
        torch.testing.assert_close(torch.autograd.grad(together[0, 0], x)[0],
                                   torch.autograd.grad(alone[0, 0], x, retain_graph=True)[0])
