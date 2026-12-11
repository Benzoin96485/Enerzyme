"""A mixture of linear experts with a shared bias and structure-level routing."""
import torch
from torch import nn
from torch.nn import functional as F


class LinearExperts(nn.Module):
    def __init__(self, weights, bias=None):
        super().__init__()
        if weights.ndim != 3 or (bias is not None and bias.shape != weights.shape[1:2]):
            raise ValueError("Expected expert weights [experts, out, in] and a shared bias [out]")
        self.weights = nn.Parameter(weights)
        self.bias = nn.Parameter(bias) if bias is not None else None

    def merged_weight(self, probabilities):
        if probabilities.shape != self.weights.shape[:1]:
            raise ValueError("Expected one routing coefficient per expert")
        return torch.matmul(probabilities, self.weights.flatten(1)).view(self.weights.shape[1:])

    def forward(self, features, probabilities):
        return F.linear(features, self.merged_weight(probabilities), self.bias)
