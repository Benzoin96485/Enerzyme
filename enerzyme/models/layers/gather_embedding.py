from typing import Dict, Set
import torch
from torch import Tensor
from . import BaseFFLayer


class GatherAtomEmbedding(BaseFFLayer):
    def __init__(self, scale_by_sqrt_count: bool = False) -> None:
        """Sum auxiliary embedding fields by name before adding the atom table.

        Args:
            scale_by_sqrt_count: If True, divide by ``sqrt(n_embeddings)``
                (SO3LR / So3krates-torch convention when charge+spin embeds
                are enabled). Default False preserves historical behaviour.
        """
        super().__init__(input_fields={}, output_fields={"atom_embedding"})
        self.scale_by_sqrt_count = scale_by_sqrt_count

    def get_relevant_input_fields(self, net_input_fields: Set[str]) -> Set[str]:
        relevant_input_fields = set()
        for field in net_input_fields:
            if field.endswith("_embedding"):
                relevant_input_fields.add(field)
        return relevant_input_fields

    def get_output(self, **relevant_input: Dict[str, Tensor]) -> Dict[str, Tensor]:
        # Discovery uses a set. Fix the order across Python processes and
        # combine small charge/spin corrections before rounding against the
        # often much larger element embedding.
        values = tuple(relevant_input[k] for k in sorted(relevant_input) if k != "atom_embedding")
        if "atom_embedding" in relevant_input:
            values += (relevant_input["atom_embedding"],)
        if (len(values) in (2, 3) and values[0].dtype in (torch.float32, torch.float64)
                and all(x.shape == values[0].shape and x.dtype == values[0].dtype for x in values[1:])):
            emb = values[0] + values[1]
            if len(values) == 3:
                emb = emb + values[2]
        else:
            emb = torch.stack(values, dim=0).sum(dim=0)
        if self.scale_by_sqrt_count:
            emb = emb / (len(values) ** 0.5)
        return {"atom_embedding": emb}
