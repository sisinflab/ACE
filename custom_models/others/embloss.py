import torch
from torch import nn, Tensor


class EmbLoss(nn.Module):

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        if reduction not in ["mean", "sum"]:
            raise ValueError(
                f"Invalid reduction type: {reduction}. Supported: 'mean', 'sum'."
            )
        self.reduction = reduction

    def forward(self, *embeddings: Tensor) -> Tensor:
        # Edge case: No embedding passed
        if not embeddings:
            return torch.tensor(0.0)

        # PyTorch will handle the casting to Tensor
        l2_reg = torch.tensor(0.0, device=embeddings[0].device)
        for emb in embeddings:
            l2_reg = l2_reg + emb.pow(2).sum()

        # Scale by 1/2 (standard convention in RecSys)
        l2_reg = 0.5 * l2_reg

        if self.reduction == "mean":
            batch_size = embeddings[0].size(0)
            return l2_reg / batch_size
        return l2_reg