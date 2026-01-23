import torch
from torch import nn, Tensor


class FactorizationMachine(nn.Module):

    def __init__(self, reduce_sum: bool = True):
        super().__init__()
        self.reduce_sum = reduce_sum

    def forward(self, inputs: Tensor) -> Tensor:
        square_of_sum = torch.sum(inputs, dim=1) ** 2  # [batch_size, embedding_size]
        sum_of_square = torch.sum(inputs**2, dim=1)  # [batch_size, embedding_size]
        output = 0.5 * (square_of_sum - sum_of_square)

        if self.reduce_sum:
            output = torch.sum(output, dim=1, keepdim=True)  # [batch_size, 1]

        return output