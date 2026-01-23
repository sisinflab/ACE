from typing import Any
import torch
import torch.nn.functional as F
from torch import nn, Tensor

class InfoNCELoss(nn.Module):

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, view1: Tensor, view2: Tensor, view3: Tensor, model: Any, gamma_va_coefficient: Tensor, pos_va_distance: Tensor, neg_va_distance: Tensor, uu_va_distance: Tensor, pos_cross_va_distance: Tensor) -> Tensor:

        view1 = F.normalize(view1, p=2, dim=1)
        view2 = F.normalize(view2, p=2, dim=1)
        view3 = F.normalize(view3, p=2, dim=1)
        
        pos_logits = (torch.mm(view1, view2.t()))
        
        pos_va_distance = (model.gamma * gamma_va_coefficient * pos_va_distance)
        uu_va_distance = (model.gamma * gamma_va_coefficient * uu_va_distance)
        cross_va_distance = (model.gamma * gamma_va_coefficient * pos_cross_va_distance)

        pos_logits_with_va = (pos_logits + torch.cat([uu_va_distance, cross_va_distance], dim=1)) / self.temperature

        pos_scores = torch.diag(pos_logits_with_va) 
        loss = -pos_scores + torch.logsumexp(pos_logits_with_va, dim=1)
        
        return loss.mean()
