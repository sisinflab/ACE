from typing import Any
import torch
from torch import nn, Tensor
from torch.nn.init import normal_
import torch.nn.functional as F
import numpy as np
from scipy.sparse import csr_matrix
import numba

from framework.recommenders.base_recommender import IterativeRecommender
from framework.data.dataset import Interactions, Sessions
from framework.utils.enums import DataLoaderType
from framework.utils.registry import model_registry

@numba.jit(nopython=True, parallel=True)
def _calc_ii_topk_numba(indptr, indices, data, beta_i, beta_j, topk, num_items):
    ii_neighbors = np.zeros((num_items, topk), dtype=np.int32)
    ii_scores = np.zeros((num_items, topk), dtype=np.float32)

    for item_id in numba.prange(num_items):
        ptr_start = indptr[item_id]
        ptr_end = indptr[item_id + 1]
        
        neighbors = indices[ptr_start : ptr_end]
        counts = data[ptr_start : ptr_end]
        
        # Calculate similarity score: beta_i * beta_j * count
        sim_score = beta_i[item_id] * beta_j[neighbors] * counts
        
        if len(sim_score) <= topk:
            sorted_idx = np.argsort(sim_score)[::-1]
            length = len(sorted_idx)
            ii_neighbors[item_id][:length] = neighbors[sorted_idx]
            ii_scores[item_id][:length] = sim_score[sorted_idx]
        else:
            unsorted_topk_idx = np.argpartition(sim_score, -topk)[-topk:]
            topk_vals = sim_score[unsorted_topk_idx]
            sorted_topk_local_idx = np.argsort(topk_vals)[::-1]
            final_indices = unsorted_topk_idx[sorted_topk_local_idx]
            
            ii_neighbors[item_id] = neighbors[final_indices]
            ii_scores[item_id] = sim_score[final_indices]
            
    return ii_neighbors, ii_scores

@torch.jit.script
def fused_ultragcn_loss(
    pos_scores: Tensor,
    neg_scores: Tensor,
    beta_users: Tensor,
    beta_pos_items: Tensor,
    beta_neg_items: Tensor,
    w1: float, w2: float, w3: float, w4: float,
    neg_weight_factor: float
) -> Tensor:
    # 1. Calculate Weights (Pointwise ops)
    pos_weight = w1 + w2 * (beta_users * beta_pos_items)
    
    # Broadcast beta_users: [B] -> [B, 1] to multiply with [B, Neg]
    neg_weight = w3 + w4 * (beta_users.unsqueeze(1) * beta_neg_items)

    # 2. Pos Loss (BCE)
    loss_pos = F.binary_cross_entropy_with_logits(
        pos_scores,
        torch.ones_like(pos_scores),
        weight=pos_weight,
        reduction='sum'
    )

    # 3. Neg Loss (BCE + Mean + Sum)
    loss_neg = F.binary_cross_entropy_with_logits(
        neg_scores,
        torch.zeros_like(neg_scores),
        weight=neg_weight,
        reduction='none'
    ).mean(dim=1).sum()

    return loss_pos + (loss_neg * neg_weight_factor)

@model_registry.register(name="UltraGCN")
class UltraGCN(IterativeRecommender):
    
    DATALOADER_TYPE = DataLoaderType.ITEM_RATING_LOADER
    
    # Hyperparameters
    embedding_size: int
    w1: float = 1e-7 
    w2: float = 1.0  
    w3: float = 1e-7 
    w4: float = 1.0  
    negative_weight: float  
    gamma: float  
    lambda_: float  
    ii_neighbor_num: int  
    initial_weight: float  
    negative_num: int  
    batch_size: int
    learning_rate: float
    weight_decay: float
    epochs: int
    
    def __init__(
        self,
        params: dict,
        interactions: Interactions,
        *args: Any,
        device: str = "cpu",
        seed: int = 42,
        info: dict = None,
        **kwargs: Any,
    ):
        super().__init__(params, interactions, device=device, seed=seed, *args, **kwargs)
        
        self.num_users = info.get("users")
        self.num_items = info.get("items")
        self.block_size = kwargs.get("block_size", 100)
        
        # Initialize Embeddings
        self.user_embedding = nn.Embedding(self.num_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.num_items, self.embedding_size)
        normal_(self.user_embedding.weight, std=self.initial_weight)
        normal_(self.item_embedding.weight, std=self.initial_weight)
        
        # Precompute Constraints
        self._precompute_constraints(interactions)
        
        self.to(self._device)

    def _precompute_constraints(self, interactions: Interactions):
        print("Precomputing UltraGCN constraints (Optimized)...")
        
        train_mat = interactions.get_sparse() 
        
        # Compute Degrees
        items_D = np.array(train_mat.sum(axis=0)).flatten()
        users_D = np.array(train_mat.sum(axis=1)).flatten()
        
        beta_uD = np.sqrt(users_D + 1) / (users_D + 1e-8)
        beta_iD = 1 / np.sqrt(items_D + 1)
        
        self.beta_uD = torch.from_numpy(beta_uD).float().to(self._device)
        self.beta_iD = torch.from_numpy(beta_iD).float().to(self._device)
        
        # Compute Item-Item Similarity
        print("Computing Item-Item Co-occurrence matrix...")
        A = train_mat.T.dot(train_mat).tocsr()
        
        di = np.array(A.sum(axis=-1)).flatten()
        beta_i = np.sqrt(di + 1) / (di + 1e-8)
        beta_j = 1 / np.sqrt(di + 1) 
        
        print(f"Selecting Top-{self.ii_neighbor_num} Neighbors via Numba...")
        
        indptr = A.indptr.astype(np.int32)
        indices = A.indices.astype(np.int32)
        data = A.data.astype(np.float32)
        beta_i = beta_i.astype(np.float32)
        beta_j = beta_j.astype(np.float32)
        
        ii_neighbors, ii_scores = _calc_ii_topk_numba(
            indptr, indices, data, 
            beta_i, beta_j, 
            self.ii_neighbor_num, self.num_items
        )
        
        self.ii_neighbor_mat = torch.from_numpy(ii_neighbors).long().to(self._device)
        self.ii_constraint_mat = torch.from_numpy(ii_scores).float().to(self._device)
        
        del A, train_mat
        print("Constraint precomputation done.")

    def get_dataloader(self, interactions: Interactions, sessions: Sessions = None, **kwargs):
        # neg_samples=0 for dynamic sampling
        return interactions.get_item_rating_dataloader(
            neg_samples=0,
            batch_size=self.batch_size
        )
    
    def train_step(self, batch: Any, *args, **kwargs) -> Tensor:
        users, pos_items, _ = [x.to(self._device) for x in batch]
        batch_size = users.size(0)
        
        # 1. Dynamic Negative Sampling
        neg_items = torch.randint(
            0, self.num_items, 
            (batch_size, self.negative_num), 
            device=self._device
        )
        
        with torch.autocast(device_type=self._device.type, enabled=True):
            
            # 2. Embeddings
            user_emb = self.user_embedding(users)          # [B, Emb]
            pos_item_emb = self.item_embedding(pos_items)  # [B, Emb]
            neg_item_emb = self.item_embedding(neg_items)  # [B, Neg, Emb]
            
            # 3. Scores
            pos_scores = (user_emb * pos_item_emb).sum(dim=-1) # [B]
            neg_scores = (user_emb.unsqueeze(1) * neg_item_emb).sum(dim=-1) # [B, Neg]
            
            # 4. Weights (Beta)
            beta_users = self.beta_uD[users]
            beta_pos_items = self.beta_iD[pos_items]
            beta_neg_items = self.beta_iD[neg_items] 
            
            loss = fused_ultragcn_loss(
                pos_scores, neg_scores,
                beta_users, beta_pos_items, beta_neg_items,
                self.w1, self.w2, self.w3, self.w4,
                self.negative_weight
            )
            
            # 6. Item-Item Constraint Loss
            if self.gamma > 0:
                ii_neighbors = self.ii_neighbor_mat[pos_items] 
                ii_scores = self.ii_constraint_mat[pos_items]  
                ii_emb = self.item_embedding(ii_neighbors)     
                
                pos_ii_score = (user_emb.unsqueeze(1) * ii_emb).sum(dim=-1)
                loss_I = -(ii_scores * F.logsigmoid(pos_ii_score)).sum()
                loss += self.gamma * loss_I
                
            # 7. L2 Regularization
            if self.lambda_ > 0:
                reg_loss = (user_emb.pow(2).sum() + pos_item_emb.pow(2).sum() + neg_item_emb.pow(2).sum()) * 0.5
                if self.gamma > 0:
                    reg_loss += (ii_emb.pow(2).sum()) * 0.5
                loss += self.lambda_ * reg_loss
            
        return loss

    def forward(self, users: Tensor, items: Tensor) -> Tensor:
        user_emb = self.user_embedding(users)
        item_emb = self.item_embedding(items)
        return (user_emb * item_emb).sum(dim=-1)

    @torch.no_grad()
    def predict_full(self, user_indices: Tensor, train_batch: csr_matrix, *args: Any, **kwargs: Any) -> Tensor:
        user_indices = user_indices.to(self._device)
        user_emb = self.user_embedding(user_indices)
        predictions = []
        for start_idx in range(0, self.num_items, self.block_size):
            end_idx = min(start_idx + self.block_size, self.num_items)
            item_indices = torch.arange(start_idx, end_idx, device=self._device)
            item_emb = self.item_embedding(item_indices)
            scores = torch.matmul(user_emb, item_emb.t())
            predictions.append(scores)
        return torch.cat(predictions, dim=1)

    @torch.no_grad()
    def predict_sampled(self, user_indices: Tensor, item_indices: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        user_indices = user_indices.to(self._device)
        item_indices = item_indices.to(self._device)
        user_emb = self.user_embedding(user_indices)
        item_emb = self.item_embedding(item_indices.clamp(min=0))
        if item_indices.dim() == 2:
            return torch.einsum('be,bce->bc', user_emb, item_emb)
        return (user_emb * item_emb).sum(dim=-1)