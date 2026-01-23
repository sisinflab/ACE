from typing import Any, Tuple, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.nn.init import xavier_normal_
from torch_sparse import SparseTensor, matmul

from framework.recommenders.base_recommender import IterativeRecommender
from framework.recommenders.general_recommender.graph_based import GraphRecommenderUtils
from framework.recommenders.losses import BPRLoss
from framework.data.dataset import Interactions, Sessions
from framework.utils.enums import DataLoaderType
from framework.utils.registry import model_registry


@model_registry.register(name="SGL")
class SGL(IterativeRecommender, GraphRecommenderUtils):
    
    DATALOADER_TYPE = DataLoaderType.POS_NEG_LOADER
    
    # Hyperparameters
    embedding_size: int
    n_layers: int
    learning_rate: float
    reg_weight: float
    ssl_reg: float
    ssl_temp: float
    ssl_ratio: float
    batch_size: int
    epochs: int
    aug_type: str  # 'ED' (Edge Dropout), 'ND' (Node Dropout), or 'RW' (Random Walk)
    weight_decay: float
    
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
        
        self.n_users = info.get("users")
        self.n_items = info.get("items")
        
        # 1. Embeddings
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)
        
        # 2. Graph Construction (Pre-normalized)
        coo = interactions.get_sparse().tocoo()
        row = torch.from_numpy(coo.row).long()
        col = torch.from_numpy(coo.col).long() + self.n_users
        
        full_row = torch.cat([row, col])
        full_col = torch.cat([col, row])
        
        num_nodes = self.n_users + self.n_items
        
        self.adj_t = SparseTensor(
            row=full_row, 
            col=full_col, 
            sparse_sizes=(num_nodes, num_nodes)
        ).to(self._device)
        
        deg = self.adj_t.sum(dim=1).to(torch.float)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        self.adj_t = deg_inv_sqrt.view(-1, 1) * self.adj_t * deg_inv_sqrt.view(1, -1)
        
        self.adj_t = self.adj_t.coalesce()

        self.bpr_loss = BPRLoss()
        self.apply(self._init_weights)
        self.to(self._device)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)

    def _sparse_dropout(self, adj: SparseTensor, p: float, scale: float = 1.0) -> SparseTensor:
        row, col, val = adj.coo()
        
        # Create mask: Keep edges with probability (1 - p)
        # torch.rand generates [0, 1). We keep if rand > p.
        mask = torch.rand(row.size(0), device=self._device) > p
        
        new_row = row[mask]
        new_col = col[mask]
        new_val = val[mask] * scale
        
        # Reconstruct SparseTensor
        # is_sorted=True is safe because masking preserves the relative order of indices
        return SparseTensor(
            row=new_row, 
            col=new_col, 
            value=new_val, 
            sparse_sizes=adj.sparse_sizes(),
            is_sorted=True
        )

    def forward(
        self, 
        adj: SparseTensor, 
        x: Tensor, 
        perturbed_rw: bool = False
    ) -> Tuple[Tensor, Tensor]:
        """
        Forward propagation.
        
        Args:
            adj: The adjacency matrix (SparseTensor).
            x: The input embeddings.
            perturbed_rw: If True, applies Random Walk augmentation (layer-wise dropout).
        """
        all_embs = [x]
        scale = 1.0 / (1.0 - self.ssl_ratio)
        
        for _ in range(self.n_layers):
            if perturbed_rw:
                # Random Walk: Drop edges independently at each layer
                # Use manual sparse dropout
                curr_adj = self._sparse_dropout(adj, p=self.ssl_ratio, scale=scale)
                x = matmul(curr_adj, x)
            else:
                # Standard GCN or Edge Dropout (if adj was already dropped externally)
                x = matmul(adj, x)
            
            all_embs.append(x)
        
        final_embs = torch.stack(all_embs, dim=0).mean(dim=0)
        
        if final_embs.shape[0] == (self.n_users + self.n_items):
            u, i = torch.split(final_embs, [self.n_users, self.n_items])
            return u, i
        else:
            return final_embs

    def _get_ssl_views(self) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        x_all = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        
        # Rescaling Factor:
        # When we drop p% of information, the magnitude drops. We scale up by 1/(1-p).
        scale = 1.0 / (1.0 - self.ssl_ratio)
        
        self.aug_type = self.aug_type.upper()
        if self.aug_type == 'ND':
            # Node Dropout: Mask input features
            mask1 = torch.bernoulli(torch.full((x_all.size(0), 1), 1 - self.ssl_ratio, device=self._device))
            mask2 = torch.bernoulli(torch.full((x_all.size(0), 1), 1 - self.ssl_ratio, device=self._device))
            
            # Apply mask AND scale
            x1 = x_all * mask1 * scale
            x2 = x_all * mask2 * scale
            
            # Process both views in one batch for efficiency
            x_batched = torch.cat([x1, x2], dim=0)
            embs_batched = self.forward(self.adj_t, x_batched, perturbed_rw=False)
            view1, view2 = torch.chunk(embs_batched, 2, dim=0)
            
            u1, i1 = torch.split(view1, [self.n_users, self.n_items])
            u2, i2 = torch.split(view2, [self.n_users, self.n_items])
            return u1, i1, u2, i2

        elif self.aug_type == 'ED':
            # Edge Dropout: Drop edges globally for the view
            
            # View 1
            adj1 = self._sparse_dropout(self.adj_t, p=self.ssl_ratio, scale=scale)
            u1, i1 = self.forward(adj1, x_all, perturbed_rw=False)
            
            # View 2
            adj2 = self._sparse_dropout(self.adj_t, p=self.ssl_ratio, scale=scale)
            u2, i2 = self.forward(adj2, x_all, perturbed_rw=False)
            
            return u1, i1, u2, i2

        elif self.aug_type == 'RW':
            # Random Walk: Drop edges layer-wise inside forward
            u1, i1 = self.forward(self.adj_t, x_all, perturbed_rw=True)
            u2, i2 = self.forward(self.adj_t, x_all, perturbed_rw=True)
            return u1, i1, u2, i2
            
        else:
            # Fallback / No Augmentation
            u, i = self.forward(self.adj_t, x_all)
            return u, i, u, i

    def _calc_batch_ssl_loss(self, view1, view2, indices):
        view1 = F.normalize(view1, dim=1)
        view2 = F.normalize(view2, dim=1)
        
        scores = torch.matmul(view1, view2.t()) / self.ssl_temp
        
        # Collision Masking:
        # If batch has [User1, User2, User1], the similarity between index 0 and 2
        # is a "False Negative" in standard InfoNCE. We must mask it out.
        
        # Create a boolean mask where M[i, j] is True if indices[i] == indices[j]
        # This is fast on GPU for reasonable batch sizes (e.g. 4096)
        labels_equal = (indices.unsqueeze(1) == indices.unsqueeze(0))
        
        # We want to keep the diagonal (Positive pairs) as is.
        # We want to mask out off-diagonal True values (False Negatives).
        diag_mask = torch.eye(indices.size(0), device=self._device, dtype=torch.bool)
        
        # False Negatives: Equal labels but NOT the diagonal
        false_neg_mask = labels_equal & (~diag_mask)
        
        # Apply mask: Set False Negatives to -inf so they don't contribute to the denominator
        # (log(exp(-inf)) -> 0 contribution)
        scores.masked_fill_(false_neg_mask, -1e9)
        
        # Standard InfoNCE
        pos_scores = torch.diag(scores)
        loss = -pos_scores + torch.logsumexp(scores, dim=1)
        
        return loss.mean()

    def train_step(self, batch: Any, *args, **kwargs) -> Tensor:
        user, pos_item, neg_item = [x.to(self._device) for x in batch]
        
        # 1. Main Task (No Dropout)
        x_all = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        main_user_emb, main_item_emb = self.forward(self.adj_t, x_all, perturbed_rw=False)
        
        u_emb = main_user_emb[user]
        pos_emb = main_item_emb[pos_item]
        neg_emb = main_item_emb[neg_item]
        
        pos_scores = torch.sum(u_emb * pos_emb, dim=1)
        neg_scores = torch.sum(u_emb * neg_emb, dim=1)
        rec_loss = self.bpr_loss(pos_scores, neg_scores)
        
        reg_loss = (1/2) * (
            self.user_embedding.weight[user].norm(2).pow(2) +
            self.item_embedding.weight[pos_item].norm(2).pow(2) +
            self.item_embedding.weight[neg_item].norm(2).pow(2)
        ) / user.size(0)
        
        # 2. SSL Task
        ssl_loss = torch.tensor(0.0, device=self._device)
        
        if self.ssl_reg > 0:
            aug_u1, aug_i1, aug_u2, aug_i2 = self._get_ssl_views()
            
            # User View
            u_view1 = aug_u1[user]
            u_view2 = aug_u2[user]
            # Pass 'user' indices to handle collisions (e.g. same user sampled twice in batch)
            ssl_user = self._calc_batch_ssl_loss(u_view1, u_view2, user)
            
            # Item View
            # Combine pos and neg items for SSL to increase batch diversity
            # Note: We treat duplicates in pos/neg as collisions to be ignored.
            items_in_batch = torch.cat([pos_item, neg_item])
            i_view1 = aug_i1[items_in_batch]
            i_view2 = aug_i2[items_in_batch]
            ssl_item = self._calc_batch_ssl_loss(i_view1, i_view2, items_in_batch)
            
            ssl_loss = ssl_user + ssl_item

        total_loss = rec_loss + self.reg_weight * reg_loss + self.ssl_reg * ssl_loss
        return total_loss

    def get_dataloader(self, interactions: Interactions, sessions: Sessions = None, **kwargs):
        return interactions.get_pos_neg_dataloader(self.batch_size)

    @torch.no_grad()
    def predict_full(self, user_indices: Tensor, *args, **kwargs) -> Tensor:
        user_indices = user_indices.to(self._device)
        x_all = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        user_emb, item_emb = self.forward(self.adj_t, x_all, perturbed_rw=False)
        batch_user_emb = user_emb[user_indices]
        return torch.matmul(batch_user_emb, item_emb.t())

    @torch.no_grad()
    def predict_sampled(self, user_indices: Tensor, item_indices: Tensor, *args, **kwargs) -> Tensor:
        user_indices = user_indices.to(self._device)
        item_indices = item_indices.to(self._device)
        x_all = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        user_emb, item_emb = self.forward(self.adj_t, x_all, perturbed_rw=False)
        batch_user_emb = user_emb[user_indices]
        batch_item_emb = item_emb[item_indices.clamp(min=0)]
        return torch.einsum('be,bke->bk', batch_user_emb, batch_item_emb)