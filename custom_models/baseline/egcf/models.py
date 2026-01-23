# pylint: disable = R0801, E1102
from typing import Tuple, Any

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.nn import Module
from torch.nn.init import xavier_normal_

from framework.data.dataset import Interactions, Sessions
from framework.recommenders.base_recommender import (
    IterativeRecommender,
)
from framework.recommenders.general_recommender.graph_based import GraphRecommenderUtils
from framework.recommenders.losses import BPRLoss
from framework.utils.enums import DataLoaderType
from framework.utils.registry import model_registry


@model_registry.register(name="EGCF")
class EGCF(IterativeRecommender, GraphRecommenderUtils):

    # Dataloader definition
    DATALOADER_TYPE = DataLoaderType.POS_NEG_LOADER

    # Model hyperparameters
    embedding_size: int
    n_layers: int
    weight_decay: float
    batch_size: int
    epochs: int
    learning_rate: float
    
    # EGCF specific hyperparameters
    reg_weight: float
    ssl_lambda: float
    temperature: float
    mode: str  # 'parallel' or 'alternating'

    def __init__(
        self,
        params: dict,
        interactions: Interactions,
        *args: Any,
        device: str = "cpu",
        seed: int = 42,
        info: dict = None,
        block_size: int = None,
        **kwargs: Any,
    ):
        super().__init__(
            params, interactions, device=device, seed=seed, *args, **kwargs
        )

        # Get information from dataset info
        self.n_users = info.get("users", None)
        if not self.n_users:
            raise ValueError(
                "Users value must be provided to correctly initialize the model."
            )
        self.n_items = info.get("items", None)
        if not self.n_items:
            raise ValueError(
                "Items value must be provided to correctly initialize the model."
            )

        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)

        # Load EGCF specific params with defaults
        self.ssl_lambda = params.get("ssl_lambda", 0.1)
        self.temperature = params.get("temperature", 0.1)
        self.mode = params.get("mode", "alternating")

        # Pre-compute Adjacency Matrices
        self.R_adj = self._get_user_item_adj(interactions)
        
        if self.mode == 'parallel':
            self.bipartite_adj = self.get_adj_mat(
                interactions.get_sparse().tocoo(),
                self.n_users,
                self.n_items,
                self._device,
            )

        self.activation = nn.Tanh()
        self.loss = BPRLoss()

        # Init embedding weights
        self.apply(self._init_weights)

        # Move to device
        self.to(self._device)

    def _init_weights(self, module: Module):
        """Internal method to initialize weights."""
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)

    def _get_user_item_adj(self, interactions: Interactions) -> Tensor:

        # Get sparse interaction matrix in COO format
        adj = interactions.get_sparse().tocoo()
        row = torch.from_numpy(adj.row).to(torch.long)
        col = torch.from_numpy(adj.col).to(torch.long)
        
        deg_user = torch.zeros(self.n_users, dtype=torch.float32)
        deg_item = torch.zeros(self.n_items, dtype=torch.float32)
        
        # Count occurrences
        deg_user.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float32))
        deg_item.scatter_add_(0, col, torch.ones_like(col, dtype=torch.float32))
        
        # Inverse sqrt degree
        deg_inv_sqrt_user = deg_user.pow(-0.5)
        deg_inv_sqrt_user[deg_inv_sqrt_user == float("inf")] = 0
        
        deg_inv_sqrt_item = deg_item.pow(-0.5)
        deg_inv_sqrt_item[deg_inv_sqrt_item == float("inf")] = 0
        
        # Values for the sparse matrix: 1 / sqrt(Du * Di)
        values = deg_inv_sqrt_user[row] * deg_inv_sqrt_item[col]
        
        # Create sparse tensor
        indices = torch.stack([row, col], dim=0)
        shape = (self.n_users, self.n_items)
        
        R_adj = torch.sparse_coo_tensor(indices, values, shape).coalesce()
        return R_adj.to(self._device)

    def _sparse_mm(self, sparse_mat: Any, dense_mat: Tensor) -> Tensor:
        if isinstance(sparse_mat, Tensor):
            # Standard PyTorch sparse tensor
            return torch.sparse.mm(sparse_mat, dense_mat)
        else:
            # Assume torch_sparse.SparseTensor (PyG)
            return sparse_mat.matmul(dense_mat)

    def get_dataloader(self, interactions: Interactions, sessions: Sessions, **kwargs):
        return interactions.get_pos_neg_dataloader(self.batch_size)

    def train_step(self, batch: Any, *args, **kwargs):
        user, pos_item, neg_item = [x.to(self._device) for x in batch]

        # Get propagated embeddings
        user_all_embeddings, item_all_embeddings = self.forward()

        # --- 1. Main Recommendation Task (BPR Loss) ---
        u_embeddings = user_all_embeddings[user]
        pos_embeddings = item_all_embeddings[pos_item]
        neg_embeddings = item_all_embeddings[neg_item]

        pos_scores = torch.mul(u_embeddings, pos_embeddings).sum(dim=1)
        neg_scores = torch.mul(u_embeddings, neg_embeddings).sum(dim=1)
        bpr_loss: Tensor = self.loss(pos_scores, neg_scores)

        # --- 2. Regularization Loss ---
        # Only regularize the learnable parameters (initial item embeddings)
        ego_pos_emb = self.item_embedding(pos_item)
        ego_neg_emb = self.item_embedding(neg_item)
        reg_loss = (1/2) * (ego_pos_emb.norm(2).pow(2) + ego_neg_emb.norm(2).pow(2)) / user.size(0)
        reg_loss = self.reg_weight * reg_loss

        # --- 3. Contrastive Learning Loss (InfoNCE) ---
        # EGCF uses 3 types of contrastive losses without data augmentation
        
        # 3.1 User-User Uniformity (L_user)
        ssl_user_loss = self._calculate_infonce(u_embeddings, u_embeddings)
        
        # 3.2 Item-Item Uniformity (L_item)
        ssl_pos_loss = self._calculate_infonce(pos_embeddings, pos_embeddings)
        
        # 3.3 User-Item Alignment (L_inter)
        ssl_inter_loss = self._calculate_infonce(u_embeddings, pos_embeddings)

        ssl_loss = self.ssl_lambda * (ssl_user_loss + ssl_pos_loss + ssl_inter_loss)

        return bpr_loss + reg_loss + ssl_loss

    def _calculate_infonce(self, emb1: Tensor, emb2: Tensor) -> Tensor:
        """
        Calculates InfoNCE loss for alignment and uniformity.
        """
        # Normalize embeddings to unit sphere
        emb1 = F.normalize(emb1, dim=1)
        emb2 = F.normalize(emb2, dim=1)
        
        # Compute similarity matrix [Batch, Batch]
        # sim(u, v) / tau
        logits = torch.mm(emb1, emb2.t()) / self.temperature
        
        # Create mask for diagonal (positive samples)
        batch_size = emb1.shape[0]
        mask = torch.eye(batch_size, device=self._device).bool()
        
        # Positive scores (diagonal)
        pos_scores = logits[mask] # [Batch]
        
        # Loss = -pos + log(sum(exp(all)))
        loss = -pos_scores + torch.logsumexp(logits, dim=1)
        
        return loss.mean()

    def forward(self) -> Tuple[Tensor, Tensor]:
        if self.mode == 'parallel':
            return self._forward_parallel()
        else:
            return self._forward_alternating()

    def _forward_alternating(self) -> Tuple[Tensor, Tensor]:
        # Initial Item Embedding
        item_emb = self.item_embedding.weight
        
        all_user_embeddings = []
        all_item_embeddings = []
        
        current_item_emb = item_emb
        
        for _ in range(self.n_layers):
            user_emb = self.activation(self._sparse_mm(self.R_adj, current_item_emb))
            
            item_emb_next = self.activation(self._sparse_mm(self.R_adj.t(), user_emb))
            
            all_user_embeddings.append(user_emb)
            all_item_embeddings.append(item_emb_next)
            
            current_item_emb = item_emb_next

        final_user_embeddings = torch.stack(all_user_embeddings, dim=1).sum(dim=1)
        final_item_embeddings = torch.stack(all_item_embeddings, dim=1).sum(dim=1)
        
        return final_user_embeddings, final_item_embeddings

    def _forward_parallel(self) -> Tuple[Tensor, Tensor]:
        """
        Parallel Iteration (Eq 11 & 12 in paper).
        1. Construct initial User embedding from Items.
        2. Concatenate and propagate using standard LightGCN bipartite graph.
        """
        item_emb_0 = self.item_embedding.weight
        
        user_emb_0 = self.activation(self._sparse_mm(self.R_adj, item_emb_0))
        
        # Concatenate [User, Item]
        all_embedding = torch.cat([user_emb_0, item_emb_0], dim=0)
        
        embeddings_list = []
        
        current_embedding = all_embedding
        for _ in range(self.n_layers):
            current_embedding = self._sparse_mm(self.bipartite_adj, current_embedding)
            # Activation
            current_embedding = self.activation(current_embedding)
            embeddings_list.append(current_embedding)
            
        # Sum pooling
        final_embeddings = torch.stack(embeddings_list, dim=1).sum(dim=1)
        
        # Split back to User and Item
        user_all_embeddings, item_all_embeddings = torch.split(
            final_embeddings, [self.n_users, self.n_items]
        )
        
        return user_all_embeddings, item_all_embeddings

    @torch.no_grad()
    def predict_full(
        self,
        user_indices: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        """Prediction using the learned embeddings."""
        user_e, item_e = self.forward()

        u_embeddings_batch = user_e[user_indices]
        predictions = torch.matmul(u_embeddings_batch, item_e.transpose(0, 1))
        
        return predictions.to(self._device)

    @torch.no_grad()
    def predict_sampled(
        self,
        user_indices: Tensor,
        item_indices: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        """Prediction for sampled items."""
        user_e, item_e = self.forward()

        u_embeddings_batch = user_e[user_indices]
        i_embeddings_sampled = item_e[item_indices.clamp(min=0)]

        predictions = torch.einsum(
            "be,bse->bs", u_embeddings_batch, i_embeddings_sampled
        )
        return predictions.to(self._device)