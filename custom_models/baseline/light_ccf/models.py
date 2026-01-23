# pylint: disable = R0801, E1102
from typing import Tuple, Any

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.nn import Module
from torch.nn.init import xavier_uniform_
from torch_geometric.nn import LGConv

from framework.data.dataset import Interactions, Sessions
from framework.recommenders.base_recommender import (
    IterativeRecommender,
)
from framework.recommenders.general_recommender.graph_based import GraphRecommenderUtils
from framework.recommenders.losses import BPRLoss
from framework.utils.enums import DataLoaderType
from framework.utils.registry import model_registry


@model_registry.register(name="LightCCF")
class LightCCF(IterativeRecommender, GraphRecommenderUtils):

    # Dataloader definition
    DATALOADER_TYPE = DataLoaderType.POS_NEG_LOADER

    # Model hyperparameters
    embedding_size: int
    n_layers: int
    reg_weight: float
    na_weight: float
    temperature: float
    batch_size: int
    epochs: int
    learning_rate: float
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

        # Initialize Embeddings
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)

        # Graph Initialization (Only if n_layers > 0)
        # The paper suggests n_layers=0 (Base Encoder) is often sufficient and faster.
        if self.n_layers > 0:
            self.adj = self.get_adj_mat(
                interactions.get_sparse().tocoo(),
                self.n_users,
                self.n_items,
                self._device,
            )
            self.propagation_network = nn.ModuleList(
                [LGConv() for _ in range(self.n_layers)]
            )
        else:
            self.adj = None
            self.propagation_network = None

        # Init embedding weights
        # Original implementation uses xavier_uniform_
        self.apply(self._init_weights)
        
        self.bpr_loss_func = BPRLoss()

        # Move to device
        self.to(self._device)

    def _init_weights(self, module: Module):
        """Internal method to initialize weights."""
        if isinstance(module, nn.Embedding):
            xavier_uniform_(module.weight.data)

    def get_dataloader(self, interactions: Interactions, sessions: Sessions, **kwargs):
        return interactions.get_pos_neg_dataloader(self.batch_size)

    def forward(self) -> Tuple[Tensor, Tensor]:
        """Forward pass.
        
        If n_layers > 0, performs LightGCN-style aggregation.
        If n_layers == 0, returns raw embeddings (MF encoder).
        """
        # 1. Base Embeddings
        all_user_embeddings = self.user_embedding.weight
        all_item_embeddings = self.item_embedding.weight

        # 2. Graph Propagation (if enabled)
        if self.n_layers > 0:
            ego_embeddings = self.get_ego_embeddings(
                self.user_embedding, self.item_embedding
            )
            embeddings_list = [ego_embeddings]
            
            current_embeddings = ego_embeddings
            for conv_layer in self.propagation_network:
                current_embeddings = conv_layer(current_embeddings, self.adj)
                embeddings_list.append(current_embeddings)
            
            final_embeddings = torch.stack(embeddings_list, dim=1)
            final_embeddings = torch.mean(final_embeddings, dim=1)
            
            all_user_embeddings, all_item_embeddings = torch.split(
                final_embeddings, [self.n_users, self.n_items]
            )

        return all_user_embeddings, all_item_embeddings

    def get_neighbor_aggregate_loss(self, user_emb: Tensor, pos_item_emb: Tensor) -> Tensor:
        """Calculates the Neighborhood Aggregation (NA) Loss.
        
        As per Eq. 13/14 in the paper and the official implementation.
        It maximizes similarity between user and interacted item, while minimizing 
        similarity with other users and other items in the batch.
        """
        # Normalize embeddings
        user_emb_norm = F.normalize(user_emb, dim=-1)
        pos_item_emb_norm = F.normalize(pos_item_emb, dim=-1)

        # Positive Score: sim(u, i)
        # Shape: [batch_size]
        pos_score = (user_emb_norm * pos_item_emb_norm).sum(dim=-1)
        pos_score_exp = torch.exp(pos_score / self.temperature)
        
        # sim(u, all_i)
        sim_u_i = torch.matmul(user_emb_norm, pos_item_emb_norm.transpose(0, 1))
        # sim(u, all_u)
        sim_u_u = torch.matmul(user_emb_norm, user_emb_norm.transpose(0, 1))
        
        total_score_matrix = sim_u_i + sim_u_u
        
        # Sum exp over the batch dimension
        total_score_exp = torch.exp(total_score_matrix / self.temperature).sum(dim=1)

        na_loss = -torch.log(pos_score_exp / total_score_exp + 1e-6)

        return torch.mean(na_loss)

    def train_step(self, batch: Any, *args, **kwargs):
        user, pos_item, neg_item = [x.to(self._device) for x in batch]

        user_all_embeddings, item_all_embeddings = self.forward()

        u_embeddings = user_all_embeddings[user]
        pos_embeddings = item_all_embeddings[pos_item]
        neg_embeddings = item_all_embeddings[neg_item]

        ego_user_emb = self.user_embedding(user)
        ego_pos_emb = self.item_embedding(pos_item)
        ego_neg_emb = self.item_embedding(neg_item)

        pos_scores = torch.mul(u_embeddings, pos_embeddings).sum(dim=1)
        neg_scores = torch.mul(u_embeddings, neg_embeddings).sum(dim=1)
        bpr_loss = self.bpr_loss_func(pos_scores, neg_scores)

        reg_loss = self.reg_weight * self.get_reg_loss_from_embeddings(
            ego_user_emb, ego_pos_emb, ego_neg_emb
        )

        na_loss = self.na_weight * self.get_neighbor_aggregate_loss(
            u_embeddings, pos_embeddings
        )

        total_loss = bpr_loss + reg_loss + na_loss

        return total_loss

    def get_reg_loss_from_embeddings(self, *embeddings):
        """Calculates L2 regularization loss."""
        reg_loss = 0
        for emb in embeddings:
            reg_loss += torch.norm(emb, 2).pow(2)
        return reg_loss / (embeddings[0].shape[0] * 2)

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
        """Prediction on sampled items."""
        user_e, item_e = self.forward()

        u_embeddings_batch = user_e[user_indices]
        i_embeddings_sampled = item_e[item_indices.clamp(min=0)]

        predictions = torch.einsum(
            "be,bse->bs", u_embeddings_batch, i_embeddings_sampled
        )
        return predictions.to(self._device)