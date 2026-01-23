# pylint: disable = R0801, E1102
from typing import Tuple, Any

import torch
import torch.nn.functional as F
import pandas as pd
from torch import nn, Tensor
from torch.nn import Module
from torch.nn.init import xavier_uniform_, constant_
from torch_geometric.nn import LGConv

from custom_models.ace.infonce_loss import InfoNCELoss
from framework.data.dataset import Interactions, Sessions
from framework.recommenders.base_recommender import (
    IterativeRecommender,
)
from framework.recommenders.general_recommender.graph_based import GraphRecommenderUtils
from framework.recommenders.losses import BPRLoss
from framework.utils.enums import DataLoaderType
from framework.utils.registry import model_registry


@model_registry.register(name="ACE")
class ACE(IterativeRecommender, GraphRecommenderUtils):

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
    
    # Context Hyperparameters
    alpha: float
    beta: float
    gamma: float
    delta: float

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
        self.n_items = info.get("items", None)
        
        if not self.n_users or not self.n_items:
            raise ValueError("Users and Items values must be provided.")
        
        # Get inverse imap and umap
        self.imap_inv = {v: k for k, v in interactions._imap.items()}
        self.umap_inv = {v: k for k, v in interactions._umap.items()}
        
        # Initialize ID Embeddings
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)

        # Graph Initialization (Standard LightCCF logic)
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

        # Initialize VA Components
        self.init_va_components(interactions, seed, **kwargs)

        # Init weights
        self.apply(self._init_weights)
        
        constant_(self.alpha_va_coefficient.weight.data, 1.0)
        constant_(self.gamma_va_coefficient.weight.data, 1.0)
        
        self.bpr_loss_func = BPRLoss()
        self.nce_loss = InfoNCELoss(temperature=self.temperature)
        self.to(self._device)

    def _init_weights(self, module: Module):
        """Internal method to initialize weights."""
        if isinstance(module, nn.Embedding):
            xavier_uniform_(module.weight.data)
        if isinstance(module, nn.Linear):
            xavier_uniform_(module.weight.data)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def init_va_components(self, interactions, seed, **kwargs) -> None:
        
        # Get interactions history
        self.history = interactions._to_history()[0].to(self._device)
        
        # Get the index of the first PADDED item (0) in each user history
        self.history_pad_index = (self.history == 0).float().argmax(dim=1) # [n_users]
        
        # Set seed
        self.shuffle_seed = seed
        
        # VA projection layer from VA to embedding_size
        # Using a single projection for both user and item to map to shared space
        self.item_va_projection = nn.Linear(2, self.embedding_size)
        
        # Load item details from stash
        self.items_details = kwargs.get("items_details", None) 
        if self.items_details is None:
             raise ValueError("ACE requires 'items_details' in kwargs.")
        
        # Compute the mean and std of Valence and Arousal from items_details for each user in user_history
        self.history_flat = (self.history - 1).view(-1)
        self.items_details_va = self.items_details[["v","a"]]
        # Add padding row
        self.items_details_va = pd.concat([self.items_details_va, pd.DataFrame([[0, 0]], columns=self.items_details_va.columns, index=[-1])], ignore_index=False)
        
        # Pandas lookup
        history_va = self.items_details_va.loc[self.history_flat.cpu().numpy()]
        history_va = torch.tensor(history_va.values, device=self._device)
        history_va = history_va.view(*self.history.size(), 2) # [n_users, n_items, 2]
        
        self.history_va = [] # list of [mean_v, mean_a, std_v, std_a]
        for i in range(self.history.size(0)):
            limit = len(self.history[i]) if self.history_pad_index[i] == 0 else self.history_pad_index[i]
            user_va = history_va[i, :limit, :]
            # We only need mean for the projection (first 2 components)
            self.history_va.append(torch.cat([user_va.mean(dim=0), user_va.std(dim=0)]))
        
        self.history_va = torch.stack(self.history_va) # [n_users, 4]
        self.history_va[torch.isnan(self.history_va)] = 0.0
        
        self.alpha_va_coefficient = nn.Embedding(self.n_users, 1) # Bias for user VA compatibility
        self.gamma_va_coefficient = nn.Embedding(self.n_users, 1) # Bias for user VA sensitivity
        self.item_bias = nn.Embedding(self.n_items, 1)

    def get_va_distance(self, user: Tensor, item: Tensor) -> Tensor:
        
        # Get Item VA
        items_details_va = self.items_details_va.loc[item.view(-1).cpu().numpy()].values
        items_details_va = torch.tensor(items_details_va, device=self._device, dtype=torch.float)
        items_details_va = items_details_va.view(*item.size(), 2) # [batch_size, pad_seq, 2]
        
        # Get User VA from self.history_va
        user_va = self.history_va[user].to(torch.float32)[:, :2] # [batch_size, 2]
        
        # Compute Euclidean distance between item VA and user VA
        if item.dim() > 1: # If item has [batch, samples]
             user_va_expanded = user_va.unsqueeze(1).expand(-1, item.size(1), -1)
        else:
             user_va_expanded = user_va # [batch, 2]
             
        va_distance = torch.norm(items_details_va - user_va_expanded, dim=-1, p=2) 
        return va_distance
    
    def get_user_item_va_distance(self, user: Tensor, item: Tensor) -> Tensor:
        
        # Unoptimized lookup as requested
        items_details_va = self.items_details_va.loc[item.view(-1).cpu().numpy()].values
        items_details_va = torch.tensor(items_details_va, device=self._device, dtype=torch.float)
        items_details_va = items_details_va.view(*item.size(), 2) # [batch_size, 2]
        
        # Get User VA from self.history_va
        user_va = self.history_va[user].to(torch.float32)[:, :2] # [batch_size, 2]
        user_va_expanded = user_va.unsqueeze(1).expand(-1, user.size(0), -1)
        
        # Repeat user_va to [batch_size, batch_size, 2]
        user_va_expanded_comparison = user_va.unsqueeze(0).expand(user_va.size(0), -1, -1) # [batch_size, batch_size, 2]
        
        # Repeat item_va to [batch_size, batch_size, 2]
        item_va_expanded_comparison = items_details_va.unsqueeze(0).expand(items_details_va.size(0), -1, -1) # [batch_size, batch_size, 2]

        user_va_distance = torch.norm(user_va_expanded - user_va_expanded_comparison, dim=-1, p=2) 
        
        item_va_distance = torch.norm(user_va_expanded - item_va_expanded_comparison, dim=-1, p=2) 
        
        return user_va_distance, item_va_distance

    def get_dataloader(self, interactions: Interactions, sessions: Sessions, **kwargs):
        return interactions.get_pos_neg_dataloader(self.batch_size)

    def forward(self) -> Tuple[Tensor, Tensor]:

        # Base Embeddings
        all_user_embeddings = self.user_embedding.weight
        all_item_embeddings = self.item_embedding.weight

        # Graph Propagation (not used in ACE)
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

    def train_step(self, batch: Any, *args, **kwargs):
        user, pos_item, neg_item = [x.to(self._device) for x in batch]

        # Get Base Embeddings
        u_embeddings, i_embeddings = self.forward()
        
        u_emb_batch = u_embeddings[user]
        pos_emb_batch = i_embeddings[pos_item]
        neg_emb_batch = i_embeddings[neg_item]

        # --- Latent Space Injection (On-the-fly) ---
        
        # User Injection
        user_va = self.history_va[user].to(torch.float32) # [batch, 4]
        user_va_proj = self.item_va_projection(user_va[:, :2]) # [batch, emb_size]
        u_emb_batch = u_emb_batch + self.delta * user_va_proj
        
        # Pos Item Injection
        pos_items_va = self.items_details_va.loc[pos_item.view(-1).cpu().numpy()].values
        pos_items_va = torch.tensor(pos_items_va, device=self._device, dtype=torch.float)
        pos_items_va_emb = self.item_va_projection(pos_items_va)
        pos_emb_batch = pos_emb_batch + self.delta * pos_items_va_emb
        
        # Neg Item Injection
        neg_items_va = self.items_details_va.loc[neg_item.view(-1).cpu().numpy()].values
        neg_items_va = torch.tensor(neg_items_va, device=self._device, dtype=torch.float)
        neg_items_va_emb = self.item_va_projection(neg_items_va)
        neg_emb_batch = neg_emb_batch + self.delta * neg_items_va_emb

        # --- Losses ---
        
        # Calculate distance for weighting
        pos_va_distance = self.get_va_distance(user, pos_item)
        neg_va_distance = self.get_va_distance(user, neg_item)
        uu_va_distance, pos_cross_va_distance = self.get_user_item_va_distance(user, pos_item)
        
        # Get User VA bias
        alpha_va_coefficient = self.alpha_va_coefficient(user).squeeze(-1)
        gamma_va_coefficient = self.gamma_va_coefficient(user).squeeze(-1)
        
        # BPR Loss
        pos_scores = torch.mul(u_emb_batch, pos_emb_batch).sum(dim=1) * (1 - self.alpha * alpha_va_coefficient * pos_va_distance) + (self.beta * self.item_bias(pos_item).squeeze(-1))
        neg_scores = torch.mul(u_emb_batch, neg_emb_batch).sum(dim=1) * (1 - self.alpha * alpha_va_coefficient * neg_va_distance) + (self.beta * self.item_bias(neg_item).squeeze(-1))
        bpr_loss = self.bpr_loss_func(pos_scores, neg_scores)

        # Reg Loss (On base embeddings)
        ego_user_emb = self.user_embedding(user)
        ego_pos_emb = self.item_embedding(pos_item)
        ego_neg_emb = self.item_embedding(neg_item)
        reg_loss = self.reg_weight * self.get_reg_loss_from_embeddings(
            ego_user_emb, ego_pos_emb, ego_neg_emb,
        )

        # Context-Guided NA Loss
        combined_view = torch.cat([pos_emb_batch, u_emb_batch], dim=0)
        neg_combined_view = torch.cat([neg_emb_batch, u_emb_batch], dim=0)
        na_loss = self.na_weight * self.nce_loss(
            u_emb_batch,
            combined_view,
            neg_combined_view,
            self,
            gamma_va_coefficient,
            pos_va_distance,
            neg_va_distance,
            uu_va_distance,
            pos_cross_va_distance
        )

        total_loss = bpr_loss + reg_loss + na_loss

        return total_loss

    def get_reg_loss_from_embeddings(self, *embeddings):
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
        raise NotImplementedError("Full prediction is not implemented for ACE model. Use sampled prediction instead.")

    @torch.no_grad()
    def predict_sampled(
        self,
        user_indices: Tensor,
        item_indices: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        """Prediction on sampled items with Penalty."""
        user_e, item_e = self.forward()

        u_embeddings_batch = user_e[user_indices]
        i_embeddings_sampled = item_e[item_indices.clamp(min=0)]

        # --- Latent Space Injection ---
        
        # User
        user_va = self.history_va[user_indices].to(torch.float32)
        user_va_proj = self.item_va_projection(user_va[:, :2])
        u_embeddings_batch = u_embeddings_batch + self.delta * user_va_proj
        
        # Items
        items_va = self.items_details_va.loc[item_indices.view(-1).cpu().numpy()].values
        items_va = torch.tensor(items_va, device=self._device, dtype=torch.float)
        items_va = items_va.view(*item_indices.size(), 2)
        items_va_proj = self.item_va_projection(items_va)
        
        i_embeddings_sampled = i_embeddings_sampled + self.delta * items_va_proj

        # Similarity
        predictions = torch.einsum(
            "be,bse->bs", u_embeddings_batch, i_embeddings_sampled
        )
        
        # Score Computation Penalty
        # Calculate distance manually for sampled items
        u_va_expanded = user_va[:, :2].unsqueeze(1) # [batch, 1, 2]
        va_distances = torch.norm(items_va - u_va_expanded, p=2, dim=-1)
        
        # Get User VA bias
        alpha_va_coefficient = self.alpha_va_coefficient(user_indices).expand(-1, item_indices.size(1))
        
        predictions = predictions * (1 - self.alpha * alpha_va_coefficient * va_distances) + (self.beta * self.item_bias(item_indices.clamp(min=0)).squeeze(-1))
        
        return predictions.to(self._device)
