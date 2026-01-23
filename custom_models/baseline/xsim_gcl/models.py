from typing import Any, Tuple, Optional
import torch
from torch import nn, Tensor
from torch.nn.init import xavier_normal_
import torch.nn.functional as F
import numpy as np
from scipy.sparse import csr_matrix

from framework.recommenders.base_recommender import IterativeRecommender
from framework.data.dataset import Interactions, Sessions
from framework.utils.enums import DataLoaderType
from framework.utils.registry import model_registry

@torch.jit.script
def fused_perturbation(embeddings: Tensor, eps: float) -> Tensor:
    noise = torch.rand_like(embeddings)
    noise = F.normalize(noise, p=2.0, dim=-1)
    return embeddings + (torch.sign(embeddings) * noise * eps)

@torch.jit.script
def fused_info_nce_loss(view1: Tensor, view2: Tensor, temperature: float) -> Tensor:
    v1 = F.normalize(view1, p=2.0, dim=-1)
    v2 = F.normalize(view2, p=2.0, dim=-1)
    sim_matrix = torch.mm(v1, v2.t()) / temperature
    pos_sim = torch.diag(sim_matrix)
    log_sum_exp = torch.logsumexp(sim_matrix, dim=1)
    return (-pos_sim + log_sum_exp).mean()

@torch.jit.script
def fused_bpr_loss(pos_scores: Tensor, neg_scores: Tensor) -> Tensor:
    return F.softplus(-(pos_scores - neg_scores)).mean()

@model_registry.register(name="XSimGCL")
class XSimGCL(IterativeRecommender):
    DATALOADER_TYPE = DataLoaderType.ITEM_RATING_LOADER
    
    # Hyperparameters
    embedding_size: int
    n_layers: int
    reg_weight: float  # L2 Regularization weight
    lambda_: float     # Contrastive Loss weight (cl_rate)
    eps: float         # Perturbation noise scale
    temperature: float # InfoNCE temperature
    layer_cl: int      # Which layer to use for contrastive view (l*)
    negative_num: int = 1 
    weight_decay: float
    learning_rate: float
    epochs: int
    batch_size: int
    
    def __init__(self, params: dict, interactions: Interactions, *args: Any, 
                 device: str = "cpu", seed: int = 42, info: dict = None, **kwargs: Any):
        super().__init__(params, interactions, device=device, seed=seed, *args, **kwargs)
        
        self.num_users = info.get("users")
        self.num_items = info.get("items")
        self.num_nodes = self.num_users + self.num_items
        
        # Hyperparameters
        self.embedding_size = params['embedding_size']
        self.n_layers = params['n_layers']
        self.reg_weight = params['reg_weight']
        self.lambda_ = params['lambda_']
        self.eps = params['eps']
        self.temperature = params['temperature']
        self.layer_cl = params['layer_cl']
        
        # Embeddings
        self.user_embedding = nn.Embedding(self.num_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.num_items, self.embedding_size)
        xavier_normal_(self.user_embedding.weight)
        xavier_normal_(self.item_embedding.weight)
        
        # 1. Fast Graph Construction (PyTorch Native)
        self._build_graph_pytorch(interactions)
        
        self.to(self._device)
        
        # Inference Cache
        self._cached_final_embs: Optional[Tensor] = None

    def _build_graph_pytorch(self, interactions: Interactions):
        print("Constructing Graph (PyTorch Native)...")
        
        R = interactions.get_sparse()
        u_ids, i_ids = R.nonzero()
        u_ids, i_ids = torch.from_numpy(u_ids).long(), torch.from_numpy(i_ids).long() + self.num_users
        
        # Create bi-directional edges
        src = torch.cat([u_ids, i_ids])
        dst = torch.cat([i_ids, u_ids])
        
        # Calculate Degrees
        degrees = torch.bincount(src, minlength=self.num_nodes).float()
        
        # D^-0.5
        d_inv_sqrt = degrees.pow(-0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        
        # Edge Weights: D[src]^-0.5 * D[dst]^-0.5
        weights = d_inv_sqrt[src] * d_inv_sqrt[dst]
        
        # Create CSR Tensor
        indices = torch.stack([src, dst])
        shape = torch.Size((self.num_nodes, self.num_nodes))
        
        adj_coo = torch.sparse_coo_tensor(indices, weights, shape).coalesce()
        
        # Register buffer (automatically moves to GPU with model.to())
        self.register_buffer("adj_matrix", adj_coo.to_sparse_csr())
        print("Graph construction complete.")

    def get_dataloader(self, interactions: Interactions, sessions: Sessions = None, **kwargs):
        return interactions.get_pos_neg_dataloader(self.batch_size)

    def forward_graph(self, perturbed: bool = False) -> Tuple[Tensor, Optional[Tensor]]:

        # Check cache for inference
        if not perturbed and self._cached_final_embs is not None and not self.training:
            return self._cached_final_embs, None

        ego_embs = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        final_embs = ego_embs.clone()
        cl_embs: Optional[Tensor] = None
        current_embs = ego_embs
        
        for layer_idx in range(self.n_layers):
            # Sparse MM (Float32 required for stability)
            with torch.autocast(device_type=self._device.type, enabled=False):
                current_embs = torch.sparse.mm(self.adj_matrix, current_embs.float())
            
            # XSimGCL: Add noise during propagation if perturbed
            if perturbed:
                current_embs = fused_perturbation(current_embs, self.eps)
            
            # Accumulate for LightGCN mean pooling
            final_embs.add_(current_embs)
            
            # Capture the specific layer for Cross-Layer Contrast
            # Note: layer_idx is 0-indexed, so layer 1 is idx 0.
            if layer_idx == (self.layer_cl - 1):
                cl_embs = current_embs.clone()
        
        # LightGCN Mean Pooling: 1/(L+1) * sum(e_0 ... e_L)
        final_embs.div_(self.n_layers + 1)
        
        # Cache if not perturbed and in eval mode
        if not perturbed and not self.training:
            self._cached_final_embs = final_embs
            
        return final_embs, cl_embs

    def train_step(self, batch: Any, *args, **kwargs) -> Tensor:
        users, pos_items, neg_items = [x.to(self._device, non_blocking=True) for x in batch]
        batch_size = users.size(0)
        
        self._cached_final_embs = None
        
        with torch.autocast(device_type=self._device.type, enabled=True):
            final_embs, cl_embs = self.forward_graph(perturbed=True)
            
            pos_idx = pos_items + self.num_users
            neg_idx = neg_items + self.num_users
            
            u_emb = final_embs[users]
            pos_emb = final_embs[pos_idx]
            neg_emb = final_embs[neg_idx]
            
            pos_scores = (u_emb * pos_emb).sum(dim=1)
            neg_scores = (u_emb * neg_emb).sum(dim=1)
            mf_loss = fused_bpr_loss(pos_scores, neg_scores)
            
            # --- REG LOSS ---
            u_ego = self.user_embedding(users)
            pos_ego = self.item_embedding(pos_items)
            neg_ego = self.item_embedding(neg_items)
            reg_loss = (u_ego.norm(2).pow(2) + pos_ego.norm(2).pow(2) + neg_ego.norm(2).pow(2))
            reg_loss = (0.5 * reg_loss) / batch_size
            
            # --- CL LOSS (Cross-Layer Contrast) ---
            # Contrast: Final Layer (u_emb) vs Intermediate Layer (u_cl)
            # We use the same perturbed pass.
            u_cl = cl_embs[users]
            i_cl = cl_embs[pos_idx]
            
            # InfoNCE(User_Final, User_Intermediate)
            user_cl_loss = fused_info_nce_loss(u_emb, u_cl, self.temperature)
            # InfoNCE(Item_Final, Item_Intermediate)
            item_cl_loss = fused_info_nce_loss(pos_emb, i_cl, self.temperature)
            
            loss = mf_loss + (self.reg_weight * reg_loss) + (self.lambda_ * (user_cl_loss + item_cl_loss))
            
        return loss

    def forward(self, users: Tensor, items: Tensor) -> Tensor:
        # Inference uses clean embeddings (perturbed=False)
        final_embs, _ = self.forward_graph(perturbed=False)
        u_emb = final_embs[users]
        i_emb = final_embs[items + self.num_users]
        return (u_emb * i_emb).sum(dim=-1)

    @torch.no_grad()
    def predict_full(self, user_indices: Tensor, train_batch: csr_matrix, *args: Any, **kwargs: Any) -> Tensor:
        user_indices = user_indices.to(self._device)
        # Inference uses clean embeddings
        final_embs, _ = self.forward_graph(perturbed=False)
        
        user_emb = final_embs[user_indices]
        item_emb_all = final_embs[self.num_users:]
        
        predictions = []
        block_size = kwargs.get("block_size", 1000)
        
        for start_idx in range(0, self.num_items, block_size):
            end_idx = min(start_idx + block_size, self.num_items)
            item_emb_block = item_emb_all[start_idx:end_idx]
            scores = torch.matmul(user_emb, item_emb_block.t())
            predictions.append(scores)
            
        return torch.cat(predictions, dim=1)

    @torch.no_grad()
    def predict_sampled(self, user_indices: Tensor, item_indices: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        user_indices = user_indices.to(self._device)
        item_indices = item_indices.to(self._device)
        
        # Inference uses clean embeddings
        final_embs, _ = self.forward_graph(perturbed=False)
        
        user_emb = final_embs[user_indices]
        real_item_indices = item_indices.clamp(min=0) + self.num_users
        item_emb = final_embs[real_item_indices]
        
        if item_indices.dim() == 2:
            return torch.einsum('be,bce->bc', user_emb, item_emb)
        return (user_emb * item_emb).sum(dim=-1)