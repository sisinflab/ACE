from typing import Any, Tuple, Optional
import torch
from torch import nn, Tensor
from torch.nn.init import xavier_uniform_
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from framework.recommenders.base_recommender import IterativeRecommender
from framework.data.dataset import Interactions, Sessions
from framework.utils.enums import DataLoaderType
from framework.utils.registry import model_registry

@torch.jit.script
def fused_lightgcl_loss(
    user_emb: Tensor, pos_emb: Tensor, neg_emb: Tensor,
    gu_batch: Tensor, eu_batch: Tensor,
    gi_batch: Tensor, ei_batch: Tensor,
    temp: float, lambda_1: float, lambda_2: float,
    reg_params: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    
    user_emb = user_emb.float()
    pos_emb = pos_emb.float()
    neg_emb = neg_emb.float()
    gu_batch = gu_batch.float()
    eu_batch = eu_batch.float()
    gi_batch = gi_batch.float()
    ei_batch = ei_batch.float()
    reg_params = reg_params.float()

    # 1. BPR Loss
    pos_scores = (user_emb * pos_emb).sum(dim=-1)
    neg_scores = (user_emb * neg_emb).sum(dim=-1)
    loss_r = -F.logsigmoid(pos_scores - neg_scores).mean()

    # 2. Contrastive Loss (Batch-wise InfoNCE)
    gu_norm = F.normalize(gu_batch, p=2.0, dim=1)
    eu_norm = F.normalize(eu_batch, p=2.0, dim=1)
    gi_norm = F.normalize(gi_batch, p=2.0, dim=1)
    ei_norm = F.normalize(ei_batch, p=2.0, dim=1)

    # Matmul in float32 per evitare overflow/underflow nel calcolo dei logits
    logits_u = torch.mm(gu_norm, eu_norm.t()) / temp
    labels = torch.arange(logits_u.size(0), device=logits_u.device)
    loss_s_u = F.cross_entropy(logits_u, labels)

    logits_i = torch.mm(gi_norm, ei_norm.t()) / temp
    loss_s_i = F.cross_entropy(logits_i, labels)
    
    loss_s = loss_s_u + loss_s_i

    # 3. Reg Loss
    loss_reg = reg_params * lambda_2

    # Ora tutti i termini sono float32
    total_loss = loss_r + (lambda_1 * loss_s) + loss_reg
    return total_loss, loss_r, loss_s


@model_registry.register(name="LightGCL")
class LightGCL(IterativeRecommender):
    
    DATALOADER_TYPE = DataLoaderType.POS_NEG_LOADER
    
    # Hyperparameters
    embedding_size: int
    n_layers: int
    svd_q: int
    temp: float
    lambda_1: float
    lambda_2: float
    dropout: float
    learning_rate: float
    batch_size: int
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
        self.E_u_0 = nn.Parameter(torch.empty(self.num_users, self.embedding_size))
        self.E_i_0 = nn.Parameter(torch.empty(self.num_items, self.embedding_size))
        xavier_uniform_(self.E_u_0)
        xavier_uniform_(self.E_i_0)
        
        # Caching mechanism for inference
        self._cached_embeddings: Optional[Tuple[Tensor, Tensor]] = None
        self._is_dirty = True
        
        # Precompute Graph and SVD
        self._init_graph_structures(interactions)
        
        self.to(self._device)

    def _init_graph_structures(self, interactions: Interactions):
        print("Initializing LightGCL Graph Structures...")
        R = interactions.get_sparse()
        
        # 1. SVD Decomposition (CPU)
        print(f"Performing SVD (q={self.svd_q})...")
        k = min(self.svd_q, min(self.num_users, self.num_items) - 1)
        u, s, vt = svds(R, k=k)
        
        # Pre-multiply SVD components
        u_mul_s = u @ np.diag(s)
        v_mul_s = vt.T @ np.diag(s)
        
        self.u_mul_s = torch.from_numpy(u_mul_s).float().to(self._device)
        self.v_mul_s = torch.from_numpy(v_mul_s).float().to(self._device)
        self.ut = torch.from_numpy(u.copy().T).float().to(self._device)
        self.vt = torch.from_numpy(vt.copy()).float().to(self._device)
        
        # 2. Build Normalized Adjacency (CSR Optimized)
        print("Building Normalized Adjacency (CSR)...")

        adj_mat = sp.bmat([
            [None, R], 
            [R.T, None]
        ], format='csr')
        
        rowsum = np.array(adj_mat.sum(axis=1))
        d_inv = np.power(rowsum, -0.5).flatten()
        d_inv[np.isinf(d_inv)] = 0.
        d_mat = sp.diags(d_inv)
        
        norm_adj = d_mat.dot(adj_mat).dot(d_mat)
        
        # Convert to PyTorch CSR Tensor (Much faster SPMM on GPU)
        # Note: PyTorch CSR requires int64 indices usually
        crow_indices = torch.from_numpy(norm_adj.indptr.astype(np.int64)).to(self._device)
        col_indices = torch.from_numpy(norm_adj.indices.astype(np.int64)).to(self._device)
        values = torch.from_numpy(norm_adj.data.astype(np.float32)).to(self._device)
        
        self.adj_norm = torch.sparse_csr_tensor(
            crow_indices, col_indices, values, 
            size=norm_adj.shape, device=self._device
        )
        print("Initialization Complete.")

    def _sparse_dropout(self, adj: Tensor, rate: float) -> Tensor:
        """Optimized sparse dropout for CSR tensors."""
        if rate == 0.0 or not self.training:
            return adj
        
        vals = adj.values()
        noise = torch.rand_like(vals)
        keep_mask = noise > rate
        new_vals = vals * keep_mask / (1.0 - rate)
        
        # Return new CSR tensor sharing indices
        return torch.sparse_csr_tensor(
            adj.crow_indices(), adj.col_indices(), new_vals, 
            size=adj.size(), device=adj.device
        )

    def forward_graph(self):
        """Propagates embeddings. Uses caching during inference."""
        # Check Cache
        if not self.training and not self._is_dirty and self._cached_embeddings is not None:
            return self._cached_embeddings

        # Initial Embeddings
        ego_embeddings = torch.cat([self.E_u_0, self.E_i_0], dim=0)
        all_embeddings = [ego_embeddings]
        
        G_u_list = [self.E_u_0]
        G_i_list = [self.E_i_0]
        
        current_E_u = self.E_u_0
        current_E_i = self.E_i_0
        
        adj = self._sparse_dropout(self.adj_norm, self.dropout)
        
        for layer in range(self.n_layers):
            with torch.autocast(device_type=self._device.type, enabled=False):
                # Convertiamo l'input denso in float32 per matchare la matrice sparsa
                ego_in = ego_embeddings.float()
                # adj è già float32. Il risultato sarà float32.
                ego_embeddings = torch.sparse.mm(adj, ego_in)
            
            all_embeddings.append(ego_embeddings)
            
            next_E_u, next_E_i = torch.split(ego_embeddings, [self.num_users, self.num_items])
            
            # 2. SVD Propagation
            # Qui possiamo lasciare che autocast gestisca i tipi (SVD è densa)
            vt_ei = torch.matmul(self.vt, current_E_i) 
            g_u = torch.matmul(self.u_mul_s, vt_ei)
            G_u_list.append(g_u)
            
            ut_eu = torch.matmul(self.ut, current_E_u)
            g_i = torch.matmul(self.v_mul_s, ut_eu)
            G_i_list.append(g_i)
            
            current_E_u = next_E_u
            current_E_i = next_E_i
            
        # Aggregate
        all_embeddings = torch.stack(all_embeddings, dim=1).sum(dim=1)
        E_u, E_i = torch.split(all_embeddings, [self.num_users, self.num_items])
        
        G_u = torch.stack(G_u_list, dim=0).sum(dim=0)
        G_i = torch.stack(G_i_list, dim=0).sum(dim=0)
        
        # Update Cache if evaluating
        if not self.training:
            self._cached_embeddings = (E_u, E_i, G_u, G_i)
            self._is_dirty = False
            
        return E_u, E_i, G_u, G_i

    def get_dataloader(self, interactions: Interactions, sessions: Sessions, **kwargs):
        return interactions.get_pos_neg_dataloader(self.batch_size)

    def train_step(self, batch: Any, *args, **kwargs) -> Tensor:
        self._is_dirty = True
        self._cached_embeddings = None
        
        users, pos_items, neg_items = [x.to(self._device) for x in batch]
        
        with torch.autocast(device_type=self._device.type, enabled=True):
            E_u, E_i, G_u, G_i = self.forward_graph()
            
            u_emb = E_u[users]
            pos_emb = E_i[pos_items]
            neg_emb = E_i[neg_items]
            
            gu_batch = G_u[users]
            eu_batch = u_emb
            gi_batch = G_i[pos_items]
            ei_batch = pos_emb
            
            reg_term = self.E_u_0.norm(2).pow(2) + self.E_i_0.norm(2).pow(2)
            
            loss, _, _ = fused_lightgcl_loss(
                u_emb, pos_emb, neg_emb,
                gu_batch, eu_batch,
                gi_batch, ei_batch,
                self.temp, self.lambda_1, self.lambda_2,
                reg_term
            )
            
        return loss

    def forward(self, users: Tensor, items: Tensor) -> Tensor:
        E_u, E_i, _, _ = self.forward_graph()
        return (E_u[users] * E_i[items]).sum(dim=-1)

    @torch.no_grad()
    def predict_full(self, user_indices: Tensor, train_batch: Any, *args, **kwargs) -> Tensor:
        user_indices = user_indices.to(self._device)
        E_u, E_i, _, _ = self.forward_graph()
        
        user_emb = E_u[user_indices]
        predictions = []
        for start_idx in range(0, self.num_items, self.block_size):
            end_idx = min(start_idx + self.block_size, self.num_items)
            item_indices = torch.arange(start_idx, end_idx, device=self._device)
            item_emb = E_i[item_indices]
            scores = torch.matmul(user_emb, item_emb.t())
            predictions.append(scores)
        return torch.cat(predictions, dim=1)

    @torch.no_grad()
    def predict_sampled(self, user_indices: Tensor, item_indices: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        user_indices = user_indices.to(self._device)
        item_indices = item_indices.to(self._device)
        
        E_u, E_i, _, _ = self.forward_graph()
        
        user_emb = E_u[user_indices]
        item_emb = E_i[item_indices.clamp(min=0)]
        
        if item_indices.dim() == 2:
            return torch.einsum('be,bce->bc', user_emb, item_emb)
        return (user_emb * item_emb).sum(dim=-1)