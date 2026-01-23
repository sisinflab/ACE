import torch
from torch import nn, Tensor
from typing import Any, Optional, List

from framework.recommenders.base_recommender import (
    IterativeRecommender
)
from framework.recommenders.layers import MLP
from custom_models.others.embloss import EmbLoss
from framework.utils.enums import DataLoaderType
from framework.data.dataset import Interactions
from torch.nn.init import xavier_normal_, xavier_uniform_, constant_
from framework.utils.registry import model_registry
from custom_models.others.context_recommender_utils import ContextRecommenderUtils


@model_registry.register(name="DCNv2")
class DCNv2(ContextRecommenderUtils, IterativeRecommender):

    embedding_size: int
    mlp_hidden_size: List[int]
    cross_layer_num: int
    dropout: float
    model_structure: str
    use_mixed: bool
    expert_num: int
    low_rank: int
    reg_weight: float
    weight_decay: float
    batch_size: int
    epochs: int
    learning_rate: float
    neg_samples: int

    def __init__(
        self,
        params: dict,
        interactions: Interactions,
        info: dict,
        *args: Any,
        seed: int = 42,
        **kwargs: Any,
    ):
        super().__init__(params, interactions, info, *args, seed=seed, **kwargs)
        
        #! Load item details from stash
        self.items_details = kwargs.get("items_details_binned", None)
        if self.items_details is None:
            raise ValueError("The model requires 'items_details_binned' in kwargs.")
        
        #! Drop NaNs on internal_id column (internal_id is the index)
        self.items_details_train = self.items_details[self.items_details.index.notna()]
        
        #! Get item details VA, ordering the dataframe by internal_id index
        self.items_details_train_va = self.items_details_train.sort_index()[['v', 'a']]
        
        #! Convert to tensor
        self.items_details_train_va_tensor = torch.tensor(
            self.items_details_train_va.values,
            device=self._device,
            dtype=torch.long,
        )

        self.block_size = kwargs.get("block_size", 50)
        self.mlp_hidden_size = list(self.mlp_hidden_size)

        # Input Dimensions
        self.num_fields = 2 + len(self.context_labels)
        self.input_dim = self.num_fields * self.embedding_size

        if self.use_mixed:
            self.cross_u = nn.Parameter(
                torch.randn(
                    self.cross_layer_num, self.expert_num, self.input_dim, self.low_rank
                )
            )
            # V: [Layers, Experts, Input, Rank]
            self.cross_v = nn.Parameter(
                torch.randn(
                    self.cross_layer_num, self.expert_num, self.input_dim, self.low_rank
                )
            )
            # C: [Layers, Experts, Rank, Rank]
            self.cross_c = nn.Parameter(
                torch.randn(
                    self.cross_layer_num, self.expert_num, self.low_rank, self.low_rank
                )
            )

            self.gating = nn.ModuleList(
                [
                    nn.Linear(self.input_dim, self.expert_num)
                    for _ in range(self.cross_layer_num)
                ]
            )
        else:
            self.cross_w = nn.Parameter(
                torch.randn(self.cross_layer_num, self.input_dim, self.input_dim)
            )

        # Bias: [Layers, Input]
        self.cross_b = nn.Parameter(torch.zeros(self.cross_layer_num, self.input_dim))

        # Deep Network (MLP)
        self.mlp_layers = MLP([self.input_dim] + self.mlp_hidden_size, self.dropout)

        # Prediction Layer
        if self.model_structure == "parallel":
            final_dim = self.input_dim + self.mlp_hidden_size[-1]
        elif self.model_structure == "stacked":
            final_dim = self.mlp_hidden_size[-1]
        else:
            raise ValueError(
                f"Model structure {self.model_structure} not supported. "
                "Model structure supported are 'parallel' and 'stacked'."
            )

        self.predict_layer = nn.Linear(final_dim, 1)

        # Losses
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.reg_loss = EmbLoss()

        # Initialize weights
        self.apply(self._init_weights)
        self.to(self._device)
        
    def _init_weights(self, module: nn.Module):
        """A comprehensive default weight initialization method.
        This method is called recursively by `self.apply(self._init_weights)`
        and handles the most common layer types found in recommendation models.

        It can be overridden by subclasses for model-specific initialization.

        The default strategies are:
        - Xavier Normal for Linear, Embedding, and Convolutional layers.
        - Xavier Uniform for Recurrent layers (GRU, LSTM).
        - Identity-like initialization for LayerNorm.
        - Zeros for all biases.

        Args:
            module (nn.Module): The module to initialize.
        """
        # --- Layers with standard weight matrices ---
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            xavier_normal_(module.weight.data)
            if hasattr(module, "bias") and module.bias is not None:
                constant_(module.bias.data, 0)

        # --- Embedding Layer ---
        elif isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)

        # --- Recurrent Layers ---
        elif isinstance(module, (nn.GRU, nn.LSTM, nn.RNN)):
            for name, param in module.named_parameters():
                if "weight_ih" in name or "weight_hh" in name:
                    xavier_uniform_(param.data)
                elif "bias" in name:
                    constant_(param.data, 0)

        # --- Normalization Layers ---
        elif isinstance(module, nn.LayerNorm):
            constant_(module.bias.data, 0)
            constant_(module.weight.data, 1.0)

    def _cross_network_matrix(self, x_0: Tensor) -> Tensor:
        """Standard DCNv2 (Matrix).

        Equation: x_{l+1} = x_0 * (W_l * x_l + b_l) + x_l
        """
        x_l = x_0
        for i in range(self.cross_layer_num):
            wl_xl = torch.matmul(x_l, self.cross_w[i])

            # Add bias
            wl_xl = wl_xl + self.cross_b[i]

            # Element-wise product with x_0 and add residual
            x_l = x_0 * wl_xl + x_l

        return x_l

    def _cross_network_mixed(self, x_0: Tensor) -> Tensor:
        """Mixed DCNv2 (MoE + Low Rank).

        Vectorized implementation using einsum to avoid loops over experts.
        """
        x_l = x_0  # [batch_size, input_dim]

        for i in range(self.cross_layer_num):
            # Gating
            # [batch_size, expert_num]
            gating_score = self.gating[i](x_l)
            gating_prob = torch.softmax(gating_score, dim=1)

            xl_v = torch.einsum("bi, eir -> ber", x_l, self.cross_v[i])
            xl_v = torch.tanh(xl_v)  # [batch_size, expert_num, low_rank]

            xl_c = torch.einsum("ber, err -> ber", xl_v, self.cross_c[i])
            xl_c = torch.tanh(xl_c)  # [batch_size, expert_num, low_rank]

            expert_outputs = torch.einsum("ber, eir -> bei", xl_c, self.cross_u[i])

            expert_outputs = expert_outputs + self.cross_b[i].unsqueeze(0).unsqueeze(0)

            expert_outputs = x_0.unsqueeze(1) * expert_outputs

            moe_output = torch.sum(expert_outputs * gating_prob.unsqueeze(-1), dim=1)

            x_l = moe_output + x_l

        return x_l

    def _compute_logits(self, dcn_input: Tensor) -> Tensor:
        """Core logic shared between forward and predict."""

        if self.use_mixed:
            cross_output = self._cross_network_mixed(dcn_input)
        else:
            cross_output = self._cross_network_matrix(dcn_input)

        if self.model_structure == "parallel":
            deep_output = self.mlp_layers(dcn_input)
            stack = torch.cat([cross_output, deep_output], dim=-1)
        else:
            deep_output = self.mlp_layers(cross_output)
            stack = deep_output

        # Prediction
        output = self.predict_layer(stack)
        return output
    
    def train_step(self, batch: Any, *args, **kwargs) -> Tensor:
        #! Move batch to device
        batch = [x.to(self._device) for x in batch]
        user, item, rating = batch
        
        #! Retrieve VA contexts
        contexts = self.items_details_train_va_tensor[item]

        prediction = self.forward(user, item, contexts)
        
        loss = self.bce_loss(prediction, rating)

        reg_params = self.get_reg_params(user, item, contexts)
        reg_loss = self.reg_weight * self.reg_loss(*reg_params)

        return loss + reg_loss
    
    def forward(self, user: Tensor, item: Tensor, contexts: Tensor) -> Tensor:
        
        # Retrieve Embeddings
        u_emb = self.user_embedding(user)
        i_emb = self.item_embedding(item)
        ctx_emb_list = [
            self.context_embedding[name](contexts[:, idx])
            for idx, name in enumerate(self.context_labels)
        ]

        # Stack and Flatten
        embeddings_list = [u_emb, i_emb] + ctx_emb_list
        dcn_input = torch.cat(embeddings_list, dim=1)

        # Compute
        output = self._compute_logits(dcn_input)

        return output.squeeze(-1)
    
    @torch.no_grad()
    def predict_full(
        self,
        user_indices: Tensor,
        *args: Any,
        item_indices: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        """Prediction on all items (Full Rank).
        
        Args:
            user_indices (Tensor): Batch of user indices [batch_size].
            item_indices (Optional[Tensor]): Ignored in predict_full, assumes all items.
        
        Returns:
            Tensor: Score matrix [batch_size, n_items].
        """
        batch_size = user_indices.size(0)

        # 1. Pre-fetch User Embeddings (Constant for all items)
        # Shape: [batch_size, emb_size]
        user_emb = self.user_embedding(user_indices)

        preds_list = []
        
        # 2. Iterate over items in blocks to save memory
        for start in range(0, self.n_items, self.block_size):
            end = min(start + self.block_size, self.n_items)
            
            # Create item indices for this block
            items_block = torch.arange(start, end, device=self._device)
            current_block_size = end - start
            
            # Retrieve Contexts for this block of items
            # Shape: [block_size, n_contexts]
            ctx_block = self.items_details_train_va_tensor[items_block]
            
            # Retrieve Item Embeddings
            # Shape: [block_size, emb_size]
            i_emb = self.item_embedding(items_block)
            
            # Retrieve Context Embeddings
            # List of [block_size, emb_size]
            c_embs = [
                self.context_embedding[name](ctx_block[:, i]) 
                for i, name in enumerate(self.context_labels)
            ]
            
            # Expand User: [batch, 1, emb] -> [batch, block, emb]
            u_exp = user_emb.unsqueeze(1).expand(-1, current_block_size, -1)
            
            # Expand Item: [1, block, emb] -> [batch, block, emb]
            i_exp = i_emb.unsqueeze(0).expand(batch_size, -1, -1)
            
            # Expand Contexts: [1, block, emb] -> [batch, block, emb]
            c_exp_list = [c.unsqueeze(0).expand(batch_size, -1, -1) for c in c_embs]
            dcn_input_block = torch.cat([u_exp, i_exp] + c_exp_list, dim=2)
            
            # Flatten for MLP/CrossNet: [batch * block, input_dim]
            dcn_input_flat = dcn_input_block.reshape(-1, self.input_dim)

            # Compute Logits
            logits = self._compute_logits(dcn_input_flat)
            
            # Reshape back to [batch, block] and append
            preds_list.append(logits.view(batch_size, current_block_size))

        return torch.cat(preds_list, dim=1)

    @torch.no_grad()
    def predict_sampled(
        self,
        user_indices: Tensor,
        *args: Any,
        item_indices: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        if item_indices.dim() == 1:
            item_indices = item_indices.unsqueeze(1)
            
        batch_size, seq_len = item_indices.shape

        # 2. Handle Padding (Safety check similar to FM)
        items_indices_safe = item_indices.clone()
        
        mask_padding = (items_indices_safe == -1)
        if mask_padding.any():
            items_indices_safe[mask_padding] = 0 #! 0 or self.n_items? Noi lo facciamo post del 3. Retrieve Contexts in fm ma con self.n_items non con 0

        # 3. Retrieve Contexts
        contexts = self.items_details_train_va_tensor[items_indices_safe]

        # 4. Retrieve Embeddings
        
        u_emb = self.user_embedding(user_indices).unsqueeze(1).expand(-1, seq_len, -1)
        
        # Item: [batch, seq, emb]
        i_emb = self.item_embedding(items_indices_safe)
        
        # Contexts: List of [batch, seq, emb]
        c_embs = [
            self.context_embedding[name](contexts[..., i])
            for i, name in enumerate(self.context_labels)
        ]

        # 5. Concatenate
        dcn_input = torch.cat([u_emb, i_emb] + c_embs, dim=-1)
        
        # 6. Compute
        dcn_input_flat = dcn_input.view(-1, self.input_dim)
        
        logits = self._compute_logits(dcn_input_flat)
        
        return logits.view(batch_size, seq_len)