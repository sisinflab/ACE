import torch
from torch import nn, Tensor
from typing import Any, Optional, List

from framework.recommenders.base_recommender import (
    IterativeRecommender,
)
from framework.recommenders.layers import MLP
from custom_models.others.embloss import EmbLoss
from framework.utils.enums import DataLoaderType
from framework.data.dataset import Interactions
from torch.nn.init import xavier_normal_, xavier_uniform_, constant_
from framework.utils.registry import model_registry
from custom_models.others.context_recommender_utils import ContextRecommenderUtils


@model_registry.register(name="WideAndDeep")
class WideAndDeep(ContextRecommenderUtils, IterativeRecommender):

    embedding_size: int
    mlp_hidden_size: List[int]
    dropout: float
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

        # Check for optional value of block size
        self.block_size = kwargs.get("block_size", 50)

        # Ray Tune converts lists to tuples, convert back to list
        self.mlp_hidden_size = list(self.mlp_hidden_size)

        # Deep Part (DNN)
        self.num_fields = 2 + len(self.context_labels)

        # Input size for MLP is the concatenation of all embeddings
        input_dim = self.num_fields * self.embedding_size

        self.mlp_layers = MLP([input_dim] + self.mlp_hidden_size, self.dropout)

        # Final prediction layer for the Deep part
        self.deep_predict_layer = nn.Linear(self.mlp_hidden_size[-1], 1)

        # Losses
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.reg_loss = EmbLoss()

        # Initialize weights
        self.apply(self._init_weights)
        self.to(self._device)
        
    def _init_weights(self, module: nn.Module):
        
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

    def train_step(self, batch: Any, epoch: int, *args, **kwargs) -> Tensor:
        #! Move batch to device
        batch = [x.to(self._device) for x in batch]
        user, item, rating = batch
        # user, item, rating, contexts = batch
        
        #! Retrieve VA contexts
        contexts = self.items_details_train_va_tensor[item]

        prediction = self.forward(user, item, contexts)

        # Compute BCE loss
        loss = self.bce_loss(prediction, rating)

        # Compute L2 regularization on embeddings and biases
        reg_params = self.get_reg_params(user, item, contexts)
        reg_loss = self.reg_weight * self.reg_loss(*reg_params)

        return loss + reg_loss

    def forward(self, user: Tensor, item: Tensor, contexts: Tensor) -> Tensor:

        # Wide Part (Linear)
        wide_part = self.compute_first_order(user, item, contexts)

        # Deep Part (DNN)
        embeddings_list = [self.user_embedding(user), self.item_embedding(item)]
        for idx, name in enumerate(self.context_labels):
            embeddings_list.append(self.context_embedding[name](contexts[:, idx]))

        stacked_embeddings = torch.stack(embeddings_list, dim=1)
        batch_size = stacked_embeddings.shape[0]

        deep_input = stacked_embeddings.view(batch_size, -1)
        deep_output = self.mlp_layers(deep_input)
        deep_part = self.deep_predict_layer(deep_output).squeeze(-1)

        return wide_part + deep_part
        
    @torch.no_grad()
    def predict_full(
        self,
        user_indices: Tensor,
        *args: Any,
        item_indices: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:

        batch_size = user_indices.size(0)

        # --- Wide Part (User Fixed) ---
        # [batch_size]
        user_wide = self.global_bias + self.user_bias(user_indices).squeeze(-1)

        # --- Deep Part (User Fixed) ---
        # [batch_size, embedding_size]
        user_emb = self.user_embedding(user_indices)

        preds_list = []

        # Iterate through all items in memory-safe blocks
        for start in range(0, self.n_items, self.block_size):
            end = min(start + self.block_size, self.n_items)
            current_block_size = end - start

            # Item indices for this block
            items_block = torch.arange(start, end, device=user_indices.device)

            # Retrieve Contexts for this block of items
            # [block_size, n_contexts]
            contexts_block = self.items_details_train_va_tensor[items_block]

            # --- Item Embeddings and Bias ---
            # [block_size, embedding_size]
            item_emb = self.item_embedding(items_block)
            # [block_size]
            item_b = self.item_bias(items_block).squeeze(-1)

            # --- Context Embeddings and Bias ---
            ctx_emb_list = []
            ctx_bias_sum = torch.zeros(current_block_size, device=self._device)

            for idx, name in enumerate(self.context_labels):
                ctx_input = contexts_block[:, idx]
                
                # Wide: Accumulate bias
                ctx_bias_sum += self.context_bias[name](ctx_input).squeeze(-1)
                
                # Deep: Collect embedding
                ctx_emb_list.append(self.context_embedding[name](ctx_input))

            # --- Calculate Wide Part ---
            # user_wide: [B, 1], item_b: [1, block], ctx_bias_sum: [1, block]
            wide_pred = user_wide.unsqueeze(1) + item_b.unsqueeze(0) + ctx_bias_sum.unsqueeze(0)

            # --- Calculate Deep Part ---
            # We need to construct [User, Item, Contexts] for every pair
            
            # Expand User: [B, 1, E] -> [B, block, E]
            user_emb_exp = user_emb.unsqueeze(1).expand(-1, current_block_size, -1)
            
            # Expand Item: [1, block, E] -> [B, block, E]
            item_emb_exp = item_emb.unsqueeze(0).expand(batch_size, -1, -1)

            # Expand Contexts: [1, block, E] -> [B, block, E]
            ctx_emb_exp_list = [
                c.unsqueeze(0).expand(batch_size, -1, -1)
                for c in ctx_emb_list
            ]

            # Concatenate in order: User, Item, Contexts
            # [batch_size, block_size, num_fields * embedding_size]
            deep_input_block = torch.cat(
                [user_emb_exp, item_emb_exp] + ctx_emb_exp_list, dim=2
            )

            # Flatten for MLP
            # [batch_size * block_size, input_dim]
            deep_input_flat = deep_input_block.view(
                -1, self.num_fields * self.embedding_size
            )

            deep_out = self.mlp_layers(deep_input_flat)
            deep_pred = self.deep_predict_layer(deep_out).view(
                batch_size, current_block_size
            )

            # Sum and append
            preds_list.append(wide_pred + deep_pred)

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
            item_indices = item_indices.unsqueeze(1)  # [batch_size, 1]

        batch_size, pad_seq = item_indices.shape

        # Retrieve Contexts for the sampled items
        # [batch_size, pad_seq, n_contexts]
        contexts = self.items_details_train_va_tensor[item_indices]

        # --- Wide Part ---
        # User Bias: [batch_size, 1] -> [batch_size, pad_seq]
        user_wide = (self.global_bias + self.user_bias(user_indices)).expand(-1, pad_seq)
        
        # Item Bias: [batch_size, pad_seq]
        items_indices_safe = item_indices.clone()
        items_indices_safe[items_indices_safe == -1] = self.n_items  # Handle padding index
        
        item_b = self.item_bias(items_indices_safe).squeeze(-1)
        
        # Context Bias Sum
        ctx_bias_sum = torch.zeros(batch_size, pad_seq, device=self._device)
        
        # --- Deep Part Preparation ---
        # User Embedding: [batch_size, 1, E] -> [batch_size, pad_seq, E]
        user_emb_exp = self.user_embedding(user_indices).unsqueeze(1).expand(-1, pad_seq, -1)
        
        # Item Embedding: [batch_size, pad_seq, E]
        item_emb = self.item_embedding(items_indices_safe)
        
        ctx_emb_list = []

        # Process Contexts
        for idx, name in enumerate(self.context_labels):
            ctx_input = contexts[:, :, idx] # [batch_size, pad_seq]

            # Wide: Accumulate bias
            ctx_bias_sum += self.context_bias[name](ctx_input).squeeze(-1)

            # Deep: Collect embedding
            ctx_emb_list.append(self.context_embedding[name](ctx_input))

        # Total Wide
        wide_pred = user_wide + item_b + ctx_bias_sum

        # Total Deep Input
        deep_input_block = torch.cat(
            [user_emb_exp, item_emb] + ctx_emb_list, dim=2
        )

        deep_input_flat = deep_input_block.view(
            -1, self.num_fields * self.embedding_size
        )

        deep_out = self.mlp_layers(deep_input_flat)
        deep_pred = self.deep_predict_layer(deep_out).view(batch_size, pad_seq)

        return wide_pred + deep_pred
