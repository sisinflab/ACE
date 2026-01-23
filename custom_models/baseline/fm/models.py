import torch
from torch import nn, Tensor
from typing import Any, Optional

from framework.recommenders.base_recommender import (
IterativeRecommender,
)
from custom_models.others.layers import FactorizationMachine
from custom_models.others.embloss import EmbLoss
from framework.utils.enums import DataLoaderType
from framework.data.dataset import Interactions
from torch.nn.init import xavier_normal_, xavier_uniform_, constant_
from framework.utils.registry import model_registry
from custom_models.others.context_recommender_utils import ContextRecommenderUtils


@model_registry.register(name="FM")
class FM(ContextRecommenderUtils, IterativeRecommender):

    embedding_size: int
    reg_weight: float
    batch_size: int
    epochs: int
    learning_rate: float
    neg_samples: int
    weight_decay: float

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
        
        # FM Layer (Interaction Part - Second Order)
        self.fm = FactorizationMachine(reduce_sum=True)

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
        # Linear Part
        linear_part = self.compute_first_order(user, item, contexts)

        # Second Order (Interaction Part)
        embeddings_list = [self.user_embedding(user), self.item_embedding(item)]
        for idx, name in enumerate(self.context_labels):
            embeddings_list.append(self.context_embedding[name](contexts[:, idx]))

        fm_input = torch.stack(embeddings_list, dim=1)
        interaction_part = self.fm(fm_input).squeeze(-1)

        return linear_part + interaction_part

    @torch.no_grad()
    def predict_full(
        self,
        user_indices: Tensor,
        *args: Any,
        item_indices: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        # Linear Fixed
        fixed_linear = self.global_bias + self.user_bias(user_indices).squeeze(-1)

        # FM Fixed Accumulators
        sum_v_fixed = self.user_embedding(user_indices)
        sum_sq_v_fixed = sum_v_fixed.pow(2)

        # Process Contexts
        for idx, name in enumerate(self.context_labels):
            ctx_input = contexts[:, idx]

            # Linear
            fixed_linear += self.context_bias[name](ctx_input).squeeze(-1)

            # Interaction
            ctx_emb = self.context_embedding[name](ctx_input)
            sum_v_fixed += ctx_emb
            sum_sq_v_fixed += ctx_emb.pow(2)

        # Case 'full': prediction on all items
        item_linear = self.item_bias.weight[:-1].squeeze(-1)  # [n_items]
        item_emb = self.item_embedding.weight[:-1, :]  # [n_items, embedding_size]

        final_linear = fixed_linear.unsqueeze(1) + item_linear.unsqueeze(
            0
        )  # [batch_size, n_items]

        # FM Interaction
        sum_v_fixed_exp = sum_v_fixed.unsqueeze(
            1
        )  # [batch_size, 1, embedding_size]
        sum_sq_v_fixed_exp = sum_sq_v_fixed.unsqueeze(1)
        item_emb_exp = item_emb.unsqueeze(0)  # [1, n_items, embedding_size]

        # Calculate (Sum V)^2 = (V_fixed + V_item)^2
        sum_all_sq = (sum_v_fixed_exp + item_emb_exp).pow(2)

        # Calculate Sum V^2 = (V_fixed^2 + V_item^2)
        sum_sq_all = sum_sq_v_fixed_exp + item_emb_exp.pow(2)

        # Final interaction term
        interaction = 0.5 * (sum_all_sq - sum_sq_all).sum(dim=2)

        return final_linear + interaction
    
    @torch.no_grad()
    def predict_sampled(
        self,
        user_indices: Tensor,
        *args: Any,
        item_indices: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        """
        Highly optimized prediction using full vectorization.
        Instead of looping and adding, we stack all embeddings (User, Item, Contexts)
        and perform a single reduction operation.
        """
        # 1. Shape Handling
        if item_indices.dim() == 1:
            item_indices = item_indices.unsqueeze(1)
            
        batch_size, seq_len = item_indices.shape

        # 2. Retrieve Context Indices [batch_size, seq_len, n_contexts]
        contexts = self.items_details_train_va_tensor[item_indices]

        u_bias = (self.global_bias + self.user_bias(user_indices)).expand(-1, seq_len)
        
        # 2. Item Bias
        # Shape: [batch_size, seq_len]
        items_indices_safe = item_indices.clone()
        items_indices_safe[items_indices_safe == -1] = self.n_items  # Handle padding index
        
        i_bias = self.item_bias(items_indices_safe).squeeze(-1)
        
        # 3. Context Biases
        # List comprehension is faster than explicit for-loop with +=
        # We retrieve all context biases at once.
        c_biases = [
            self.context_bias[name](contexts[..., i]).squeeze(-1) 
            for i, name in enumerate(self.context_labels)
        ]
        
        # Stack and Sum: [n_contexts + 2, batch_size, seq_len] -> sum(dim=0)
        # We stack user, item and all context biases together
        all_biases = torch.stack([u_bias, i_bias] + c_biases)
        final_linear = all_biases.sum(dim=0)

        # 1. User Embedding
        # Shape: [batch_size, 1, emb_size] -> expand -> [batch_size, seq_len, emb_size]
        u_emb = self.user_embedding(user_indices).unsqueeze(1).expand(-1, seq_len, -1)

        # 2. Item Embedding
        # Shape: [batch_size, seq_len, emb_size]
        i_emb = self.item_embedding(items_indices_safe)

        # 3. Context Embeddings
        # Retrieve all context embeddings into a list
        c_embs = [
            self.context_embedding[name](contexts[..., i])
            for i, name in enumerate(self.context_labels)
        ]

        # 4. Vectorized FM Calculation
        # Stack everything into a single tensor: [n_fields, batch_size, seq_len, emb_size]
        # n_fields = 2 (User + Item) + n_contexts
        all_embs = torch.stack([u_emb, i_emb] + c_embs)

        # FM Formula: 0.5 * ( (Sum V)^2 - Sum (V^2) )
        # We perform the sum over the 0-th dimension (the fields)
        sum_v = all_embs.sum(dim=0)         # [batch_size, seq_len, emb_size]
        sum_sq_v = all_embs.pow(2).sum(dim=0) # [batch_size, seq_len, emb_size]

        # Final Interaction
        interaction = 0.5 * (sum_v.pow(2) - sum_sq_v).sum(dim=-1)

        return final_linear + interaction
    