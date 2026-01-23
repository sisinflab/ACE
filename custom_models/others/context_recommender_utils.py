from typing import Any, Optional, List

import torch
from torch import nn, Tensor

from framework.data.dataset import Interactions, Sessions


class ContextRecommenderUtils:

    # Type hints used in general mixin implementations
    n_users: int
    n_items: int
    embedding_size: int
    batch_size: int
    neg_samples: int

    def __init__(
        self,
        params: dict,
        interactions: Interactions,
        info: dict,
        *args: Any,
        **kwargs: Any,
    ):
        
        #! Get information from dataset info
        self.n_users = info.get("users", None)
        self.n_items = info.get("items", None)
        
        #! Load item details from stash
        self.items_details = kwargs.get("items_details", None)
        if self.items_details is None:
            raise ValueError("The model requires 'items_details' in kwargs.")
        
        #! Load binned item details from stash
        self.items_details_binned = kwargs.get("items_details_binned", None)
        if self.items_details_binned is None:
            raise ValueError("The model requires 'items_details_binned' in kwargs.")
        
        #! Get the context dimensions from items_details columns
        self.context_dims: dict = {}
        for context_name in ['v', 'a']:
            self.context_dims[context_name] = self.items_details_binned[context_name].max() + 1
        
        # Context info extraction
        #! self.context_dims: dict = info.get("context_dims", None)
        if self.context_dims is None:
            raise ValueError(
                f"The model {self.__class__.__name__} is contextual model. "
                "Contextual dimensions are required inside the info dictionary."
            )
        self.context_labels = list(self.context_dims.keys())

        # Call super init to populate n_users, n_items, embedding_size
        super().__init__(params, interactions, info, *args, **kwargs)  # type: ignore[call-arg]

        # Define Embeddings (Latent Factors)
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.item_embedding = nn.Embedding(
            self.n_items + 1, self.embedding_size, padding_idx=self.n_items
        )
        self.context_embedding = nn.ModuleDict(
            {
                name: nn.Embedding(dims, self.embedding_size)
                for name, dims in self.context_dims.items()
            }
        )

        # Define Biases (Standard Linear Infrastructure)
        self.global_bias = nn.Parameter(torch.zeros(1))
        self.user_bias = nn.Embedding(self.n_users, 1)
        self.item_bias = nn.Embedding(self.n_items + 1, 1, padding_idx=self.n_items)
        self.context_bias = nn.ModuleDict(
            {name: nn.Embedding(dims, 1) for name, dims in self.context_dims.items()}
        )

    def get_dataloader(
        self,
        interactions: Interactions,
        sessions: Sessions,
        low_memory: bool = False,
        **kwargs,
    ):
        return interactions.get_item_rating_dataloader(
            neg_samples=self.neg_samples,
            batch_size=self.batch_size,
        )

    def compute_first_order(
        self, user: Tensor, item: Tensor, contexts: Tensor
    ) -> Tensor:
        linear_part = (
            self.global_bias
            + self.user_bias(user).squeeze(-1)
            + self.item_bias(item).squeeze(-1)
        )

        for idx, name in enumerate(self.context_labels):
            ctx_input = contexts[:, idx]
            linear_part += self.context_bias[name](ctx_input).squeeze(-1)

        return linear_part

    def get_reg_params(
        self, user: Tensor, item: Tensor, contexts: Tensor
    ) -> List[Tensor]:
        reg_params = [
            self.user_embedding(user),
            self.item_embedding(item),
            self.user_bias(user),
            self.item_bias(item),
        ]

        for idx, name in enumerate(self.context_labels):
            ctx_input = contexts[:, idx]
            reg_params.append(self.context_embedding[name](ctx_input))
            reg_params.append(self.context_bias[name](ctx_input))

        return reg_params
