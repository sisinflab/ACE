from typing import Any, List

import pandas as pd

from framework.data.dataset.dataset import Dataset
from framework.utils.callback import FrameworkCallback


class EnrichDatasetWithVA(FrameworkCallback):

    def on_dataset_creation(
        self,
        main_dataset: Dataset,
        validation_folds: List[Dataset],
        *args: Any,
        **kwargs: Any,
    ):
        # Load item details
        items_details = pd.read_csv("datasets/amazon_digital_music/amazon_digital_music.item_details_gemini-2.5-flash-lite-avg.csv")
        
        # Get the item mapping
        item_mapping = main_dataset.info().get("item_mapping", None)
        
        # copy item internal IDs to items_details
        items_details['internal_id'] = items_details['id'].map(item_mapping)
        
        # set index to internal_id
        items_details.set_index('internal_id', inplace=True)
        
        # Push the item details to the dataset stash
        main_dataset.add_to_stash("items_details", items_details)
        
        # Create binned versions of V and A
        n_bins = kwargs.get("n_context_bins", 20)  # Default to 20 bins if not specified
        
        items_details_binned = items_details.copy()
        for context_name in ['v', 'a']:
            
            # Create bins
            items_details_binned[context_name] = pd.cut(
                items_details_binned[context_name],
                bins=n_bins,
                labels=False,
                include_lowest=True
            )
        
        # Push the binned item details to the dataset stash
        main_dataset.add_to_stash("items_details_binned", items_details_binned)
