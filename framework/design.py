import argparse
import time
from argparse import Namespace

from framework.common import initialize_datasets
from framework.data.reader import ReaderFactory
from framework.utils.callback import FrameworkCallback
from framework.utils.config import load_design_configuration, load_callback
from framework.utils.helpers import retrieve_evaluation_dataloader
from framework.utils.logger import logger
from framework.utils.registry import model_registry
from framework.recommenders.loops import train_loop
from framework.recommenders.base_recommender import IterativeRecommender
from framework.evaluation.evaluator import Evaluator


def main(args: Namespace):
    """Main function to start the design pipeline.

    During the design execution you can test your custom models
    and debug them using a simpler version of the train pipeline.
    """
    logger.msg("Starting the Design Pipeline.")
    experiment_start_time = time.time()

    # Configuration loading
    config = load_design_configuration(args.config)

    # Load custom callback if specified
    callback: FrameworkCallback = load_callback(
        config.general.callback,
        *config.general.callback.args,
        **config.general.callback.kwargs,
    )

    # Initialize I/O modules
    reader = ReaderFactory.get_reader(config=config)

    # Load datasets using common utility
    main_dataset, _, _ = initialize_datasets(
        reader=reader,
        callback=callback,
        config=config,
    )

    # Create instance of main evaluator used to evaluate the main dataset
    evaluator = Evaluator(
        list(config.evaluation.metrics),
        list(config.evaluation.top_k),
        train_set=main_dataset.train_set.get_sparse(),
        beta=config.evaluation.beta,
        pop_ratio=config.evaluation.pop_ratio,
        compute_per_user=False,
        feature_lookup=main_dataset.get_features_lookup(),
        user_cluster=main_dataset.get_user_cluster(),
        item_cluster=main_dataset.get_item_cluster(),
    )

    # Experiment device
    device = config.general.device

    data_preparation_time = time.time() - experiment_start_time
    logger.positive(
        f"Data preparation completed in {data_preparation_time:.2f} seconds."
    )

    for model_name, params in config.models.items():
        model = model_registry.get(
            name=model_name,
            params=params,
            interactions=main_dataset.train_set,
            device=device,
            seed=42,
            info=main_dataset.info(),
            **main_dataset.get_stash(),
        )

        if isinstance(model, IterativeRecommender):
            train_loop(model, main_dataset, model.epochs)

        # Callback on training complete
        callback.on_training_complete(model=model)

        # Retrieve appropriate evaluation dataloader
        dataloader = retrieve_evaluation_dataloader(
            dataset=main_dataset,
            strategy=config.evaluation.strategy,
            num_negatives=config.evaluation.num_negatives,
        )

        # Evaluation on main dataset
        evaluator.evaluate(
            model=model,
            dataloader=dataloader,
            strategy=config.evaluation.strategy,
            dataset=main_dataset,
            device=str(model._device),
            verbose=True,
        )
        results = evaluator.compute_results()
        evaluator.print_console(results, "Test", config.evaluation.max_metric_per_row)

        # Callback after complete evaluation
        callback.on_evaluation_complete(
            model=model,
            params=params,
            results=results,
        )

    logger.positive("Design pipeline executed successfully. Framework is shutting down.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        action="store",
        required=True,
        help="Config file local path",
    )
    args = parser.parse_args()
    main(args)
