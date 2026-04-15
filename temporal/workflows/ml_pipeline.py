"""Temporal workflow that orchestrates the full MNIST ML pipeline.

The workflow chains six activities sequentially:
  download -> preprocess -> tune -> train -> evaluate -> export

Each activity is an HTTP call to the Ray service — the workflow itself
has no ML dependencies and runs purely inside the Temporal worker.
"""

from datetime import timedelta

from temporalio import workflow
from temporalio.exceptions import ApplicationError

with workflow.unsafe.imports_passed_through():
    from temporal.config import DEFAULT_RETRY_POLICY, TRAIN_RETRY_POLICY
    from temporal.models import (
        PipelineConfig, PipelineResult,
        DownloadInput, PreprocessInput, TuneInput,
        TrainInput, EvalInput, ExportInput,
    )
    from temporal.workflows.activities import (
        download_data, preprocess_data, tune_hyperparams,
        train_model, evaluate_model, export_model,
    )


@workflow.defn
class MNISTPipelineWorkflow:
    """End-to-end MNIST training pipeline managed by Temporal.

    Accepts a PipelineConfig and returns a PipelineResult with the
    exported model path, version, accuracy, and best hyperparameters.
    """

    @workflow.run
    async def run(self, config: PipelineConfig) -> PipelineResult:
        workflow.logger.info(f"Starting MNIST pipeline for dataset={config.dataset}")

        # Step 1: Download raw data
        download_result = await workflow.execute_activity(
            download_data,
            DownloadInput(dataset=config.dataset),
            start_to_close_timeout=timedelta(minutes=5),
            retry_policy=DEFAULT_RETRY_POLICY,
        )

        # Step 2: Preprocess (normalize, split train/val/test)
        preprocess_result = await workflow.execute_activity(
            preprocess_data,
            PreprocessInput(
                raw_data_bucket=download_result.data_bucket,
                val_split=config.val_split,
            ),
            start_to_close_timeout=timedelta(minutes=10),
            retry_policy=DEFAULT_RETRY_POLICY,
        )

        # Step 3: Hyperparameter tuning via Ray Tune
        tune_result = await workflow.execute_activity(
            tune_hyperparams,
            TuneInput(
                data_bucket=preprocess_result.processed_bucket,
                num_samples=config.tune_trials,
                max_epochs_per_trial=config.max_epochs_per_trial,
            ),
            start_to_close_timeout=timedelta(minutes=30),
            retry_policy=DEFAULT_RETRY_POLICY,
        )

        # Step 4: Full training with best hyperparameters
        best = tune_result.best_config
        train_result = await workflow.execute_activity(
            train_model,
            TrainInput(
                data_bucket=preprocess_result.processed_bucket,
                lr=best.get("lr", 0.01),
                batch_size=best.get("batch_size", 64),
                epochs=config.epochs,
            ),
            start_to_close_timeout=timedelta(minutes=60),
            retry_policy=TRAIN_RETRY_POLICY,
        )

        # Step 5: Evaluate on test set and check quality gate
        eval_result = await workflow.execute_activity(
            evaluate_model,
            EvalInput(
                checkpoint_path=train_result.checkpoint_path,
                data_bucket=preprocess_result.processed_bucket,
                min_accuracy=config.min_accuracy,
            ),
            start_to_close_timeout=timedelta(minutes=10),
            retry_policy=DEFAULT_RETRY_POLICY,
        )

        if not eval_result.passed_quality_gate:
            raise ApplicationError(
                f"Quality gate failed: accuracy {eval_result.accuracy:.4f} "
                f"< minimum {config.min_accuracy}",
                non_retryable=True,
            )

        # Step 6: Export the trained model
        export_result = await workflow.execute_activity(
            export_model,
            ExportInput(checkpoint_path=train_result.checkpoint_path),
            start_to_close_timeout=timedelta(minutes=5),
            retry_policy=DEFAULT_RETRY_POLICY,
        )

        workflow.logger.info(
            f"Pipeline complete: model={export_result.model_path}, "
            f"accuracy={eval_result.accuracy:.4f}"
        )

        return PipelineResult(
            model_path=export_result.model_path,
            model_version=export_result.model_version,
            accuracy=eval_result.accuracy,
            best_hyperparams=tune_result.best_config,
            classification_report=eval_result.classification_report,
        )
