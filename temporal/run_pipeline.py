"""CLI client to start the MNIST pipeline workflow on Temporal.

Usage:
    python -m temporal.run_pipeline
    python -m temporal.run_pipeline --epochs 10 --tune-trials 8 --min-accuracy 0.97
"""

import argparse
import asyncio
import logging
import os
import sys
import uuid

# Allow running from any directory (e.g. `cd temporal && python run_pipeline.py`)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from temporalio.client import Client

from temporal.config import TEMPORAL_HOST, TASK_QUEUE
from temporal.models import PipelineConfig
from temporal.workflows.ml_pipeline import MNISTPipelineWorkflow

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch MNIST ML pipeline on Temporal")
    parser.add_argument("--dataset", default="mnist", help="Dataset name (default: mnist)")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs (default: 5)")
    parser.add_argument("--tune-trials", type=int, default=6, help="Number of tuning trials (default: 6)")
    parser.add_argument("--max-epochs-per-trial", type=int, default=2, help="Max epochs per tuning trial (default: 2)")
    parser.add_argument("--min-accuracy", type=float, default=0.95, help="Quality gate threshold (default: 0.95)")
    parser.add_argument("--val-split", type=float, default=0.083, help="Validation split ratio (default: 0.083)")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    config = PipelineConfig(
        dataset=args.dataset,
        val_split=args.val_split,
        tune_trials=args.tune_trials,
        max_epochs_per_trial=args.max_epochs_per_trial,
        epochs=args.epochs,
        min_accuracy=args.min_accuracy,
    )

    workflow_id = f"mnist-pipeline-{uuid.uuid4().hex[:8]}"
    logger.info(f"Connecting to Temporal at {TEMPORAL_HOST}")
    client = await Client.connect(TEMPORAL_HOST)

    logger.info(f"Starting workflow {workflow_id} with config: {config}")
    result = await client.execute_workflow(
        MNISTPipelineWorkflow.run,
        config,
        id=workflow_id,
        task_queue=TASK_QUEUE,
    )

    logger.info("Pipeline completed successfully!")
    logger.info(f"  Model path:    {result.model_path}")
    logger.info(f"  Model version: {result.model_version}")
    logger.info(f"  Accuracy:      {result.accuracy:.4f}")
    logger.info(f"  Best params:   {result.best_hyperparams}")
    logger.info(f"  Report:        {result.classification_report}")


if __name__ == "__main__":
    asyncio.run(main())
