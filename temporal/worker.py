"""Temporal worker process for the MNIST ML pipeline.

Connects to the Temporal server, registers the workflow and all six
activities, then runs until interrupted. Start with:

    python -m temporal.worker
"""

import asyncio
import logging
import os
import sys

# Allow running from any directory (e.g. `cd temporal && python worker.py`)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from temporalio.client import Client
from temporalio.worker import Worker

from temporal.config import TEMPORAL_HOST, TASK_QUEUE
from temporal.workflows import (
    MNISTPipelineWorkflow,
    download_data,
    preprocess_data,
    tune_hyperparams,
    train_model,
    evaluate_model,
    export_model,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def main() -> None:
    """Connect to Temporal and run the worker until cancelled."""
    logger.info(f"Connecting to Temporal at {TEMPORAL_HOST}")
    client = await Client.connect(TEMPORAL_HOST)

    logger.info(f"Starting worker on task queue '{TASK_QUEUE}'")
    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[MNISTPipelineWorkflow],
        activities=[
            download_data,
            preprocess_data,
            tune_hyperparams,
            train_model,
            evaluate_model,
            export_model,
        ],
    )
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
