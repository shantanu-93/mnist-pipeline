"""Configuration for the Temporal ML pipeline worker and workflows."""

import os
from datetime import timedelta
from temporalio.common import RetryPolicy

RAY_SERVICE_URL = os.getenv("RAY_SERVICE_URL", "http://localhost:8000")
TEMPORAL_HOST = os.getenv("TEMPORAL_HOST", "localhost:7233")
TASK_QUEUE = "ml-pipeline-queue"

DEFAULT_RETRY_POLICY = RetryPolicy(
    initial_interval=timedelta(seconds=5),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(minutes=2),
    maximum_attempts=3,
)

TRAIN_RETRY_POLICY = RetryPolicy(
    initial_interval=timedelta(seconds=10),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(minutes=5),
    maximum_attempts=2,
)
