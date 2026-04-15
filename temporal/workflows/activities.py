"""Temporal activities that delegate ML work to the Ray service via HTTP.

Each activity POSTs a JSON payload to a Ray Serve endpoint and maps
the response back into a typed dataclass. The Temporal worker has ZERO
ML dependencies — only httpx for HTTP and temporalio for the framework.
"""

import dataclasses
import logging

import httpx
from temporalio import activity
from temporalio.exceptions import ApplicationError

from temporal.config import RAY_SERVICE_URL
from temporal.models import (
    DownloadInput, DownloadResult,
    PreprocessInput, PreprocessResult,
    TuneInput, TuneResult,
    TrainInput, TrainResult,
    EvalInput, EvalResult,
    ExportInput, ExportResult,
)

logger = logging.getLogger(__name__)


async def _post(path: str, payload: dict, timeout: float = 300.0) -> dict:
    """POST to the Ray service and return parsed JSON.

    - 4xx responses become non-retryable ApplicationErrors (bad input).
    - 5xx responses raise httpx.HTTPStatusError so Temporal retries.
    """
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{RAY_SERVICE_URL}{path}", json=payload)
        if 400 <= resp.status_code < 500:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise ApplicationError(
                f"Client error on {path}: {detail}",
                non_retryable=True,
            )
        resp.raise_for_status()
        return resp.json()


@activity.defn
async def download_data(input: DownloadInput) -> DownloadResult:
    """Download raw dataset via the Ray service."""
    logger.info(f"Downloading dataset: {input.dataset}")
    data = await _post("/data/download", dataclasses.asdict(input))
    logger.info(f"Download complete: {data['num_train']} train, {data['num_test']} test")
    return DownloadResult(**data)


@activity.defn
async def preprocess_data(input: PreprocessInput) -> PreprocessResult:
    """Normalize, split, and prepare data for training."""
    logger.info(f"Preprocessing data from {input.raw_data_bucket} -> {input.output_bucket}")
    data = await _post("/data/preprocess", dataclasses.asdict(input), timeout=600.0)
    logger.info(
        f"Preprocessing complete: {data['num_train']} train, "
        f"{data['num_val']} val, {data['num_test']} test"
    )
    return PreprocessResult(**data)


@activity.defn
async def tune_hyperparams(input: TuneInput) -> TuneResult:
    """Run hyperparameter search via Ray Tune on the Ray service."""
    logger.info(f"Starting hyperparameter tuning: {input.num_samples} trials")
    data = await _post("/tune", dataclasses.asdict(input), timeout=1800.0)
    logger.info(
        f"Tuning complete: best {input.metric}={data['best_metric']:.4f} "
        f"over {data['num_trials']} trials"
    )
    return TuneResult(**data)


@activity.defn
async def train_model(input: TrainInput) -> TrainResult:
    """Train the model with chosen hyperparameters."""
    logger.info(f"Training model: lr={input.lr}, batch_size={input.batch_size}, epochs={input.epochs}")
    data = await _post("/train", dataclasses.asdict(input), timeout=3600.0)
    logger.info(
        f"Training complete: accuracy={data['final_accuracy']:.4f}, "
        f"loss={data['final_loss']:.4f}, epochs={data['epochs_completed']}"
    )
    return TrainResult(**data)


@activity.defn
async def evaluate_model(input: EvalInput) -> EvalResult:
    """Evaluate trained model against the test set and quality gate."""
    logger.info(f"Evaluating model at {input.checkpoint_path}")
    data = await _post("/evaluate", dataclasses.asdict(input), timeout=600.0)
    status = "PASSED" if data["passed_quality_gate"] else "FAILED"
    logger.info(
        f"Evaluation complete: accuracy={data['accuracy']:.4f}, "
        f"quality gate {status} (min={input.min_accuracy})"
    )
    return EvalResult(**data)


@activity.defn
async def export_model(input: ExportInput) -> ExportResult:
    """Export trained model to a servable artifact."""
    logger.info(f"Exporting model {input.model_name} from {input.checkpoint_path}")
    data = await _post("/model/export", dataclasses.asdict(input))
    logger.info(f"Export complete: {data['model_path']} (version {data['model_version']})")
    return ExportResult(**data)
