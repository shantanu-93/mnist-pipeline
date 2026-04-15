"""Pydantic v2 request/response schemas for the MNIST ML pipeline REST API."""

from pydantic import BaseModel, Field


# ── Requests ──────────────────────────────────────────────────────────────────

class DownloadRequest(BaseModel):
    """Request to download a dataset from torchvision."""
    dataset: str = "mnist"


class PreprocessRequest(BaseModel):
    """Request to preprocess raw data: normalize and split."""
    raw_data_bucket: str = "raw-data"
    output_bucket: str = "processed-data"
    val_split: float = Field(default=0.083, description="Fraction of training data for validation")


class TuneRequest(BaseModel):
    """Request to run hyper-parameter tuning via Ray Tune."""
    data_bucket: str = "processed-data"
    num_samples: int = 6
    max_epochs_per_trial: int = 2
    metric: str = "val_accuracy"


class TrainRequest(BaseModel):
    """Request to train the model with specified hyper-parameters."""
    data_bucket: str = "processed-data"
    lr: float
    batch_size: int
    epochs: int = 5


class EvaluateRequest(BaseModel):
    """Request to evaluate a trained checkpoint against the test set."""
    checkpoint_path: str
    data_bucket: str = "processed-data"
    min_accuracy: float = 0.95


class ExportRequest(BaseModel):
    """Request to export a checkpoint to the model registry bucket."""
    checkpoint_path: str
    model_bucket: str = "models"
    model_name: str = "mnist_cnn"


class PredictRequest(BaseModel):
    """Request to classify a single 28x28 MNIST image (784 floats)."""
    image: list[float]


# ── Responses ─────────────────────────────────────────────────────────────────

class DownloadResponse(BaseModel):
    """Confirmation of a successful dataset download."""
    data_bucket: str
    num_train: int
    num_test: int


class PreprocessResponse(BaseModel):
    """Confirmation of successful preprocessing."""
    processed_bucket: str
    num_train: int
    num_val: int
    num_test: int


class TuneResponse(BaseModel):
    """Results of hyper-parameter search."""
    best_config: dict
    best_metric: float
    num_trials: int
    results_table: list[dict]


class TrainResponse(BaseModel):
    """Results of a full training run."""
    checkpoint_path: str
    final_accuracy: float
    final_loss: float
    epochs_completed: int


class EvaluateResponse(BaseModel):
    """Evaluation metrics on the test set."""
    accuracy: float
    loss: float
    passed_quality_gate: bool
    classification_report: dict


class ExportResponse(BaseModel):
    """Confirmation that a model was exported to the registry."""
    model_path: str
    model_version: str


class PredictResponse(BaseModel):
    """Single-image prediction result."""
    prediction: int
    confidence: float
    probabilities: list[float]


class HealthResponse(BaseModel):
    """Service health status."""
    status: str
    model_loaded: bool
    model_version: str | None
    minio_connected: bool
