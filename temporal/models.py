"""Plain dataclasses used as Temporal activity input/output types.

These are serialized via Temporal's default JSON payload converter.
No Pydantic or ML dependencies — only stdlib.
"""

from dataclasses import dataclass, field


@dataclass
class PipelineConfig:
    """Top-level configuration passed into the MNISTPipelineWorkflow."""
    dataset: str = "mnist"
    val_split: float = 0.083
    tune_trials: int = 6
    max_epochs_per_trial: int = 2
    epochs: int = 5
    min_accuracy: float = 0.95


@dataclass
class DownloadInput:
    dataset: str = "mnist"


@dataclass
class DownloadResult:
    data_bucket: str = ""
    num_train: int = 0
    num_test: int = 0


@dataclass
class PreprocessInput:
    raw_data_bucket: str = "raw-data"
    output_bucket: str = "processed-data"
    val_split: float = 0.083


@dataclass
class PreprocessResult:
    processed_bucket: str = ""
    num_train: int = 0
    num_val: int = 0
    num_test: int = 0


@dataclass
class TuneInput:
    data_bucket: str = "processed-data"
    num_samples: int = 6
    max_epochs_per_trial: int = 2
    metric: str = "val_accuracy"


@dataclass
class TuneResult:
    best_config: dict = field(default_factory=dict)
    best_metric: float = 0.0
    num_trials: int = 0
    results_table: list = field(default_factory=list)


@dataclass
class TrainInput:
    data_bucket: str = "processed-data"
    lr: float = 0.01
    batch_size: int = 64
    epochs: int = 5


@dataclass
class TrainResult:
    checkpoint_path: str = ""
    final_accuracy: float = 0.0
    final_loss: float = 0.0
    epochs_completed: int = 0


@dataclass
class EvalInput:
    checkpoint_path: str = ""
    data_bucket: str = "processed-data"
    min_accuracy: float = 0.95


@dataclass
class EvalResult:
    accuracy: float = 0.0
    loss: float = 0.0
    passed_quality_gate: bool = False
    classification_report: dict = field(default_factory=dict)


@dataclass
class ExportInput:
    checkpoint_path: str = ""
    model_bucket: str = "models"
    model_name: str = "mnist_cnn"


@dataclass
class ExportResult:
    model_path: str = ""
    model_version: str = ""


@dataclass
class PipelineResult:
    """Final output of the end-to-end ML pipeline workflow."""
    model_path: str = ""
    model_version: str = ""
    accuracy: float = 0.0
    best_hyperparams: dict = field(default_factory=dict)
    classification_report: dict = field(default_factory=dict)
