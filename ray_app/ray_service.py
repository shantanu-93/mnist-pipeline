"""
Ray Serve application exposing the full MNIST ML pipeline as REST endpoints.

Start with:
    serve run ray_app.ray_service:app_builder
"""

import logging
import os
import shutil
import tempfile
from datetime import datetime

import numpy as np
import ray
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from ray import serve

from ray_app.config import (
    CHECKPOINTS_BUCKET,
    MINIO_ACCESS_KEY,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MODELS_BUCKET,
    PROCESSED_DATA_BUCKET,
    RAW_DATA_BUCKET,
)
from ray_app.model_def import MNISTNet
from ray_app.schemas import (
    DownloadRequest,
    DownloadResponse,
    EvaluateRequest,
    EvaluateResponse,
    ExportRequest,
    ExportResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    PreprocessRequest,
    PreprocessResponse,
    TrainRequest,
    TrainResponse,
    TuneRequest,
    TuneResponse,
)
from ray_app.storage import ArtifactStore

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="MNIST ML Service")


# ═══════════════════════════════════════════════════════════════════════════════
# Deployment
# ═══════════════════════════════════════════════════════════════════════════════


@serve.deployment(num_replicas=1)
@serve.ingress(app)
class MNISTService:
    """Single Ray Serve deployment that handles every pipeline stage."""

    def __init__(self):
        self.store = ArtifactStore(MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY)
        self.model: MNISTNet | None = None
        self.model_version: str | None = None
        logger.info("MNISTService initialized")

    # ── health ────────────────────────────────────────────────────────────

    @app.get("/health")
    async def health(self) -> HealthResponse:
        """Return service health status."""
        minio_ok = self.store.check_connection()
        return HealthResponse(
            status="healthy" if minio_ok else "degraded",
            model_loaded=self.model is not None,
            model_version=self.model_version,
            minio_connected=minio_ok,
        )

    # ── data/download ─────────────────────────────────────────────────────

    @app.post("/data/download")
    async def download_data(self, req: DownloadRequest) -> DownloadResponse:
        """Download MNIST from torchvision and upload raw tensors to MinIO."""
        try:
            from torchvision import datasets

            tmpdir = tempfile.mkdtemp(prefix="mnist_download_")
            logger.info("Downloading %s dataset to %s", req.dataset, tmpdir)

            train_ds = datasets.MNIST(root=tmpdir, train=True, download=True)
            test_ds = datasets.MNIST(root=tmpdir, train=False, download=True)

            # Save as .pt tensors
            artifacts = {
                "train_images.pt": train_ds.data.clone(),
                "train_labels.pt": train_ds.targets.clone(),
                "test_images.pt": test_ds.data.clone(),
                "test_labels.pt": test_ds.targets.clone(),
            }

            for name, tensor in artifacts.items():
                path = os.path.join(tmpdir, name)
                torch.save(tensor, path)
                self.store.upload_file(RAW_DATA_BUCKET, name, path)

            num_train = len(train_ds)
            num_test = len(test_ds)
            shutil.rmtree(tmpdir, ignore_errors=True)

            logger.info("Download complete: %d train, %d test", num_train, num_test)
            return DownloadResponse(
                data_bucket=RAW_DATA_BUCKET,
                num_train=num_train,
                num_test=num_test,
            )
        except Exception as exc:
            logger.exception("download_data failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── data/preprocess ───────────────────────────────────────────────────

    @app.post("/data/preprocess")
    async def preprocess_data(self, req: PreprocessRequest) -> PreprocessResponse:
        """Normalize images and create train/val/test splits."""
        if not 0.0 < req.val_split < 1.0:
            raise HTTPException(status_code=400, detail=f"val_split must be between 0 and 1, got {req.val_split}")
        try:
            tmpdir = tempfile.mkdtemp(prefix="mnist_preprocess_")

            # Download raw data
            for name in ("train_images.pt", "train_labels.pt", "test_images.pt", "test_labels.pt"):
                self.store.download_file(req.raw_data_bucket, name, os.path.join(tmpdir, name))

            train_images = torch.load(os.path.join(tmpdir, "train_images.pt"), weights_only=True).float()
            train_labels = torch.load(os.path.join(tmpdir, "train_labels.pt"), weights_only=True)
            test_images = torch.load(os.path.join(tmpdir, "test_images.pt"), weights_only=True).float()
            test_labels = torch.load(os.path.join(tmpdir, "test_labels.pt"), weights_only=True)

            # Normalize: scale to [0,1], then standard MNIST normalization
            def normalize(imgs: torch.Tensor) -> torch.Tensor:
                imgs = imgs / 255.0
                imgs = (imgs - 0.1307) / 0.3081
                return imgs

            train_images = normalize(train_images)
            test_images = normalize(test_images)

            # Train/val split
            n = len(train_images)
            n_val = int(n * req.val_split)
            n_train = n - n_val

            indices = torch.randperm(n)
            train_idx, val_idx = indices[:n_train], indices[n_train:]

            val_images = train_images[val_idx]
            val_labels = train_labels[val_idx]
            train_images = train_images[train_idx]
            train_labels = train_labels[train_idx]

            # Save processed tensors
            processed = {
                "train_images.pt": train_images,
                "train_labels.pt": train_labels,
                "val_images.pt": val_images,
                "val_labels.pt": val_labels,
                "test_images.pt": test_images,
                "test_labels.pt": test_labels,
            }
            for name, tensor in processed.items():
                path = os.path.join(tmpdir, name)
                torch.save(tensor, path)
                self.store.upload_file(req.output_bucket, name, path)

            shutil.rmtree(tmpdir, ignore_errors=True)

            logger.info(
                "Preprocessing complete: train=%d val=%d test=%d",
                n_train, n_val, len(test_images),
            )
            return PreprocessResponse(
                processed_bucket=req.output_bucket,
                num_train=n_train,
                num_val=n_val,
                num_test=len(test_images),
            )
        except Exception as exc:
            logger.exception("preprocess_data failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── tune ──────────────────────────────────────────────────────────────

    @app.post("/tune")
    async def tune(self, req: TuneRequest) -> TuneResponse:
        """Run hyper-parameter search with Ray Tune + ASHA scheduler."""
        try:
            from ray import tune
            from ray.tune.schedulers import ASHAScheduler

            tmpdir = tempfile.mkdtemp(prefix="mnist_tune_")

            # Download processed data to a shared path
            for name in ("train_images.pt", "train_labels.pt", "val_images.pt", "val_labels.pt"):
                self.store.download_file(req.data_bucket, name, os.path.join(tmpdir, name))

            data_dir = tmpdir  # captured in closure
            max_epochs = req.max_epochs_per_trial  # extract plain int for serialization

            def trainable(config: dict):
                """Training function executed by each Ray Tune trial."""
                import os
                import ray
                import torch
                import torch.nn.functional as F
                from ray_app.model_def import MNISTNet

                device = torch.device("cpu")
                model = MNISTNet().to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
                bs = config["batch_size"]

                train_images = torch.load(os.path.join(data_dir, "train_images.pt"), weights_only=True)
                train_labels = torch.load(os.path.join(data_dir, "train_labels.pt"), weights_only=True)
                val_images = torch.load(os.path.join(data_dir, "val_images.pt"), weights_only=True)
                val_labels = torch.load(os.path.join(data_dir, "val_labels.pt"), weights_only=True)

                # Add channel dimension
                train_images = train_images.unsqueeze(1).to(device)
                val_images = val_images.unsqueeze(1).to(device)
                train_labels = train_labels.to(device)
                val_labels = val_labels.to(device)

                for epoch in range(max_epochs):
                    model.train()
                    perm = torch.randperm(len(train_images))
                    for i in range(0, len(train_images), bs):
                        idx = perm[i : i + bs]
                        output = model(train_images[idx])
                        loss = F.nll_loss(output, train_labels[idx])
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                    # Validation
                    model.eval()
                    with torch.no_grad():
                        val_out = model(val_images)
                        val_loss = F.nll_loss(val_out, val_labels).item()
                        preds = val_out.argmax(dim=1)
                        val_acc = (preds == val_labels).float().mean().item()

                    ray.tune.report({"val_accuracy": val_acc, "val_loss": val_loss})

            search_space = {
                "lr": tune.loguniform(1e-4, 1e-1),
                "batch_size": tune.choice([32, 64, 128]),
            }

            scheduler = ASHAScheduler(
                metric=req.metric,
                mode="max",
                max_t=req.max_epochs_per_trial,
                grace_period=1,
                reduction_factor=2,
            )

            tuner = tune.Tuner(
                trainable,
                param_space=search_space,
                tune_config=tune.TuneConfig(
                    num_samples=req.num_samples,
                    scheduler=scheduler,
                ),
            )

            results = tuner.fit()
            if not results or len(results) == 0:
                raise HTTPException(status_code=500, detail="All tuning trials failed")
            best = results.get_best_result(metric=req.metric, mode="max")
            if best is None or not best.metrics:
                raise HTTPException(status_code=500, detail="No valid tuning results obtained")

            # Build results table
            results_table = []
            for r in results:
                if r.metrics:
                    results_table.append({
                        "config": r.config,
                        "val_accuracy": r.metrics.get("val_accuracy"),
                        "val_loss": r.metrics.get("val_loss"),
                    })

            shutil.rmtree(tmpdir, ignore_errors=True)

            logger.info("Tune complete: best_metric=%.4f", best.metrics[req.metric])
            return TuneResponse(
                best_config=best.config,
                best_metric=best.metrics[req.metric],
                num_trials=len(results),
                results_table=results_table,
            )
        except Exception as exc:
            logger.exception("tune failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── train ─────────────────────────────────────────────────────────────

    @app.post("/train")
    async def train(self, req: TrainRequest) -> TrainResponse:
        """Full training run with Ray Train TorchTrainer."""
        try:
            from ray.train import Checkpoint, ScalingConfig
            from ray.train.torch import TorchTrainer

            tmpdir = tempfile.mkdtemp(prefix="mnist_train_")

            # Download processed data
            for name in (
                "train_images.pt", "train_labels.pt",
                "val_images.pt", "val_labels.pt",
            ):
                self.store.download_file(req.data_bucket, name, os.path.join(tmpdir, name))

            data_dir = tmpdir
            lr = req.lr
            batch_size = req.batch_size
            epochs = req.epochs

            def train_loop_per_worker():
                """Worker training loop executed by Ray Train."""
                import ray.train as ray_train

                device = torch.device("cpu")
                model = MNISTNet().to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                train_images = torch.load(os.path.join(data_dir, "train_images.pt"), weights_only=True).unsqueeze(1).to(device)
                train_labels = torch.load(os.path.join(data_dir, "train_labels.pt"), weights_only=True).to(device)
                val_images = torch.load(os.path.join(data_dir, "val_images.pt"), weights_only=True).unsqueeze(1).to(device)
                val_labels = torch.load(os.path.join(data_dir, "val_labels.pt"), weights_only=True).to(device)

                for epoch in range(epochs):
                    model.train()
                    perm = torch.randperm(len(train_images))
                    epoch_loss = 0.0
                    n_batches = 0
                    for i in range(0, len(train_images), batch_size):
                        idx = perm[i : i + batch_size]
                        output = model(train_images[idx])
                        loss = F.nll_loss(output, train_labels[idx])
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        epoch_loss += loss.item()
                        n_batches += 1

                    # Validation accuracy
                    model.eval()
                    with torch.no_grad():
                        val_out = model(val_images)
                        val_loss = F.nll_loss(val_out, val_labels).item()
                        val_acc = (val_out.argmax(1) == val_labels).float().mean().item()

                    # Save checkpoint
                    ckpt_dir = tempfile.mkdtemp(prefix="ckpt_")
                    torch.save(model.state_dict(), os.path.join(ckpt_dir, "model.pth"))

                    ray_train.report(
                        {
                            "epoch": epoch + 1,
                            "train_loss": epoch_loss / max(n_batches, 1),
                            "val_loss": val_loss,
                            "val_accuracy": val_acc,
                        },
                        checkpoint=Checkpoint.from_directory(ckpt_dir),
                    )

                    logger.info(
                        "Epoch %d/%d  train_loss=%.4f  val_acc=%.4f",
                        epoch + 1, epochs, epoch_loss / max(n_batches, 1), val_acc,
                    )

            trainer = TorchTrainer(
                train_loop_per_worker=train_loop_per_worker,
                scaling_config=ScalingConfig(num_workers=1, use_gpu=False),
            )
            result = trainer.fit()

            # Extract best checkpoint and upload to MinIO
            best_ckpt = result.checkpoint
            ckpt_local = tempfile.mkdtemp(prefix="best_ckpt_")
            best_ckpt.to_directory(ckpt_local)

            ckpt_key = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.store.upload_directory(CHECKPOINTS_BUCKET, ckpt_key, ckpt_local)

            final_metrics = result.metrics or {}
            final_acc = final_metrics.get("val_accuracy", 0.0)
            final_loss = final_metrics.get("val_loss", 0.0)
            epochs_completed = final_metrics.get("epoch", epochs)

            shutil.rmtree(tmpdir, ignore_errors=True)
            shutil.rmtree(ckpt_local, ignore_errors=True)

            logger.info("Training complete: ckpt=%s acc=%.4f", ckpt_key, final_acc)
            return TrainResponse(
                checkpoint_path=ckpt_key,
                final_accuracy=final_acc,
                final_loss=final_loss,
                epochs_completed=epochs_completed,
            )
        except Exception as exc:
            logger.exception("train failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── evaluate ──────────────────────────────────────────────────────────

    @app.post("/evaluate")
    async def evaluate(self, req: EvaluateRequest) -> EvaluateResponse:
        """Evaluate a checkpoint on the full test set."""
        try:
            tmpdir = tempfile.mkdtemp(prefix="mnist_eval_")

            # Download checkpoint
            ckpt_dir = os.path.join(tmpdir, "checkpoint")
            self.store.download_directory(CHECKPOINTS_BUCKET, req.checkpoint_path, ckpt_dir)

            # Download test data
            for name in ("test_images.pt", "test_labels.pt"):
                self.store.download_file(req.data_bucket, name, os.path.join(tmpdir, name))

            device = torch.device("cpu")
            model = MNISTNet().to(device)

            # Find the model.pth file in the checkpoint directory
            model_path = os.path.join(ckpt_dir, "model.pth")
            if not os.path.exists(model_path):
                # Try searching one level deeper
                for root, _dirs, files in os.walk(ckpt_dir):
                    if "model.pth" in files:
                        model_path = os.path.join(root, "model.pth")
                        break

            if not os.path.exists(model_path):
                raise HTTPException(status_code=500, detail=f"model.pth not found in checkpoint {req.checkpoint_path}")

            model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
            model.eval()

            test_images = torch.load(os.path.join(tmpdir, "test_images.pt"), weights_only=True).float().unsqueeze(1).to(device)
            test_labels = torch.load(os.path.join(tmpdir, "test_labels.pt"), weights_only=True).to(device)

            with torch.no_grad():
                output = model(test_images)
                loss = F.nll_loss(output, test_labels).item()
                preds = output.argmax(dim=1)
                accuracy = (preds == test_labels).float().mean().item()

            # Per-digit classification report
            classification_report: dict = {}
            for digit in range(10):
                mask_true = test_labels == digit
                mask_pred = preds == digit
                tp = (mask_true & mask_pred).sum().item()
                fp = (~mask_true & mask_pred).sum().item()
                fn = (mask_true & ~mask_pred).sum().item()
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                classification_report[str(digit)] = {
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "support": int(mask_true.sum().item()),
                }

            shutil.rmtree(tmpdir, ignore_errors=True)

            passed = accuracy >= req.min_accuracy
            logger.info("Evaluation: accuracy=%.4f loss=%.4f passed=%s", accuracy, loss, passed)
            return EvaluateResponse(
                accuracy=accuracy,
                loss=loss,
                passed_quality_gate=passed,
                classification_report=classification_report,
            )
        except Exception as exc:
            logger.exception("evaluate failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── model/export ──────────────────────────────────────────────────────

    @app.post("/model/export")
    async def export_model(self, req: ExportRequest) -> ExportResponse:
        """Export a checkpoint to the model registry (versioned + latest)."""
        try:
            tmpdir = tempfile.mkdtemp(prefix="mnist_export_")

            # Download checkpoint
            ckpt_dir = os.path.join(tmpdir, "checkpoint")
            self.store.download_directory(CHECKPOINTS_BUCKET, req.checkpoint_path, ckpt_dir)

            # Find model.pth
            model_path = os.path.join(ckpt_dir, "model.pth")
            if not os.path.exists(model_path):
                for root, _dirs, files in os.walk(ckpt_dir):
                    if "model.pth" in files:
                        model_path = os.path.join(root, "model.pth")
                        break

            version = datetime.now().strftime("%Y%m%d-%H%M%S")

            if not os.path.exists(model_path):
                raise HTTPException(status_code=500, detail=f"model.pth not found in checkpoint {req.checkpoint_path}")

            # Upload versioned
            versioned_key = f"{req.model_name}/{version}/model.pth"
            self.store.upload_file(req.model_bucket, versioned_key, model_path)

            # Upload latest
            latest_key = f"{req.model_name}/latest/model.pth"
            self.store.upload_file(req.model_bucket, latest_key, model_path)

            shutil.rmtree(tmpdir, ignore_errors=True)

            logger.info("Exported model: %s version=%s", req.model_name, version)
            return ExportResponse(
                model_path=versioned_key,
                model_version=version,
            )
        except Exception as exc:
            logger.exception("export_model failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── predict ───────────────────────────────────────────────────────────

    @app.post("/predict")
    async def predict(self, req: PredictRequest) -> PredictResponse:
        """Classify a single 28x28 MNIST image."""
        try:
            # Lazy-load model from MinIO on first call
            if self.model is None:
                logger.info("Loading model from MinIO for the first time")
                tmpdir = tempfile.mkdtemp(prefix="mnist_predict_")
                model_path = os.path.join(tmpdir, "model.pth")
                self.store.download_file(MODELS_BUCKET, "mnist_cnn/latest/model.pth", model_path)

                self.model = MNISTNet()
                self.model.load_state_dict(torch.load(model_path, weights_only=True, map_location="cpu"))
                self.model.eval()
                self.model_version = "latest"
                shutil.rmtree(tmpdir, ignore_errors=True)
                logger.info("Model loaded successfully")

            # Validate input length
            if len(req.image) != 784:
                raise HTTPException(
                    status_code=400,
                    detail=f"Expected 784 pixel values, got {len(req.image)}",
                )

            # Reshape and normalize (input is raw 0-255 pixel values)
            tensor = torch.tensor(req.image, dtype=torch.float32).reshape(1, 1, 28, 28)
            tensor = tensor / 255.0
            tensor = (tensor - 0.1307) / 0.3081

            with torch.no_grad():
                output = self.model(tensor)
                probs = torch.exp(output).squeeze()  # log_softmax -> softmax via exp
                confidence, prediction = probs.max(0)

            return PredictResponse(
                prediction=prediction.item(),
                confidence=confidence.item(),
                probabilities=probs.tolist(),
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("predict failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── Bind the deployment (entrypoint for `serve run`) ──────────────────────────

app_builder = MNISTService.bind()
