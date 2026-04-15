"""Environment-based configuration for the MNIST ML pipeline."""

import os

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://localhost:9002")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
RAW_DATA_BUCKET = os.getenv("RAW_DATA_BUCKET", "raw-data")
PROCESSED_DATA_BUCKET = os.getenv("PROCESSED_DATA_BUCKET", "processed-data")
CHECKPOINTS_BUCKET = os.getenv("CHECKPOINTS_BUCKET", "checkpoints")
MODELS_BUCKET = os.getenv("MODELS_BUCKET", "models")
DATA_DIR = os.getenv("DATA_DIR", "/tmp/mnist-data")
