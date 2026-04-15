"""MinIO/S3 artifact store for uploading and downloading pipeline artifacts."""

import logging
import os

import boto3
from botocore.client import Config

logger = logging.getLogger(__name__)


class ArtifactStore:
    """Thin wrapper around boto3 S3 client, configured for MinIO."""

    def __init__(self, endpoint_url: str, access_key: str, secret_key: str):
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )
        self.endpoint_url = endpoint_url

    # ── helpers ───────────────────────────────────────────────────────────

    def _ensure_bucket(self, bucket: str) -> None:
        """Create the bucket if it does not already exist."""
        try:
            self.client.head_bucket(Bucket=bucket)
        except Exception:
            logger.info("Creating bucket %s", bucket)
            self.client.create_bucket(Bucket=bucket)

    # ── public API ────────────────────────────────────────────────────────

    def upload_file(self, bucket: str, key: str, local_path: str) -> str:
        """Upload a single file to *bucket/key*. Returns the key."""
        self._ensure_bucket(bucket)
        logger.info("Uploading %s -> s3://%s/%s", local_path, bucket, key)
        self.client.upload_file(local_path, bucket, key)
        return key

    def download_file(self, bucket: str, key: str, local_path: str) -> str:
        """Download *bucket/key* to *local_path*. Returns local_path."""
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        logger.info("Downloading s3://%s/%s -> %s", bucket, key, local_path)
        self.client.download_file(bucket, key, local_path)
        return local_path

    def upload_directory(self, bucket: str, prefix: str, local_dir: str) -> str:
        """Recursively upload *local_dir* under *bucket/prefix*. Returns prefix."""
        self._ensure_bucket(bucket)
        for root, _dirs, files in os.walk(local_dir):
            for fname in files:
                full_path = os.path.join(root, fname)
                rel = os.path.relpath(full_path, local_dir)
                key = f"{prefix}/{rel}" if prefix else rel
                logger.info("Uploading %s -> s3://%s/%s", full_path, bucket, key)
                self.client.upload_file(full_path, bucket, key)
        return prefix

    def download_directory(self, bucket: str, prefix: str, local_dir: str) -> str:
        """Download all objects under *bucket/prefix* into *local_dir*. Returns local_dir."""
        os.makedirs(local_dir, exist_ok=True)
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                rel = os.path.relpath(key, prefix)
                local_path = os.path.join(local_dir, rel)
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                logger.info("Downloading s3://%s/%s -> %s", bucket, key, local_path)
                self.client.download_file(bucket, key, local_path)
        return local_dir

    def list_objects(self, bucket: str, prefix: str = "") -> list[str]:
        """Return a list of object keys under *bucket/prefix*."""
        keys: list[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys

    def check_connection(self) -> bool:
        """Return True if the S3/MinIO backend is reachable."""
        try:
            self.client.list_buckets()
            return True
        except Exception:
            logger.warning("MinIO connection check failed", exc_info=True)
            return False
