# MNIST ML Pipeline: Temporal + Ray

End-to-end ML pipeline for handwritten digit recognition. Temporal orchestrates the workflow; Ray (Data, Tune, Train, Serve) handles ML. Fully decoupled — they communicate only via HTTP + MinIO (S3).

## Architecture

```
Temporal (orchestrator)  ──HTTP──>  Ray Serve (ML engine)  ──S3──>  MinIO (artifacts)
```

| Component | Role | Port |
|-----------|------|------|
| Temporal Server | Workflow execution, retries, durability | 7233 |
| Temporal UI | Workflow monitoring | 8233 |
| PostgreSQL | Temporal persistence | 5432 |
| MinIO | Artifact storage (S3-compatible) | 9000 (API), 9001 (console) |
| Ray Serve | ML service HTTP endpoints | 8000 |
| Ray Dashboard | Ray cluster monitoring | 8265 |

## Quick Start

### 1. Start infrastructure

```bash
cd mnist-pipeline
docker compose up -d
```

Wait until all services are healthy:
```bash
docker compose ps   # all should show "healthy"
```

Check UIs:
- Temporal: http://localhost:8233
- MinIO: http://localhost:9001 (login: minioadmin/minioadmin)

### 2. Set up Python environments

```bash
# Ray side
cd ray_app
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd ..

# Temporal side
cd temporal
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd ..
```

### 3. Start Ray Serve (Terminal 1)

```bash
cd ray_app && source .venv/bin/activate
serve run ray_app.ray_service:app_builder
```

Verify: `curl http://localhost:8000/health`

### 4. Start Temporal Worker (Terminal 2)

```bash
cd temporal && source .venv/bin/activate
python -m temporal.worker
```

### 5. Run the Pipeline (Terminal 3)

```bash
cd temporal && source .venv/bin/activate
python -m temporal.run_pipeline
```

Options:
```bash
python -m temporal.run_pipeline --epochs 3 --tune-trials 4 --min-accuracy 0.95
```

Watch progress in the Temporal UI at http://localhost:8233.

### 6. Test Inference

After the pipeline completes:
```bash
cd ray_app && source .venv/bin/activate
python test_inference.py        # test with first image
python test_inference.py 42     # test with image at index 42
```

## Pipeline Stages

| # | Stage | Temporal Activity | Ray Endpoint | Ray Library |
|---|-------|-------------------|-------------|-------------|
| 1 | Download | `download_data` | `POST /data/download` | torchvision |
| 2 | Preprocess | `preprocess_data` | `POST /data/preprocess` | Ray Data |
| 3 | Tune | `tune_hyperparams` | `POST /tune` | Ray Tune |
| 4 | Train | `train_model` | `POST /train` | Ray Train |
| 5 | Evaluate | `evaluate_model` | `POST /evaluate` | Ray Data |
| 6 | Export | `export_model` | `POST /model/export` | — |

## Smoke Tests

### Infrastructure
```bash
docker compose ps                                         # all healthy
curl http://localhost:8000/health                          # Ray service + MinIO connected
curl http://localhost:9001                                 # MinIO console loads
```

### Pipeline execution
1. Run pipeline with `python -m temporal.run_pipeline --epochs 1 --tune-trials 2`
2. Check Temporal UI: workflow should complete with 6 green activities
3. Check MinIO console: data in all 4 buckets (raw-data, processed-data, checkpoints, models)
4. Console should print accuracy > 0.90 (even with 1 epoch)

### Inference
```bash
python test_inference.py 0    # Should predict digit 7
python test_inference.py 1    # Should predict digit 2
```

### Resilience
1. Start a pipeline with 5 epochs
2. Kill the Temporal worker (Ctrl+C) mid-training
3. Restart the worker
4. Pipeline resumes from the failed activity

### Quality Gate
```bash
python -m temporal.run_pipeline --min-accuracy 0.999
# Should fail with QualityGateFailure in Temporal UI
```

## Environment Variables

| Variable | Default | Service |
|----------|---------|---------|
| `RAY_SERVICE_URL` | `http://localhost:8000` | Temporal |
| `TEMPORAL_HOST` | `localhost:7233` | Temporal |
| `MINIO_ENDPOINT` | `http://localhost:9000` | Ray |
| `MINIO_ACCESS_KEY` | `minioadmin` | Ray |
| `MINIO_SECRET_KEY` | `minioadmin` | Ray |

## Project Structure

```
mnist-pipeline/
├── docker-compose.yml          # Infrastructure
├── temporal/                   # Orchestration (zero ML deps)
│   ├── config.py               # Env vars, retry policies
│   ├── models.py               # Activity I/O dataclasses
│   ├── workflows/
│   │   ├── activities.py       # HTTP calls to Ray
│   │   └── ml_pipeline.py      # Workflow definition
│   ├── worker.py               # Temporal worker
│   └── run_pipeline.py         # Pipeline client
└── ray_app/                    # ML engine (zero Temporal deps)
    ├── config.py               # Env vars, bucket names
    ├── schemas.py              # Pydantic API contracts
    ├── model_def.py            # CNN architecture
    ├── storage.py              # MinIO/S3 wrapper
    ├── ray_service.py          # All ML endpoints
    └── test_inference.py       # Inference test script
```

## Cleanup

```bash
docker compose down -v   # stop and remove volumes
```
