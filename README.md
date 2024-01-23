# SageMaker Crack Detection

End-to-end **infrastructure crack detection** on AWS SageMaker — concrete and steel surfaces (bridges, tunnels, runways, pipeline coatings). Fine-tunes a ResNet-50 backbone on the SDNET2018 + METU Concrete Cracks combined corpus, packages the model, and deploys a real-time inference endpoint.

[![AWS](https://img.shields.io/badge/AWS-SageMaker-orange)](https://aws.amazon.com/sagemaker/)

## Why

Manual visual crack inspection on infrastructure assets (bridge decks, tunnel linings, pipeline welds) is slow and inconsistent. Field crews capture millions of images during routine inspection runs; the bottleneck is triage.

The model lifts ~90% of images out of the human queue (clean surfaces) so inspectors review only the ~10% the model flags as possibly cracked, with the model's heat-map for spatial context. Used as a triage layer, not a final decision.

## Datasets

| Source | Samples | Notes |
|---|---|---|
| SDNET2018 | 56,000 | Concrete bridge decks, walls, pavements; binary labels |
| METU Concrete Cracks | 40,000 | 227x227 patches; balanced positive/negative |
| Custom corpus | ~3,000 | Field captures from industrial partner inspections (not in repo) |

All public-data preprocessing lives in `data/`.

## Architecture

```
S3 (training data)
    │
    ▼
SageMaker Training Job
    │   - ResNet-50 backbone, ImageNet pretrained
    │   - binary head + focal loss
    │   - DDP across 4x ml.g5.xlarge
    │   - tracked in MLflow + Weights & Biases
    │
    ▼
SageMaker Model Registry  ───▶  approval workflow (manual)
    │
    ▼
SageMaker Endpoint  ◀── inference request via API Gateway
    │
    ├── Multi-Model Endpoint (one endpoint, several model versions)
    ├── Asynchronous Inference for large batch jobs
    └── Real-time endpoint for inspection-app UI
```

## Quickstart

```bash
# Local sanity-check training
make train-local

# Submit training job to SageMaker
python -m sm_crack.train_submit \
    --instance-type ml.g5.xlarge \
    --instance-count 4 \
    --max-run 4h

# Deploy the registered model to a real-time endpoint
python -m sm_crack.deploy \
    --model-name crack-resnet50 \
    --endpoint-name crack-detect-prod \
    --instance-type ml.g4dn.xlarge \
    --autoscaling-target-cpu 60

# Invoke
python -m sm_crack.invoke \
    --endpoint crack-detect-prod \
    --image data/samples/bridge_deck_cracked.jpg
```

## Files

```
.
├── sm_crack/
│   ├── train.py           # SageMaker training-container entrypoint
│   ├── train_submit.py    # submit a training job from a laptop
│   ├── inference.py       # SageMaker inference-container entrypoint
│   ├── deploy.py          # register model + create endpoint
│   ├── invoke.py          # local CLI for endpoint testing
│   └── data.py            # SDNET2018 + METU loaders + augmentation
├── pipelines/
│   └── sm_pipeline.py     # SageMaker Pipelines DAG (train → evaluate → register)
├── infra/
│   ├── cloudformation.yml # endpoint + autoscaling target + IAM role
│   └── terraform/         # equivalent Terraform stack
├── notebooks/
│   └── error_analysis.ipynb  # confusion matrix, per-surface F1, heatmaps
├── data/
│   ├── manifests/         # S3 manifests
│   └── samples/           # 5 sample images for smoke-testing
├── Dockerfile             # custom training image with PyTorch + apex
└── README.md
```

## Performance

| Surface | Test images | Precision | Recall | F1 |
|---|---|---|---|---|
| Concrete deck | 9 200 | 0.93 | 0.91 | 0.92 |
| Brick wall | 5 800 | 0.89 | 0.87 | 0.88 |
| Asphalt pavement | 4 100 | 0.91 | 0.84 | 0.87 |
| Steel weld | 1 600 | 0.86 | 0.79 | 0.82 |

Latency: p95 = 80 ms on `ml.g4dn.xlarge`.

## MLOps

- **MLflow** Tracking server on EC2 backing onto Postgres + S3 artifact store.
- **Weights & Biases** for sweep dashboards.
- **SageMaker Model Registry** with `PendingManualApproval` → `Approved` workflow.
- **Continuous evaluation** — every endpoint promotion runs a backtest against the held-out corpus; promotion blocked on F1 regression.
- **Data Capture** on the live endpoint into S3 for drift monitoring (Evidently AI).
