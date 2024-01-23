"""Submit a SageMaker training job from a laptop."""

from __future__ import annotations

import argparse

import sagemaker
from sagemaker.pytorch import PyTorch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instance-type", default="ml.g5.xlarge")
    p.add_argument("--instance-count", type=int, default=4)
    p.add_argument("--max-run", default="4h")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()

    session = sagemaker.Session()
    role = sagemaker.get_execution_role()

    estimator = PyTorch(
        entry_point="train.py",
        source_dir="sm_crack",
        framework_version="2.3.0",
        py_version="py311",
        instance_type=args.instance_type,
        instance_count=args.instance_count,
        role=role,
        hyperparameters={"lr": args.lr, "epochs": args.epochs},
        environment={
            "MLFLOW_TRACKING_URI": "http://mlflow.internal:5000",
            "WANDB_API_KEY": "TO_BE_INJECTED",
        },
        distribution={"pytorchddp": {"enabled": True}},
        max_run=86400,
        use_spot_instances=True,
        max_wait=90000,
    )

    estimator.fit({
        "train": "s3://crack-data/sdnet+metu/train/",
        "validation": "s3://crack-data/sdnet+metu/validation/",
    })


if __name__ == "__main__":
    main()
