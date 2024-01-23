"""Local CLI to invoke a deployed SageMaker endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import boto3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--image", required=True, type=Path)
    args = p.parse_args()

    client = boto3.client("sagemaker-runtime")
    body = args.image.read_bytes()
    response = client.invoke_endpoint(
        EndpointName=args.endpoint,
        Body=body,
        ContentType=f"image/{args.image.suffix.lstrip('.')}",
        Accept="application/json",
    )
    print(json.dumps(json.loads(response["Body"].read()), indent=2))


if __name__ == "__main__":
    main()
