"""Register a trained model and deploy a real-time SageMaker endpoint."""

from __future__ import annotations

import argparse

import sagemaker
from sagemaker.pytorch.model import PyTorchModel


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", required=True)
    p.add_argument("--endpoint-name", required=True)
    p.add_argument("--instance-type", default="ml.g4dn.xlarge")
    p.add_argument("--autoscaling-target-cpu", type=int, default=60)
    args = p.parse_args()

    session = sagemaker.Session()
    role = sagemaker.get_execution_role()

    model = PyTorchModel(
        model_data=f"s3://crack-models/{args.model_name}/model.tar.gz",
        role=role,
        framework_version="2.3.0",
        py_version="py311",
        source_dir="sm_crack",
        entry_point="inference.py",
        name=args.model_name,
    )

    predictor = model.deploy(
        endpoint_name=args.endpoint_name,
        instance_type=args.instance_type,
        initial_instance_count=2,
        data_capture_config=sagemaker.model_monitor.DataCaptureConfig(
            enable_capture=True,
            sampling_percentage=20,
            destination_s3_uri="s3://crack-monitoring/captures/",
        ),
    )

    # Autoscaling
    client = sagemaker.Session().boto_session.client("application-autoscaling")
    resource_id = f"endpoint/{args.endpoint_name}/variant/AllTraffic"
    client.register_scalable_target(
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        MinCapacity=2,
        MaxCapacity=20,
    )
    client.put_scaling_policy(
        PolicyName=f"{args.endpoint_name}-cpu",
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": float(args.autoscaling_target_cpu),
            "PredefinedMetricSpecification": {
                "PredefinedMetricType": "SageMakerVariantInvocationsPerInstance",
            },
            "ScaleInCooldown": 600,
            "ScaleOutCooldown": 60,
        },
    )
    print(f"Endpoint deployed: {predictor.endpoint_name}")


if __name__ == "__main__":
    main()
