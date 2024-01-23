"""SageMaker Pipelines DAG: train -> evaluate -> register -> conditionally deploy."""

from __future__ import annotations

import sagemaker
from sagemaker.pytorch import PyTorch
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.parameters import ParameterFloat
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep


def build_pipeline(session: sagemaker.Session) -> Pipeline:
    role = sagemaker.get_execution_role()
    min_f1 = ParameterFloat(name="MinF1", default_value=0.85)

    train = PyTorch(
        entry_point="train.py",
        source_dir="sm_crack",
        framework_version="2.3.0",
        py_version="py311",
        instance_type="ml.g5.xlarge",
        instance_count=4,
        role=role,
        distribution={"pytorchddp": {"enabled": True}},
    )

    training_step = TrainingStep(name="TrainCrackModel", estimator=train, inputs={
        "train": "s3://crack-data/sdnet+metu/train/",
        "validation": "s3://crack-data/sdnet+metu/validation/",
    })

    eval_step = ProcessingStep(
        name="EvaluateOnHeldOut",
        processor=sagemaker.processing.ScriptProcessor(
            image_uri="763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-inference:2.3.0-gpu-py311",
            role=role,
            instance_type="ml.g4dn.xlarge",
            instance_count=1,
            command=["python3"],
        ),
        code="sm_crack/evaluate.py",
    )

    register_step = TrainingStep(name="RegisterModel", estimator=train)

    deploy_step = TrainingStep(name="DeployIfApproved", estimator=train)

    gate = ConditionStep(
        name="GateOnF1",
        conditions=[ConditionGreaterThanOrEqualTo(
            left=JsonGet(step_name="EvaluateOnHeldOut", property_file="eval", json_path="f1"),
            right=min_f1,
        )],
        if_steps=[register_step, deploy_step],
        else_steps=[],
    )

    return Pipeline(
        name="CrackDetectionPipeline",
        parameters=[min_f1],
        steps=[training_step, eval_step, gate],
        sagemaker_session=session,
    )


if __name__ == "__main__":
    build_pipeline(sagemaker.Session()).upsert(role_arn=sagemaker.get_execution_role())
