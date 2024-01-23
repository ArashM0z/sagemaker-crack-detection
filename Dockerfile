FROM 763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.3.0-gpu-py311
RUN pip install --no-cache-dir mlflow==2.16.0 wandb==0.17.5 pillow==10.4.0
COPY sm_crack /opt/ml/code/sm_crack
ENV SAGEMAKER_PROGRAM=sm_crack/train.py
