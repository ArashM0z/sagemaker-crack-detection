.PHONY: install dev lint test smoke train-local-synthetic train-local download submit deploy invoke clean

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

lint:
	ruff check sm_crack tests

test:
	pytest --cov=sm_crack --cov-report=term-missing

smoke:
	WANDB_MODE=disabled sm-crack-train-local --synthetic --epochs 1 --batch-size 4 --image-size 64

download:
	sm-crack-train-local --epochs 0 --data-dir data/crack || true

train-local-synthetic:
	sm-crack-train-local --synthetic --epochs 3 --batch-size 16

train-local:
	sm-crack-train-local --data-dir data/crack --epochs 10 --batch-size 32

submit:
	python -m sm_crack.train_submit --instance-type ml.g5.xlarge --instance-count 4

deploy:
	python -m sm_crack.deploy --model-name crack-resnet50 --endpoint-name crack-detect-prod

invoke:
	python -m sm_crack.invoke --endpoint crack-detect-prod --image data/samples/bridge_deck.jpg

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache checkpoints data
