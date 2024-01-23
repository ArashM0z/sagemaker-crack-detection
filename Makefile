.PHONY: train-local submit deploy invoke

train-local:
	SM_CHANNEL_TRAIN=./data/train SM_CHANNEL_VALIDATION=./data/val \
	    SM_MODEL_DIR=./checkpoints EPOCHS=2 python -m sm_crack.train

submit:
	python -m sm_crack.train_submit --instance-type ml.g5.xlarge --instance-count 4

deploy:
	python -m sm_crack.deploy --model-name crack-resnet50 --endpoint-name crack-detect-prod

invoke:
	python -m sm_crack.invoke --endpoint crack-detect-prod --image data/samples/bridge_deck.jpg
