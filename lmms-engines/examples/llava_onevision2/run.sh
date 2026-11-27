#!/bin/bash
































NGPUS=8



export HF_HUB_TRUST_REMOTE_CODE=1
export TRUST_REMOTE_CODE=1

torchrun --nproc_per_node=${NGPUS} \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port=12356 \
  -m lmms_engine.launch.cli \
  config_yaml=examples/llava_onevision2/example.yaml
