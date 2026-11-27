#!/bin/bash


































































NGPUS=8

torchrun --nproc_per_node=${NGPUS} \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port=12356 \
  -m lmms_engine.launch.cli \
  config_yaml=examples/llava_onevision1_5/example.yaml






















