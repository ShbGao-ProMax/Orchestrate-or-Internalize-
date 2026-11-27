#!/bin/bash




























































CONFIG="wan2.2_ti2v_5b_from_pretrained.yaml"



NGPUS=8


torchrun --nproc_per_node=${NGPUS} \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port=12355 \
  -m lmms_engine.launch.cli \
  config_yaml=examples/wanvideo/configs/${CONFIG}




















