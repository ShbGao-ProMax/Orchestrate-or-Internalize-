#!/bin/bash













































CONFIG="dllm_train_muon_single_gpu.yaml"      





if [ "$CONFIG" = "dllm_train_muon_single_gpu.yaml" ]; then
  echo "Running single GPU training..."
  python -m lmms_engine.launch.cli \
    config_yaml=examples/diffusion_language_model/${CONFIG}




else
  echo "Running multi-GPU FSDP2 training..."
  NGPUS=8

  torchrun --nproc_per_node=${NGPUS} \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --master_port=12355 \
    -m lmms_engine.launch.cli \
    config_yaml=examples/diffusion_language_model/${CONFIG}
fi















