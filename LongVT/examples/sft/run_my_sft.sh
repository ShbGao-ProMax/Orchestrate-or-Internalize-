#!/bin/bash









set -x
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
engine_dir="$(cd -- "$script_dir/../../../lmms-engines" && pwd)"

MODE=${1:-native}

if [ "$MODE" = "native" ]; then
    CONFIG="$script_dir/my_sft_qwen_native.yaml"
elif [ "$MODE" = "rft" ]; then
    CONFIG="$script_dir/my_sft_from_rft.yaml"
elif [ "$MODE" = "rft_filtered" ]; then
    CONFIG="$script_dir/my_sft_from_rft_filtered64.yaml"
elif [ "$MODE" = "diagnose" ]; then
    CONFIG="$script_dir/my_sft_diagnose.yaml"
else
    echo "用法: bash run_my_sft.sh [native|rft|rft_filtered|diagnose]"
    exit 1
fi

echo "[INFO] 模式: $MODE"
echo "[INFO] 配置: $CONFIG"


export NCCL_BLOCKING_WAIT=0
export TOKENIZERS_PARALLELISM=false
export FORCE_QWENVL_VIDEO_READER="decord"


export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_TIMEOUT=600


export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7


cd "$engine_dir" || exit 1
torchrun \
    --nproc_per_node 8 \
    --master_addr 127.0.0.1 \
    --node_rank 0 \
    --master_port 29500 \
    --nnodes 1 \
    -m lmms_engine.launch.cli config_yaml=$CONFIG
