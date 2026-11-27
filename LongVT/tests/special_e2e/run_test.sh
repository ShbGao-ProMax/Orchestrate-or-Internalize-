#!/bin/bash
set -xeuo pipefail


CONFIG_NAME="$1"
ENGINE="${2:-vllm}"


huggingface-cli download Qwen/Qwen2.5-0.5B --local-dir "$HOME/models/Qwen/Qwen2.5-0.5B"


python3 -m verl.trainer.main_ppo \
    --config-name "$CONFIG_NAME" "$@" 