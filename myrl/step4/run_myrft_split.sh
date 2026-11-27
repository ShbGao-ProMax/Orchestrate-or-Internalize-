#!/bin/bash







set -x

ulimit -n 65535

STEP4_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_PATH="$(cd -- "${DATA_PATH:?Set DATA_PATH to the training data directory}" && pwd)" || exit 1
export DATA_PATH
: "${MODEL_PATH:?Set MODEL_PATH to your checkpoint}"
if [ -d "$MODEL_PATH" ]; then MODEL_PATH="$(cd -- "$MODEL_PATH" && pwd)" || exit 1; fi
TOOL_CONFIG_PATH="$STEP4_DIR/config/tool_config_vagu.yaml"

TRAIN_FILES=$(python3 - <<'PY'
import os
from pathlib import Path
files = sorted(Path(os.environ['DATA_PATH']).glob('vagu_rft_part_*.parquet'))
if not files:
    raise SystemExit('no split parquet files found')
print('[' + ','.join(str(p) for p in files) + ']')
PY
) || exit 1

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false
export FORCE_QWENVL_VIDEO_READER=decord

export PYTHONPATH="$STEP4_DIR${PYTHONPATH:+:$PYTHONPATH}"
VIDEO_ROOT="$(cd -- "${VIDEO_ROOT:?Set VIDEO_ROOT to the video directory}" && pwd)" || exit 1
export VIDEO_ROOT


export PPU_SDK=/usr/local/PPU_SDK
export CUDA_PATH=$PPU_SDK/CUDA_SDK
export CUDA_HOME=$CUDA_PATH
export PATH=$CUDA_PATH/bin:$PPU_SDK/bin:$PPU_SDK/asight/bin:$PPU_SDK/ppu-smi/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$PPU_SDK/lib:$PPU_SDK/sailSHMEM/lib:${LD_LIBRARY_PATH}


export MAX_PIXELS=$((224*224))
export VIDEO_MAX_PIXELS=$((224*224))




export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_IB_DISABLE=1


export RAY_memory_usage_threshold=0.98

cd "$STEP4_DIR" || exit 1

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$TRAIN_FILES" \
    data.train_batch_size=2 \
    data.max_prompt_length=14400 \
    data.max_response_length=6144 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.30 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.n=4 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_fast_image_processor=True \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG_PATH" \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=disable \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.strategy=fsdp2 \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path="$STEP4_DIR/reward.py" \
    custom_reward_function.name=compute_score \
    +custom_reward_function.reward_kwargs.use_iou_reward=True \
    +custom_reward_function.reward_kwargs.tool_use_reward=True \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='myrl_vagu' \
    trainer.experiment_name='vagu_grpo_tool_split' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=999 \
    trainer.val_before_train=False \
    trainer.total_epochs=2 \
    trainer.default_local_dir="$STEP4_DIR/ckpt_vagu_split" \
    trainer.rollout_data_dir="$STEP4_DIR/outputs/rollouts_vagu_split" \
    2>&1 | tee "$STEP4_DIR/run_vagu_split.log"
