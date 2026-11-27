#!/bin/bash




set -x

ulimit -n 65535

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_PATH="$PROJECT_DIR/examples/video_tools/config"
CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR}"
PROJECT_NAME="LongVT"
EXPERIMENT_NAME="longvt-7b-rl-3gpu-debug"


MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH}"


DATA_PATH="${DATA_PATH:?Set DATA_PATH}"
TRAIN_FILE="$DATA_PATH/longvt_rl_selfqa_1k6.parquet"
VAL_FILE="$DATA_PATH/longvt_rl_selfqa_1k6.parquet"   


export VIDEO_ROOT="${VIDEO_ROOT:?Set VIDEO_ROOT}"


TOOL_CONFIG_PATH="$CONFIG_PATH/mcp_tool_config_local.yaml"


unset LLM_AS_A_JUDGE_BASE


export CUDA_VISIBLE_DEVICES=0,1,2
export NCCL_BLOCKING_WAIT=0
export TOKENIZERS_PARALLELISM=false
export FORCE_QWENVL_VIDEO_READER="decord"


export RAY_DEDUP_LOGS=0

cd "$PROJECT_DIR"

python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='timer1_multiturn_grpo' \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=3 \
    data.max_prompt_length=8192 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=False \
    data.truncation='left' \
    data.return_raw_chat=True \
    data.sglang_video=True \
    data.dataloader_num_workers=1 \
    data.return_multi_modal_inputs=False \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=3 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=bf16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.mixed_precision.reduce_dtype=bf16 \
    actor_rollout_ref.ref.fsdp_config.mixed_precision.buffer_dtype=bf16 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=3 \
    trainer.nnodes=1 \
    trainer.default_local_dir=$CKPT_DIR/$PROJECT_NAME/$EXPERIMENT_NAME \
    trainer.save_freq=20 \
    trainer.test_freq=999 \
    data.train_files=$TRAIN_FILE \
    data.val_files=$VAL_FILE \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG_PATH" \
    trainer.total_epochs=1 \
    trainer.val_before_train=False \
    trainer.rollout_data_dir=$CKPT_DIR/$PROJECT_NAME/$EXPERIMENT_NAME/rollout \
    custom_reward_function.path=$PROJECT_DIR/custom_rewards/tool_reward.py \
    +custom_reward_function.reward_kwargs.use_iou_reward=True \
    actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=disable
