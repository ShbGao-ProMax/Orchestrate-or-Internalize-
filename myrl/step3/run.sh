#!/bin/bash







set -x

ulimit -n 65535

STEP3_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_PATH="$STEP3_DIR/data"
: "${MODEL_PATH:?Set MODEL_PATH to your checkpoint}"
if [ -d "$MODEL_PATH" ]; then MODEL_PATH="$(cd -- "$MODEL_PATH" && pwd)" || exit 1; fi

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false

export FORCE_QWENVL_VIDEO_READER=decord


export MAX_PIXELS=$((128*28*28))

export VIDEO_MAX_PIXELS=$((128*28*28))


export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_IB_DISABLE=1

VIDEO_ROOT="$(cd -- "${VIDEO_ROOT:?Set VIDEO_ROOT to the video directory}" && pwd)" || exit 1
cd "$STEP3_DIR" || exit 1
resolved_data=$(mktemp -d) || exit 1
trap 'rm -rf -- "$resolved_data"' EXIT
python3 "$STEP3_DIR/resolve_video_paths.py" "$DATA_PATH" "$VIDEO_ROOT" "$resolved_data" || exit 1
DATA_PATH=$resolved_data

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$DATA_PATH/train.parquet" \
    data.val_files="$DATA_PATH/test.parquet" \
    data.train_batch_size=8 \
    data.max_prompt_length=8192 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.video_key=videos \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.n=4 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_fast_image_processor=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.ref.strategy=fsdp2 \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path="$STEP3_DIR/reward.py" \
    custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='myrl_step3' \
    trainer.experiment_name='qwen2_5_vl_7b_video_mini' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=999 \
    trainer.test_freq=999 \
    trainer.val_before_train=False \
    trainer.total_epochs=1 \
    trainer.default_local_dir="$STEP3_DIR/ckpt"
