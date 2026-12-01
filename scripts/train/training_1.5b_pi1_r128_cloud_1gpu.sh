#!/usr/bin/env bash

set -euo pipefail

# This is a reduced cloud smoke test, not the original 8-GPU experiment.
# Run it from any directory on a Linux CUDA machine with one compatible GPU.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-$REPO_ROOT/checkpoints}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Math-1.5B}"
ROLLOUT_NAME="${ROLLOUT_NAME:-vllm}"
PYTHON_BIN="${PYTHON_BIN:-python}"

export CHECKPOINTS_DIR
export WANDB_MODE="${WANDB_MODE:-offline}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"

mkdir -p "$CHECKPOINTS_DIR"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python interpreter not found: $PYTHON_BIN" >&2
  echo "Set PYTHON_BIN to the interpreter used for installation, for example PYTHON_BIN=python3." >&2
  exit 1
fi

"$PYTHON_BIN" -c 'import sys; print("Python:", sys.executable); assert (3, 8) <= sys.version_info[:2] <= (3, 12), "This pinned vLLM stack requires Python 3.8-3.12"'
"$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(), "CUDA is not available"; assert torch.cuda.device_count() >= 1, "No CUDA GPU is visible"; capability = torch.cuda.get_device_capability(0); print("GPU:", torch.cuda.get_device_name(0), "compute capability:", capability); assert capability[0] >= 8, "This smoke-test path expects an Ampere-or-newer GPU (compute capability >= 8.0)"'
"$PYTHON_BIN" -c 'import flash_attn; print("flash-attn: OK")'

if [[ "$ROLLOUT_NAME" == "vllm" ]]; then
  "$PYTHON_BIN" -c 'import vllm; print("vLLM:", vllm.__version__)'
fi

"$PYTHON_BIN" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files=data/train/one_shot_rlvr/pi1_r128.parquet \
  data.val_files=data/test/math500.parquet \
  data.train_batch_size=1 \
  data.val_batch_size=1 \
  data.max_prompt_length=512 \
  data.max_response_length=256 \
  reward_model.reward_manager=naive \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=1024 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  +actor_rollout_ref.actor.fsdp_config.grad_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name="$ROLLOUT_NAME" \
  actor_rollout_ref.rollout.temperature=0.6 \
  +actor_rollout_ref.rollout.val_temperature=0.6 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.n=1 \
  +actor_rollout_ref.rollout.n_val=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  algorithm.kl_ctrl.kl_coef=0.001 \
  trainer.critic_warmup=0 \
  trainer.logger="['console']" \
  trainer.project_name=verl_few_shot \
  trainer.experiment_name=Qwen2.5-Math-1.5B-pi1_r128-cloud-1gpu \
  trainer.checkpoints_dir="$CHECKPOINTS_DIR" \
  +trainer.val_before_train=False \
  trainer.resume_mode=disable \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.save_freq=1 \
  trainer.test_freq=1 \
  trainer.default_hdfs_dir=null \
  trainer.total_training_steps=1 \
  trainer.total_epochs=1 \
  2>&1 | tee "$REPO_ROOT/verl_cloud_smoke.log"
