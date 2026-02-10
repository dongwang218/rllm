#!/bin/bash
set -e

# Arguments with defaults
MATRIX_CLUSTER_ID=${1:-deepscaler}
NUM_TRAIN_NODE=${2:-1}
MODEL_PATH=${3:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}
EXP_PREFIX=${4:-deepscaler-1.5b-16k}

# Build experiment name
DATETIME_STR=$(date +"%Y%m%d-%H%M%S")
EXP_NAME="${EXP_PREFIX}-${NUM_TRAIN_NODE}node-${DATETIME_STR}"

OUTDIR="/checkpoint/sage/cerebro/deepscaler/${EXP_NAME}"
CHECKPOINT_PATH=$OUTDIR/checkpoints
BATCH_DB_PATH=$OUTDIR/training-batches.db

# Scale parameters based on number of nodes
# Base config is for 1 node (8 GPUs)
# train_batch_size scales with nodes, ppo_mini_batch_size stays same
TRAIN_BATCH_SIZE=$((128 * NUM_TRAIN_NODE))
PPO_MINI_BATCH_SIZE=64

echo "Configuration:"
echo "  MATRIX_CLUSTER_ID: $MATRIX_CLUSTER_ID"
echo "  NUM_TRAIN_NODE: $NUM_TRAIN_NODE"
echo "  MODEL_PATH: $MODEL_PATH"
echo "  EXP_NAME: $EXP_NAME"
echo "  TRAIN_BATCH_SIZE: $TRAIN_BATCH_SIZE"
echo "  CHECKPOINT_PATH: $CHECKPOINT_PATH"

echo ""
echo "Fetching cluster info for: $MATRIX_CLUSTER_ID"

# Extract RAY_ADDRESS from matrix status
MATRIX_STATUS=$(matrix --cluster_id "$MATRIX_CLUSTER_ID" status 2>/dev/null)
HEAD_INFO=$(echo "$MATRIX_STATUS" | grep "Head Info:" | sed 's/.*Head Info: *//' | tr -d '{}' | tr ',' '\n')
HOSTNAME=$(echo "$HEAD_INFO" | grep '"hostname"' | sed 's/.*: *"\([^"]*\)".*/\1/')
DASHBOARD_PORT=$(echo "$HEAD_INFO" | grep '"dashboard_port"' | sed 's/.*: *\([0-9]*\).*/\1/')

# Validate RAY_ADDRESS
if [ -z "$HOSTNAME" ] || [ -z "$DASHBOARD_PORT" ]; then
    echo "ERROR: Failed to extract RAY_ADDRESS from matrix status"
    echo "Run 'matrix --cluster_id $MATRIX_CLUSTER_ID status' to debug"
    exit 1
fi

RAY_ADDRESS="http://${HOSTNAME}:${DASHBOARD_PORT}"
echo "  RAY_ADDRESS: $RAY_ADDRESS"

RUNTIME_ENV_JSON=$(cat <<EOF
{
  "working_dir": ".",
  "excludes": ["*.json", "*.db", "*/logs/", "*/outputs/", "*/wandb/", "*/checkpoints/"],
  "env_vars": {
    "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
    "VLLM_USE_V1": "1",
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
    "VLLM_ENGINE_ITERATION_TIMEOUT_S": "100000000000"
  }
}
EOF
)

JOB_ID=$(ray job submit --address="$RAY_ADDRESS" \
    --working-dir . \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    --no-wait \
    -- \
    python3 -m examples.deepscaler.train_deepscaler \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.val_batch_size=30 \
    data.max_prompt_length=2048 \
    data.max_response_length=16384 \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=30000 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode="async" \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    rllm.mask_truncated_samples=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='deepscaler' \
    trainer.experiment_name="$EXP_NAME" \
    trainer.default_local_dir="$CHECKPOINT_PATH" \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=$NUM_TRAIN_NODE \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.default_hdfs_dir=null \
    rllm.agent.max_steps=1 \
    rllm.stepwise_advantage.enable=False \
    rllm.batch_store.enable=True \
    rllm.batch_store.path="$BATCH_DB_PATH" \
    trainer.total_epochs=100
    )

# Extract job ID from the submission output
JOB_ID=$(echo "$JOB_ID" | grep -oE 'raysubmit_[a-zA-Z0-9]+' | head -1)
echo "Submitted job: $JOB_ID"

cleanup() {
    echo "Stopping job $JOB_ID..."
    ray job stop --address="$RAY_ADDRESS" "$JOB_ID"
    exit 0
}

trap cleanup INT TERM

# Follow the logs
ray job logs --address="$RAY_ADDRESS" --follow "$JOB_ID"
