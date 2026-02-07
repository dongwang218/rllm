set -e

# Arguments with defaults
MATRIX_CLUSTER_ID=${1:-mage}
FIXED_APPNAME=${2:-4B}
TRAIN_AGENTS=${3:-encoder,decoder}
NUM_TRAIN_NODE=${4:-4}
EXP_PREFIX=${5:-decrypto-qwen3-4b}

# Build experiment name from train_agents (replace commas with dashes)
TRAIN_AGENTS_SLUG=$(echo "$TRAIN_AGENTS" | tr ',' '-')
DATETIME_STR=$(date +"%Y%m%d-%H%M%S")
EXP_NAME="${EXP_PREFIX}-${TRAIN_AGENTS_SLUG}-${DATETIME_STR}"

OUTDIR="/checkpoint/sage/cerebro/mwm_online_rl/${EXP_NAME}"

# Paths derived from experiment name
TRACE_DB_PATH=$OUTDIR/unroll-traces.db
BATCH_DB_PATH=$OUTDIR/training-batches.db
CHECKPOINT_PATH=$OUTDIR/checkpoints

rm -rf $OUTDIR

echo "Configuration:"
echo "  MATRIX_CLUSTER_ID: $MATRIX_CLUSTER_ID"
echo "  TRAIN_AGENTS: $TRAIN_AGENTS"
echo "  FIXED_APPNAME: $FIXED_APPNAME"
echo "  EXP_NAME: $EXP_NAME"

echo ""
echo "Fetching cluster info for: $MATRIX_CLUSTER_ID"

# Extract RAY_ADDRESS from matrix status (suppress verbose output)
MATRIX_STATUS=$(matrix --cluster_id "$MATRIX_CLUSTER_ID" status 2>/dev/null)
# JSON is on the same line as "Head Info:", extract it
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

# Extract fixed endpoint and model from app metadata (suppress verbose output)
APP_METADATA=$(matrix --cluster_id "$MATRIX_CLUSTER_ID" get_app_metadata "$FIXED_APPNAME" 2>/dev/null)
FIXED_MODEL=$(echo "$APP_METADATA" | grep "^model_name:" | sed 's/model_name: *//')
FIXED_ENDPOINT=$(echo "$APP_METADATA" | grep "^endpoints:" | sed "s/.*'head': '\([^']*\)'.*/\1/")

# Validate fixed endpoint config
if [ -z "$FIXED_MODEL" ] || [ -z "$FIXED_ENDPOINT" ]; then
    echo "ERROR: Failed to extract fixed endpoint config from app metadata"
    echo "Run 'matrix --cluster_id $MATRIX_CLUSTER_ID get_app_metadata $FIXED_APPNAME' to debug"
    exit 1
fi

echo "  FIXED_MODEL: $FIXED_MODEL"
echo "  FIXED_ENDPOINT: $FIXED_ENDPOINT"
echo "  TRACE_DB_PATH: $TRACE_DB_PATH"
echo "  BATCH_DB_PATH: $BATCH_DB_PATH"

rm -rf $TRACE_DB_PATH

RUNTIME_ENV_JSON=$(cat <<EOF
{
  "working_dir": ".",
  "excludes": ["*.json", "*.db", "*/logs/", "*/outputs/", "*/wandb/", "*/checkpoints/"],
  "env_vars": {
    "PYTHONPATH": "/home/dongwang/workspace/github/rl/mage/src:$PYTHONPATH",
    "WANDB_ENTITY": "sage-mwm"
  }
}
EOF
)

    # "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
    # "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
    # "VLLM_USE_V1": "1",
    # "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
    # "VLLM_ENGINE_ITERATION_TIMEOUT_S": "100000000000",
# "sage-mwm"

#  matrix --cluster_id mage deploy_applications --action add --applications "[{'model_name': '/datasets/pretrained-llms/Qwen3-4B-Instruct-2507', 'min_replica': 8, 'model_size': 'Qwen3-8B', 'name': '4B', 'use_grpc': 'false', 'ray_resources': {'num_cpus': 1}}]"

JOB_ID=$(ray job submit --address="$RAY_ADDRESS" \
    --working-dir . \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    --no-wait \
    -- \
    python3 decrypto/train_mage_decrypto_flow.py \
    data.train_batch_size=32 \
    data.max_prompt_length=16400 \
    data.max_response_length=8192 \
    actor_rollout_ref.model.path=/datasets/pretrained-llms/Qwen3-4B-Instruct-2507 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode="async" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.adv_estimator=grpo \
    \
    `# Compact filtering: exclude invalid samples (timeout, length exceeded) from training.` \
    `# filter_before_advantage=True ensures they don't affect GRPO normalization,` \
    `# which is important when rewards can be positive/negative (invalid samples have 0 reward).` \
    rllm.compact_filtering.enable=True \
    rllm.compact_filtering.filter_before_advantage=True \
    rllm.compact_filtering.mask_max_prompt_length_exceeded=True \
    rllm.compact_filtering.mask_max_response_length_exceeded=True \
    rllm.compact_filtering.mask_max_turns_exceeded=False \
    rllm.compact_filtering.mask_timeout=True \
    rllm.rejection_sample.enable=False \
    rllm.rejection_sample.multiplier=1.0 \
    rllm.stepwise_advantage.enable=True \
    rllm.stepwise_advantage.mode=broadcast \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='mage-decrypto' \
    trainer.experiment_name="$EXP_NAME" \
    trainer.default_local_dir="$CHECKPOINT_PATH" \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=$NUM_TRAIN_NODE \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.default_hdfs_dir=null \
    trainer.total_epochs=100 \
    rllm.workflow.use_workflow=True \
    +mage.train_agents="[$TRAIN_AGENTS]" \
    +mage.fixed_endpoint.endpoint="$FIXED_ENDPOINT" \
    +mage.fixed_endpoint.model="$FIXED_MODEL" \
    +mage.trace_db_path="$TRACE_DB_PATH" \
    rllm.batch_store.enable=True \
    rllm.batch_store.path="$BATCH_DB_PATH" \
    rllm.batch_store.sample_rate=1.0
    )

# pkill -9 -f 'ray::WorkerDict'

# Extract job ID from the submission output (format: "raysubmit_XXXX")
JOB_ID=$(echo "$JOB_ID" | grep -oE 'raysubmit_[a-zA-Z0-9]+' | head -1)
echo "Submitted job: $JOB_ID"

cleanup() {
    echo "Stopping job $JOB_ID..."
    ray job stop --address="$RAY_ADDRESS" "$JOB_ID"
    exit 0
}

trap cleanup INT TERM

# Follow the logs (this blocks until job completes or we interrupt)
ray job logs --address="$RAY_ADDRESS" --follow "$JOB_ID"