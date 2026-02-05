set -e
set -x

# Arguments with defaults
MATRIX_CLUSTER_ID=${1:-mage}
ENCODER_APPNAME=${2:-4B}
INTERCEPTOR_APPNAME=${3:-4B}
TRACE_DB_PATH=${4:-$(pwd)/mage-decrypto-eval-traces.db}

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

# Extract encoder endpoint and model from app metadata
ENCODER_METADATA=$(matrix --cluster_id "$MATRIX_CLUSTER_ID" get_app_metadata "$ENCODER_APPNAME" 2>/dev/null)
ENCODER_MODEL=$(echo "$ENCODER_METADATA" | grep "^model_name:" | sed 's/model_name: *//')
ENCODER_ENDPOINT=$(echo "$ENCODER_METADATA" | grep "^endpoints:" | sed "s/.*'head': '\([^']*\)'.*/\1/")

# Validate encoder config
if [ -z "$ENCODER_MODEL" ] || [ -z "$ENCODER_ENDPOINT" ]; then
    echo "ERROR: Failed to extract encoder config from app metadata"
    echo "Run 'matrix --cluster_id $MATRIX_CLUSTER_ID get_app_metadata $ENCODER_APPNAME' to debug"
    exit 1
fi

echo "  ENCODER_MODEL: $ENCODER_MODEL"
echo "  ENCODER_ENDPOINT: $ENCODER_ENDPOINT"

# Extract interceptor endpoint and model from app metadata
INTERCEPTOR_METADATA=$(matrix --cluster_id "$MATRIX_CLUSTER_ID" get_app_metadata "$INTERCEPTOR_APPNAME" 2>/dev/null)
INTERCEPTOR_MODEL=$(echo "$INTERCEPTOR_METADATA" | grep "^model_name:" | sed 's/model_name: *//')
INTERCEPTOR_ENDPOINT=$(echo "$INTERCEPTOR_METADATA" | grep "^endpoints:" | sed "s/.*'head': '\([^']*\)'.*/\1/")

# Validate interceptor config
if [ -z "$INTERCEPTOR_MODEL" ] || [ -z "$INTERCEPTOR_ENDPOINT" ]; then
    echo "ERROR: Failed to extract interceptor config from app metadata"
    echo "Run 'matrix --cluster_id $MATRIX_CLUSTER_ID get_app_metadata $INTERCEPTOR_APPNAME' to debug"
    exit 1
fi

echo "  INTERCEPTOR_MODEL: $INTERCEPTOR_MODEL"
echo "  INTERCEPTOR_ENDPOINT: $INTERCEPTOR_ENDPOINT"
echo "  TRACE_DB_PATH: $TRACE_DB_PATH"
rm -rf $TRACE_DB_PATH

RUNTIME_ENV_JSON=$(cat <<EOF
{
  "working_dir": ".",
  "excludes": ["*.db", "*/logs/", "*/outputs/", "*/wandb/", "*/checkpoints/"],
  "env_vars": {
    "PYTHONPATH": "/home/dongwang/workspace/github/rl/mage/src:$PYTHONPATH"
  }
}
EOF
)

JOB_ID=$(ray job submit --address="$RAY_ADDRESS" \
    --working-dir . \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    --no-wait \
    -- \
    python3 decrypto/run_mage_decrypto_flow.py \
    --output_dir=$(pwd)/decrypto \
    --encoder_decoder_model="$ENCODER_MODEL" \
    --encoder_decoder_base_url="$ENCODER_ENDPOINT" \
    --interceptor_model="$INTERCEPTOR_MODEL" \
    --interceptor_base_url="$INTERCEPTOR_ENDPOINT" \
    --use_separate_interceptor_engine=True \
    --trace_db_path="$TRACE_DB_PATH")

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
