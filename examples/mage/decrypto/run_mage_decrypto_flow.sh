set -e
set -x

# Get script directory for locating Python files
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Arguments with defaults
# DECODER_APPNAME defaults to ENCODER_APPNAME if not specified (same model for encoder/decoder)
MATRIX_CLUSTER_ID=${1:-mage}
ENCODER_APPNAME=${2:-4B}
DECODER_APPNAME=${3:-$ENCODER_APPNAME}
INTERCEPTOR_APPNAME=${4:-4B}
TRACE_DB_PATH=${5:-$(pwd)/mage-decrypto-eval-traces.db}

echo "Fetching cluster info for: $MATRIX_CLUSTER_ID"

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

# Extract decoder endpoint and model from app metadata
DECODER_METADATA=$(matrix --cluster_id "$MATRIX_CLUSTER_ID" get_app_metadata "$DECODER_APPNAME" 2>/dev/null)
DECODER_MODEL=$(echo "$DECODER_METADATA" | grep "^model_name:" | sed 's/model_name: *//')
DECODER_ENDPOINT=$(echo "$DECODER_METADATA" | grep "^endpoints:" | sed "s/.*'head': '\([^']*\)'.*/\1/")

# Validate decoder config
if [ -z "$DECODER_MODEL" ] || [ -z "$DECODER_ENDPOINT" ]; then
    echo "ERROR: Failed to extract decoder config from app metadata"
    echo "Run 'matrix --cluster_id $MATRIX_CLUSTER_ID get_app_metadata $DECODER_APPNAME' to debug"
    exit 1
fi

echo "  DECODER_MODEL: $DECODER_MODEL"
echo "  DECODER_ENDPOINT: $DECODER_ENDPOINT"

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

# Run locally
python3 "$SCRIPT_DIR/run_mage_decrypto_flow.py" \
    --encoder_model="$ENCODER_MODEL" \
    --encoder_base_url="$ENCODER_ENDPOINT" \
    --decoder_model="$DECODER_MODEL" \
    --decoder_base_url="$DECODER_ENDPOINT" \
    --interceptor_model="$INTERCEPTOR_MODEL" \
    --interceptor_base_url="$INTERCEPTOR_ENDPOINT" \
    --trace_db_path="$TRACE_DB_PATH"
