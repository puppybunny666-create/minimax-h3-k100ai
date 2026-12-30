#!/usr/bin/env bash
set -euo pipefail

DEPLOY_ROOT=${H3_DEPLOY_ROOT:-/opt/h3-k100ai}
export H3_STATE_DIR=${H3_STATE_DIR:-/var/lib/h3-k100ai}
MODE=${H3_MODE:-t2va}
MODEL_ROOT=${H3_MODEL_ROOT:-/models/MiniMax-H3}
PORT=${H3_PORT:-30010}
OUTPUT_DIR=${H3_OUTPUT_DIR:-/models/server-${PORT}}
LOG=${H3_LOG:-/models/sglang-${PORT}.log}

case "$MODE" in
  t2va|fl2va)
    MODEL_PATH=${H3_MODEL_PATH:-${MODEL_ROOT}/FL2VA}
    export SGLANG_MM_FA_QCHUNK=0
    export SGLANG_MM_VE_SP=0
    export SGLANG_MM_USP_TRITON=0
    ;;
  ref2va)
    MODEL_PATH=${H3_MODEL_PATH:-${MODEL_ROOT}/Ref2VA}
    export SGLANG_MM_FA_QCHUNK=${H3_FA_QCHUNK:-16384}
    export SGLANG_MM_VE_SP=1
    export SGLANG_MM_USP_TRITON=1
    ;;
  *) echo "H3_MODE must be t2va, fl2va or ref2va" >&2; exit 2 ;;
esac

if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  if [[ ${H3_RESTART:-0} != 1 ]]; then
    echo "H3 is already healthy on port ${PORT}; set H3_RESTART=1 to restart"
    exit 0
  fi
  "$DEPLOY_ROOT/deploy/stop.sh"
fi

python "$DEPLOY_ROOT/deploy/install.py" apply --mode "$MODE"
mkdir -p "$OUTPUT_DIR" "$(dirname "$LOG")"

# The values below are the actual runtime settings used for the reported tests.
export HIP_VISIBLE_DEVICES=${H3_VIS_DEV:-0,1,2,3,4,7}
export GPU_MAX_HW_QUEUES=4
export HIP_SYNC_HOST_ALLOC=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
export SGLANG_MM_FORCE_FA=1
export SGLANG_MM_ENCODER_SHARD=1
export SGLANG_MM_USP_ALLGATHER=0
export SGLANG_MM_FA_DIRECT=1
export SGLANG_MM_ARENA_GB=0
export SGLANG_MM_ARENA_GB_RANK0=0
export SGLANG_SKIP_SINGLETON_SP_GROUPS=1
export SGLANG_MM_FSDP_LITE=1
export SGLANG_MM_FSDP_PREFETCH=1
export SGLANG_MM_ROPE_CONT=1
export SGLANG_MM_LITE_SYNC=1
export SGLANG_MM_PREWARM_ALLOC=1
export SGLANG_MM_ENC_EMPTY_CACHE=1

# Diagnostic probes are explicitly off for performance and reproducibility.
export SGLANG_MM_WEIGHT_ORACLE=0
export SGLANG_MM_BLK0DUMP=0
export SGLANG_FLTRACE=0
export SGLANG_MM_WDUMP=0
export SGLANG_MM_FP32_RES=0
export SGLANG_MM_TEXTCHAIN=0
export SGLANG_MM_ATTN_TRACE=0
export SGLANG_MM_ALLOC_PROBE=0
export SGLANG_MM_MEMTRACE=0
export SGLANG_MM_LATENT_PROBE=0
export SGLANG_MM_LATENT_DUMP=0
export SGLANG_MM_TEXT_PROBE=0
export SGLANG_MM_ROPE_PROBE=0
export SGLANG_MM_ATTN_STATS=0
export SGLANG_MM_DIVERSITY=0
export SGLANG_MM_MODMEAN=0
export SGLANG_MM_DELTA=0
export SGLANG_MM_TOKNORM=0
export SGLANG_MM_SLABTRACE=0
export SGLANG_MM_CANARY=0

export SGLANG_MM_REQ_CACHE_CLEAR=1
export SGLANG_MM_ENC_OFFLOAD=${H3_ENC_OFFLOAD:-0}
export SGLANG_MM_VE_GPU=${H3_VE_GPU:-1}
export SGLANG_MM_VAE_HOME=${H3_VAE_HOME:-1}
export SGLANG_MM_USP_AG_DIRECT=1
export SGLANG_MM_USP_A2A_DIRECT=1
export SGLANG_MM_VAE_SP=1
export MODEL_PATH

nohup sglang serve --model-type diffusion --model-path "$MODEL_PATH" \
  --num-gpus 4 --sp-degree 4 --ulysses-degree 4 \
  --use-fsdp-inference \
  --dit-cpu-offload false --vae-cpu-offload false \
  --trust-remote-code --warmup-mode off \
  --host 0.0.0.0 --port "$PORT" --strict-ports \
  --attention-backend fa3 --output-path "$OUTPUT_DIR" \
  >"$LOG" 2>&1 &
echo "$!" > "$H3_STATE_DIR/server.pid"
echo "H3_STARTED mode=$MODE model=$MODEL_PATH port=$PORT log=$LOG"
