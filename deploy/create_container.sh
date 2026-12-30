#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${H3_IMAGE:-harbor.sourcefind.cn:5443/dcu/admin/base/custom:sglang-ubuntu22.04-dtk26.04-py3.10-20260731-MiniMax-H3}
NAME=${H3_CONTAINER:-minimax-h3}
MODEL_ROOT=${H3_MODEL_ROOT:?Set H3_MODEL_ROOT to the host directory containing FL2VA/ and Ref2VA/}
OUTPUT_ROOT=${H3_OUTPUT_ROOT:-${PWD}/h3-output}
STATE_ROOT=${H3_STATE_ROOT:-${PWD}/h3-state}
HYHAL_ROOT=${H3_HYHAL_ROOT:-/opt/hyhal}
PORT=${H3_PORT:-30010}

if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "Container $NAME already exists; not recreating it"
  exit 0
fi
for path in "$REPO_ROOT" "$MODEL_ROOT" "$HYHAL_ROOT"; do
  [[ -d $path ]] || { echo "Missing directory: $path" >&2; exit 1; }
done
mkdir -p "$OUTPUT_ROOT" "$STATE_ROOT"

docker run -d --name "$NAME" \
  --network host --privileged --shm-size 200g \
  --device=/dev/kfd --device=/dev/dri --device=/dev/mkfd \
  --group-add video \
  --restart unless-stopped \
  -e TZ=Asia/Shanghai \
  -v "$REPO_ROOT:/opt/h3-k100ai:ro" \
  -v "$MODEL_ROOT:/models/MiniMax-H3:ro" \
  -v "$OUTPUT_ROOT:/models/server-${PORT}" \
  -v "$STATE_ROOT:/var/lib/h3-k100ai" \
  -v "$HYHAL_ROOT:/opt/hyhal:ro" \
  --entrypoint bash "$IMAGE" -lc 'sleep infinity'

echo "H3_CONTAINER_READY name=$NAME"
echo "Next: docker exec $NAME bash /opt/h3-k100ai/deploy/start.sh"
