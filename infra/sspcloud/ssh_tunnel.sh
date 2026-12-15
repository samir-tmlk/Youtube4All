#!/usr/bin/env bash
# Forward a remote SSPCloud T4 vLLM server to local macOS port 8000 so
# Youtube4All can use it transparently with LLM_MODE=local.
#
# Usage:
#   ./infra/sspcloud/ssh_tunnel.sh <user@sspcloud-host> [remote_port] [local_port]

set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <user@sspcloud-host> [remote_port=8000] [local_port=8000]" >&2
  exit 1
fi

SSH_TARGET="$1"
REMOTE_PORT="${2:-8000}"
LOCAL_PORT="${3:-8000}"

echo "[Youtube4All] Forwarding localhost:${LOCAL_PORT} -> ${SSH_TARGET}:localhost:${REMOTE_PORT}"
echo "[Youtube4All] Set in .env: LLM_MODE=local, LOCAL_LLM_BASE_URL=http://localhost:${LOCAL_PORT}/v1, LOCAL_LLM_MODEL=youtube4all-t4"

exec ssh -N -L "${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" "${SSH_TARGET}"
