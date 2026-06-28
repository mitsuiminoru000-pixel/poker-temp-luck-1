#!/bin/bash
# Launch the pocker_4 axon miner (live capture + adaptation) under pm2.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

command -v pm2 >/dev/null 2>&1 || { echo "pm2 not installed"; exit 1; }
[ -f .env ] || { echo ".env not found"; exit 1; }

eval "$(python3 - <<'PY'
from dotenv import dotenv_values
v = dotenv_values(".env")
def g(k, d=""): return v.get(k) or d
print(f'WALLET_NAME="{g("POKER44_WALLET_NAME")}"')
print(f'HOTKEY="{g("POKER44_WALLET_HOTKEY")}"')
print(f'NETUID="{g("POKER44_NETUID","126")}"')
print(f'AXON_PORT="{g("POKER44_AXON_PORT","9004")}"')
print(f'PM2_NAME="{g("POKER44_PM2_NAME","poker44_miner_4")}"')
PY
)"

NETWORK="${NETWORK:-finney}"
[ -n "${WALLET_NAME}" ] && [ -n "${HOTKEY}" ] || { echo "wallet/hotkey missing in .env"; exit 1; }

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src"
export PYTHONUNBUFFERED=1
export BT_NO_PARSE_CLI_ARGS=false

MINER_ARGS=(
  --netuid "$NETUID"
  --wallet.name "$WALLET_NAME"
  --wallet.hotkey "$HOTKEY"
  --subtensor.network "$NETWORK"
  --axon.port "$AXON_PORT"
  --logging.debug
  --blacklist.force_validator_permit
)

echo "Starting $PM2_NAME: netuid=$NETUID wallet=$WALLET_NAME hotkey=$HOTKEY port=$AXON_PORT (axon-data capture + live calibration)"
pm2 delete "$PM2_NAME" >/dev/null 2>&1 || true
pm2 start neurons/axon_miner.py \
  --name "$PM2_NAME" \
  --interpreter python3 \
  --cwd "$REPO_ROOT" \
  -- "${MINER_ARGS[@]}"
pm2 save || true
echo "Started. Logs: pm2 logs $PM2_NAME"
