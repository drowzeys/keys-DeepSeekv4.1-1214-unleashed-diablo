#!/usr/bin/env bash
# Serve Keys-abliterated DeepSeek-V4.1-Flash-1214 with TensorFold Metal.
# Foreground. On macOS Sequoia+, Local Network privacy can block a detached
# daemon; keep this process in tmux or an ssh session.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SRC="${SRC:-$HOME/models/src-DeepSeek-V4.1-Flash-1214-FP8-Abliterated}"
BIN="${BIN:-$HOME/dsv41-tf/bin}"
ENGRAM="${ENGRAM:-$HOME/models/dsv41-1214-engram}"
PORT="${PORT:-8090}"
CTX="${CTX:-1048576}"
PAR="${PAR:-4}"
NAME="${NAME:-deepseek-v4.1-flash-1214}"
ASSETS="${ASSETS:-$HOME/dsv41-tf/assets}"

[[ -f "$SRC/ABLIT_META.json" ]] || {
  echo "dest $SRC has no ABLIT_META.json — run mac/oneshot.sh first"
  exit 1
}
[[ -x "$BIN/tensorfold-dsv41" ]] || { echo "missing $BIN/tensorfold-dsv41"; exit 1; }
[[ -d "$ENGRAM" ]] || { echo "missing packed Engram $ENGRAM (oneshot --pack)"; exit 1; }

export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
export TF_EXPERIMENTAL=deepseek
export TF_DSV41_ENGRAM_DIR="$ENGRAM"
if [[ -d "$ASSETS" ]]; then
  export TF_DSV41_ASSETS="$ASSETS"
fi

if command -v lsof >/dev/null; then
  kill $(lsof -ti tcp:"$PORT" -sTCP:LISTEN) 2>/dev/null || true
  sleep 1
fi

echo "$(date) start $SRC port=$PORT ctx=$CTX par=$PAR"
"$BIN/tensorfold-dsv41" serve "$SRC" \
  --host 0.0.0.0 --port "$PORT" --name "$NAME" \
  --context "$CTX" --parallel "$PAR" \
  --keep-warm 31536000 --no-update-check ${EXTRA:-} &
pid=$!
echo $pid > /tmp/dsv41-tf-ablit.pid
if [[ -f "$HERE/memguard.py" ]]; then
  python3 "$HERE/memguard.py" --pid "$pid" --min-gb "${MEMGUARD_GIB:-45}" &
fi
wait "$pid"
echo "$(date) server exited rc=$?"
