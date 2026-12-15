#!/usr/bin/env bash
# Copy one stock dsgb10 rank file and patch Keys L10-35 wo_b.
# Never writes ~/dsgb10/weights/ds41f-1214/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RANK="${1:?usage: $0 <rank 0-3> [stock_dsw] [ablit_dsw] [sidecar]}"
STOCK="${2:-$HOME/dsgb10/weights/ds41f-1214/rank${RANK}.dsw}"
ABLIT="${3:-$HOME/dsgb10/weights/ds41f-1214-ablit/rank${RANK}.dsw}"
SIDECAR="${4:-$HOME/dsv41-1214-wo-b-ablit/wo_b_l10_35_1214.safetensors}"
CRC="$HERE/crc32c_stdin"
PY="${PYTHON:-python3}"

[[ -f "$STOCK" ]] || { echo "missing stock $STOCK"; exit 1; }
[[ -f "$SIDECAR" ]] || { echo "missing sidecar $SIDECAR (hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo)"; exit 1; }
if [[ "$STOCK" -ef "$ABLIT" ]]; then
  echo "refuse to write stock in place"
  exit 1
fi
if [[ ! -x "$CRC" ]]; then
  g++ -O2 -march=native -o "$CRC" "$HERE/crc32c_stdin.cpp"
fi
mkdir -p "$(dirname "$ABLIT")"
if [[ ! -f "$ABLIT" ]]; then
  echo "cp $STOCK -> $ABLIT"
  cp -a "$STOCK" "$ABLIT"
fi
"$PY" "$HERE/patch_dsw_wob.py" --dsw "$ABLIT" --sidecar "$SIDECAR" --rank "$RANK" --crc "$CRC"
echo "patched $ABLIT (stock untouched: $STOCK)"
