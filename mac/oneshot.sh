#!/usr/bin/env bash
# One-shot: Keys L10-35 wo_b overlay on DeepSeek-V4.1-Flash-1214 + TensorFold Metal.
# Never writes the stock checkpoint in place.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

STOCK="${STOCK:-$HOME/models/src-DeepSeek-V4.1-Flash-1214-FP8}"
DEST="${DEST:-$HOME/models/src-DeepSeek-V4.1-Flash-1214-FP8-Abliterated}"
OVERLAY="${OVERLAY:-$HOME/dsv41-1214-wo-b-ablit}"
ENGRAM="${ENGRAM:-$HOME/models/dsv41-1214-engram}"
BIN="${BIN:-$HOME/dsv41-tf/bin}"
PORT="${PORT:-8090}"
CTX="${CTX:-1048576}"
PAR="${PAR:-4}"
NAME="${NAME:-deepseek-v4.1-flash-1214}"
DO_STOCK=0
DO_OVERLAY_DL=1
DO_PACK=0
DO_SLIM=0
DO_SERVE=1

usage() {
  cat <<EOF
Usage: $0 [options]

  --stock DIR       stock DeepSeek-V4.1-Flash-1214 dir (default \$STOCK)
  --dest DIR        NEW ablit dest (default \$DEST). Never equal to --stock.
  --overlay DIR     Keys overlay download dir (default \$OVERLAY)
  --engram DIR      packed Engram dir (default \$ENGRAM)
  --bin DIR         TensorFold dsv41 bin dir (default \$BIN or PATH)
  --download-stock  hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 (~476 GiB)
  --skip-overlay-dl assume overlay already in --overlay
  --pack            pack Engram from stock (needs ~215 GiB free)
  --slim            after pack, drop Engram embed tables from shards 47/48
  --no-serve        stop after overlay
  --port N          default 8090
  --context N       default 1048576
  --parallel N      default 4

Needs: Apple Silicon, ~512 GiB unified memory, TensorFold 1.4.2+ tensorfold-dsv41
(TF_EXPERIMENTAL=deepseek). Overlay is gated auto-approve on Hugging Face.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stock) STOCK=$2; shift 2 ;;
    --dest) DEST=$2; shift 2 ;;
    --overlay) OVERLAY=$2; shift 2 ;;
    --engram) ENGRAM=$2; shift 2 ;;
    --bin) BIN=$2; shift 2 ;;
    --download-stock) DO_STOCK=1; shift ;;
    --skip-overlay-dl) DO_OVERLAY_DL=0; shift ;;
    --pack) DO_PACK=1; shift ;;
    --slim) DO_SLIM=1; shift ;;
    --no-serve) DO_SERVE=0; shift ;;
    --port) PORT=$2; shift 2 ;;
    --context) CTX=$2; shift 2 ;;
    --parallel) PAR=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown $1"; usage; exit 1 ;;
  esac
done

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo "this oneshot is for Apple Silicon macOS"
  exit 1
fi
mem_gb=$(sysctl -n hw.memsize | awk '{printf "%d", $1/1024/1024/1024}')
if [[ "$mem_gb" -lt 384 ]]; then
  echo "WARN: ${mem_gb} GiB RAM. Gated path was 512 GiB M5 Ultra (~329 GiB wired)."
fi

find_bin() {
  if [[ -x "$BIN/tensorfold-dsv41" ]]; then echo "$BIN"; return; fi
  if command -v tensorfold-dsv41 >/dev/null; then dirname "$(command -v tensorfold-dsv41)"; return; fi
  echo ""
}
BIN=$(find_bin)
if [[ -z "$BIN" ]]; then
  echo "missing tensorfold-dsv41. Install TensorFold 1.4.2+ DSV41 Metal"
  echo "  (ashhart/TensorFold: TF_EXPERIMENTAL=deepseek, zig build dsv41-metal-serve)"
  echo "  or set BIN=/path/to/dsv41-tf/bin"
  exit 1
fi
echo "tensorfold-dsv41: $BIN/tensorfold-dsv41"
"$BIN/tensorfold-dsv41" --version 2>/dev/null | head -1 || true

hf_bin() {
  if command -v hf >/dev/null; then echo hf; return; fi
  if [[ -x $HOME/omlx-085-venv/bin/hf ]]; then echo "$HOME/omlx-085-venv/bin/hf"; return; fi
  echo ""
}

if [[ "$DO_STOCK" == 1 ]]; then
  HF=$(hf_bin)
  [[ -n "$HF" ]] || { echo "need huggingface_hub CLI (pip install huggingface_hub)"; exit 1; }
  mkdir -p "$STOCK"
  echo "download stock 1214 -> $STOCK"
  "$HF" download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
    --local-dir "$STOCK"
fi

[[ -f "$STOCK/model.safetensors.index.json" ]] || {
  echo "stock checkpoint missing at $STOCK (pass --download-stock or --stock DIR)"
  exit 1
}

SIDE="$OVERLAY/wo_b_l10_35_1214.safetensors"
if [[ "$DO_OVERLAY_DL" == 1 && ! -f "$SIDE" ]]; then
  HF=$(hf_bin)
  [[ -n "$HF" ]] || { echo "need huggingface_hub CLI"; exit 1; }
  mkdir -p "$OVERLAY"
  echo "download Keys overlay (gated, automatic approval) -> $OVERLAY"
  "$HF" download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo \
    --local-dir "$OVERLAY"
fi
[[ -f "$SIDE" ]] || { echo "missing sidecar $SIDE"; exit 1; }

if [[ "$(cd "$STOCK" && pwd)" == "$(mkdir -p "$DEST" && cd "$DEST" && pwd)" ]]; then
  echo "refuse to write stock in place"
  exit 1
fi

echo "overlay dest $DEST"
python3 "$HERE/apply_wo_b_index.py" --src "$STOCK" --dst "$DEST" --wo-b "$SIDE"
python3 -c "import json; m=json.load(open('$DEST/ABLIT_META.json')); assert m['n_remapped']==52, m; print('n_remapped', m['n_remapped'])"

if [[ "$DO_PACK" == 1 ]]; then
  [[ -x "$BIN/tf-dsv41-engram-pack" ]] || { echo "missing $BIN/tf-dsv41-engram-pack"; exit 1; }
  mkdir -p "$ENGRAM"
  echo "pack Engram from stock (untouched by overlay) -> $ENGRAM"
  "$BIN/tf-dsv41-engram-pack" pack "$STOCK" "$ENGRAM"
  "$BIN/tf-dsv41-engram-pack" verify "$STOCK" "$ENGRAM"
fi

if [[ "$DO_SLIM" == 1 ]]; then
  echo "slim is optional and rewrites stock shards 47/48 — refusing automatic slim."
  echo "see mac/MAC.md if you already packed Engram and want to reclaim ~189 GiB"
fi

if [[ "$DO_SERVE" != 1 ]]; then
  echo "overlay ready. serve with:"
  echo "  STOCK=$DEST ENGRAM=$ENGRAM BIN=$BIN $HERE/serve_tf.sh"
  exit 0
fi

export SRC="$DEST"
export ENGRAM BIN PORT CTX PAR NAME
exec bash "$HERE/serve_tf.sh"
