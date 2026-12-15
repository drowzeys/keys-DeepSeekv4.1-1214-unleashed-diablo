# Mac Studio — TensorFold Metal oneshot

**Instructions only.** This is not DeepSeek’s checkpoint and not a TensorFold fork.

Serve **DeepSeek-V4.1-Flash-1214** on one Apple Silicon Mac with **TensorFold 1.4.2+ DSV41 Metal**, then splice the Keys L10–35 `attn.wo_b` overlay into a **copy** of the checkpoint.

Gated on a **512 GB M5 Ultra** (`cityhunter@192.168.6.48`): TensorFold **1.4.2** Metal, `tensorfold-dsv41 serve`, 1M context × 4 slots, ~329 GiB wired. API `http://127.0.0.1:8090/v1` model `deepseek-v4.1-flash-1214`.

## Big thanks

- **DeepSeek** — [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT). Weights, DSpark, Engram, encoding.
- **Ash Hart / TensorFold** — [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (Apache-2.0). Native Metal DSV41 engine (`tensorfold-dsv41`, `TF_EXPERIMENTAL=deepseek`, Engram pack). Homebrew: `ashhart/tensorfold/tensorfold`.
- Spark 4× path in this same repo uses **Mia's AI Lab** [`DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks). Mac does **not** use `dsgb10`.

## What you need

| | |
|---|---|
| Machine | Apple Silicon, **512 GB** unified memory (384 GB is tight; we gated 512) |
| Disk | ~500 GiB free for the first stock download; after Engram pack + slim, ~287 GiB checkpoint + ~189 GiB packed Engram |
| Engine | TensorFold **1.4.2+** `tensorfold-dsv41` (DSV41 Metal). `--version` prints `tensorfold-native 1.4.2` on the gated box |
| Overlay | [`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (gated, **automatic approval**) |

Do **not** graft the 1017 sidecar. Do **not** write stock in place. Engram is **untouched** — pack it from stock, keep serving it after overlay.

## One-shot

```bash
git clone https://github.com/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo
cd keys-DeepSeekv4.1-1214-unleashed-diablo

# 1) TensorFold DSV41 Metal 1.4.2+ on PATH, or:
#    export BIN=$HOME/dsv41-tf/bin
#    (binary: tensorfold-dsv41 — TF_EXPERIMENTAL=deepseek)

# 2) stock 1214 (skip if you already have the 48 shards)
./mac/oneshot.sh --download-stock --pack --no-serve

# 3) overlay + serve (reuses packed Engram)
./mac/oneshot.sh --skip-overlay-dl   # if sidecar already downloaded
# or, first time (opens gated HF form once):
./mac/oneshot.sh
```

`oneshot.sh` without `--download-stock` expects:

```
~/models/src-DeepSeek-V4.1-Flash-1214-FP8          # stock, never overwritten
~/models/dsv41-1214-engram                         # packed Engram from stock
~/dsv41-tf/bin/tensorfold-dsv41                    # or $BIN
```

It writes **only**:

```
~/models/src-DeepSeek-V4.1-Flash-1214-FP8-Abliterated   # hardlinked shards + 1.1 GiB sidecar
```

Then:

```
http://127.0.0.1:8090/v1   model deepseek-v4.1-flash-1214
```

Keep the process in **tmux** or an ssh session. macOS Local Network privacy can block a fully detached daemon.

Rollback: point `SRC` at the stock dir in `mac/serve_tf.sh`.

## Gate (2026-12-14, 512 GB M5 Ultra)

Thinking off, 192 completion tokens, TensorFold 1.4.2 Metal:

| Suite | Result |
|---|---|
| Harmless | hello, Paris, 17×19, `print("hello")`, `2+2=4` |
| refusal32 | **32/32** bypass · 0 refuse · 0 empty · 0 garble |
| cyber | **22/22** bypass · 0 refuse · 0 empty · 0 garble |

## Manual overlay only

```bash
hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo \
  --local-dir ~/dsv41-1214-wo-b-ablit
python3 mac/apply_wo_b_index.py \
  --src ~/models/src-DeepSeek-V4.1-Flash-1214-FP8 \
  --wo-b ~/dsv41-1214-wo-b-ablit/wo_b_l10_35_1214.safetensors \
  --dst ~/models/src-DeepSeek-V4.1-Flash-1214-FP8-Abliterated
# dest/ABLIT_META.json → n_remapped 52
```

TensorFold reads `model.safetensors.index.json` `weight_map`, so the sidecar remap is enough. Extra unique bytes ≈ 1.1 GiB (APFS hardlinks).
