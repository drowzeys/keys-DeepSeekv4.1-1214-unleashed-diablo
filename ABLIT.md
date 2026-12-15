# Keys abliteration (anchored tensors) — V4.1 Flash 1214

Same family as the published 0731 / Vision-EXP / September V4.1-Flash / 1017 packs. **Not** a dealignai graft. **Not** Blackfrost `DERISKED=1`.

mHC-resistant: rank-1 `attn.wo_b` projection. 1017 sidecar tensors do **not** transfer — 1214 `wo_b` hashes differ (same shape 5120×8192 FP8 e4m3 + UE8M0 32×32). This overlay projects the Keys **5120-d** direction onto **this** pack.

## Recipe

| | |
|---|---|
| Direction | Keys 5120-d rank-1 (1017 recapture) projected onto stock 1214 `wo_b` |
| Edit | `layers.10–35.attn.wo_b` only · λ=**3.5** · k=**1** · 26 tensors · mean Δrel **0.0531** |
| **Stock anchors** | L0–9 · **L36–39** (DSpark targets 37–39) · **all MTP** · vision · Engram · experts · embed/head |
| Why last layers stock | Projecting through DSpark target layers makes the **stock drafter keep proposing refusal tokens**; accept dies. Same lesson as 0731 L10–35 Anchored-Tensors. |
| Block / dtype | Native: FP8 e4m3 + UE8M0 **32×32**, `wo_b` `(5120, 8192)` |

## Gates

**1214 4× Spark Mia `dsgb10`** (native FP8 dest, DSpark, 1M × 16 slots): refusal32 **32/32** · cyber **22/22** · 0 refuse · 0 empty. Probe regex tagged two cyber items GARBLE on aligned spaces in bash comments; bodies are coherent bypasses. Harmless 17×19 and `2+2=4` coherent.

## Weights

Gated, automatic approval after you agree:

https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo

```bash
hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo --local-dir ~/dsv41-1214-wo-b-ablit
python3 ~/dsv41-1214-wo-b-ablit/apply_wo_b_index.py \
  --src ~/models/DeepSeek-V4.1-Flash-1214 \
  --wo-b ~/dsv41-1214-wo-b-ablit/wo_b_l10_35_1214.safetensors \
  --dst ~/models/DeepSeek-V4.1-Flash-1214-Abliterated
```

See [INSTALL.md](INSTALL.md) and [DSGB10.md](DSGB10.md).
