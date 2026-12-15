# keys-DeepSeekv4.1-1214-unleashed-diablo

**Instructions only.** This is not a checkpoint, not a fork of Mia’s 4× kit, and not DeepSeek’s weights.

- **4× DGX Spark:** serve with **[MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)** (`dsgb10`), then splice the Keys sidecar into a **copy** of DeepSeek’s 1214 pack (or Mia’s `rank{N}.dsw` files).
- **Mac Studio (Apple Silicon, 512 GB):** serve with **[Ash Hart / TensorFold](https://github.com/ashhart/TensorFold)** DSV41 Metal (`tensorfold-dsv41`, 1.4.2+), then `./mac/oneshot.sh`. Details: **[mac/MAC.md](mac/MAC.md)**.

<p>
  <a href="https://github.com/sponsors/MiaAI-Lab"><img src="https://img.shields.io/badge/Sponsor%20Mia's%20AI%20Lab-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor Mia's AI Lab on GitHub" height="28"></a>
  <a href="https://x.com/MiaAI_lab"><img src="https://img.shields.io/badge/Follow%20Mia%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28"></a>
  <a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214"><img src="https://img.shields.io/badge/DeepSeek--V4.1--Flash--1214-ffcc00?style=for-the-badge" alt="DeepSeek-V4.1-Flash-1214" height="28"></a>
</p>

## Big thanks

This overlay stands on other people’s work. Please star and sponsor them.

- **DeepSeek** — [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT). Model weights, architecture, DSpark drafter, Engram, vision, reference inference, and chat encoding. 1214 is their December 2026 Flash update.
- **Mia's AI Lab ([`@MiaAI-Lab`](https://github.com/MiaAI-Lab), [@MiaAI_lab](https://x.com/MiaAI_lab))** — [`DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks). The 4× DGX Spark `dsgb10` recipe the Spark overlay was gated on (`start.sh`, `stop.sh`, rank conversion, 1M × 16 slots, vision sidecar). Please [sponsor Mia](https://github.com/sponsors/MiaAI-Lab).
- **Ash Hart / TensorFold** — [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (Apache-2.0). Native Metal DSV41 engine on Mac Studio (`tensorfold-dsv41`, `TF_EXPERIMENTAL=deepseek`). The Mac oneshot was gated on TensorFold **1.4.2**.

The engine under Mia’s recipe is **Andy Shu** ([`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)) plus **Pico / Patrick Moorhead** ([`pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)). Full list: **[CREDITS.md](CREDITS.md)** · **[NOTICE](NOTICE)**.

---

| | |
|---|---|
| Runtime | Spark: Mia’s [`DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) (`dsgb10`). Mac: [TensorFold](https://github.com/ashhart/TensorFold) `tensorfold-dsv41` 1.4.2+ Metal |
| Stock pack | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) rev `8108c1f4` (native FP8 / MXFP4, MIT) |
| Overlay | [`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) — **`wo_b_l10_35_1214.safetensors`** (~1.1 GB, **gated, automatic approval**) |
| Edit | `layers.10–35.attn.wo_b` only · λ=3.5 · k=1 · mean Δrel 0.0531 |
| Untouched | L0–9 · L36–39 (DSpark 37–39) · all MTP · vision · Engram · all experts · embed/head |
| Do **not** use | 1017 `wo_b_l10_35_1017.safetensors` · Blackfrost `DERISKED=1` · writing stock `.dsw` in place |

Measured on Mia’s 4× recipe (thinking off): **refusal 32/32** and **cyber 22/22** bypass, 0 refuse / 0 empty. Harmless: Hello · Paris · 17×19 · `2+2=4`. Two cyber replies were tagged GARBLE by a space-pad regex; bodies are coherent bypasses.

---

## Apply, then use Mia’s kit

```bash
# 1) Mia runtime (unchanged) — this is the serve stack
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks
cd DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks
# follow their README: scripts/local.sh, ./start.sh once on stock 1214

# 2) Keys overlay (gated HF, automatic approval after the form)
hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo \
  --local-dir ~/dsv41-1214-wo-b-ablit
```

**A — safetensors index remap** (SGLang / vLLM / loaders that honor `model.safetensors.index.json`):

```bash
python3 apply_wo_b_index.py \
  --src ~/models/DeepSeek-V4.1-Flash-1214 \
  --wo-b ~/dsv41-1214-wo-b-ablit/wo_b_l10_35_1214.safetensors \
  --dst ~/models/DeepSeek-V4.1-Flash-1214-Abliterated
```

**B — Mia `dsgb10` rank files** (what we gated): copy stock `rank{N}.dsw` into a **new** `WEIGHTS_SUBDIR`, then patch. Never write `ds41f-1214/` in place. Details: **[DSGB10.md](DSGB10.md)**.

```bash
g++ -O2 -march=native -o crc32c_stdin crc32c_stdin.cpp
cp -a ~/dsgb10/weights/ds41f-1214/rank0.dsw \
      ~/dsgb10/weights/ds41f-1214-ablit/rank0.dsw
python3 patch_dsw_wob.py \
  --dsw ~/dsgb10/weights/ds41f-1214-ablit/rank0.dsw \
  --sidecar ~/dsv41-1214-wo-b-ablit/wo_b_l10_35_1214.safetensors \
  --rank 0 --crc ./crc32c_stdin
```

Then in Mia’s `scripts/local.sh`: `WEIGHTS_SUBDIR=ds41f-1214-ablit` and `./start.sh`. Rollback: `WEIGHTS_SUBDIR=ds41f-1214`.

GPU util **≤ 0.85**. Full steps: **[INSTALL.md](INSTALL.md)** · recipe **[ABLIT.md](ABLIT.md)**.

**C — Mac Studio TensorFold Metal (512 GB)** — one-shot in this repo:

```bash
git clone https://github.com/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo
cd keys-DeepSeekv4.1-1214-unleashed-diablo
# TensorFold 1.4.2+ tensorfold-dsv41 on PATH, or: export BIN=$HOME/dsv41-tf/bin
./mac/oneshot.sh --download-stock --pack --no-serve   # first time (~476 GiB + Engram pack)
./mac/oneshot.sh                                       # overlay dest + serve :8090
```

Gated 2026-12-14 on a 512 GB M5 Ultra: refusal32 **32/32**, cyber **22/22** (thinking off). Engram stays stock. Details: **[mac/MAC.md](mac/MAC.md)**.

---

## License

MIT for the overlay scripts in this repo. Model weights are DeepSeek’s MIT. Mia’s 4× recipe and the `dsgb10` engine are their own MIT trees — clone those from Mia, Andy Shu, and Pico; do not treat this overlay as a substitute.

The Hugging Face overlay is **gated with automatic approval**. You are responsible for your inputs: **[RESPONSIBLE_USE.md](RESPONSIBLE_USE.md)**.
