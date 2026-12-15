# Credits

This overlay is a thin Keys layer (L10–35 `attn.wo_b`) on other people’s work. Please credit them first.

## DeepSeek

**DeepSeek** authored **DeepSeek-V4.1-Flash-1214** ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT): the 552B MoE + Engram checkpoint, DSpark drafter, vision encoder, reference inference (`inference/`), chat encoding (`encoding.py`), and the 1214 training update (parallel tool calls, computer use). Without that pack there is nothing to overlay.

Related: DeepSeek-V4.1-Flash and DeepSeek-V4.1-Flash-1017, same license.

## Mia's AI Lab

**Mia's AI Lab** ([`@MiaAI-Lab`](https://github.com/MiaAI-Lab), [@MiaAI_lab](https://x.com/MiaAI_lab)) authored the 4× DGX Spark recipe this overlay was measured on:

- Recipe: [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) (`start.sh`, `start-switchless.sh`, `stop.sh`, `status.sh`, `scripts/`, rank conversion, 1M × 16 slots, vision sidecar).
- [Sponsor Mia on GitHub](https://github.com/sponsors/MiaAI-Lab).
- sparkDash: [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) (Apache-2.0).
- Mia also contributed PRs to `pico-dgx-ds4` (#4, #5, #6: thinking options, 100-image requests, video input) and the 2× Spark 1214 kit [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks).

This repository is **not** a fork of Mia’s kit. Clone hers for the runtime.

## Engine under Mia’s recipe (please credit them too)

Copied from Mia’s [`CREDITS.md`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/blob/main/CREDITS.md) so authorship is not dropped:

- **Andy Shu ([`@blaesus`](https://github.com/blaesus)) — [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) (MIT):** C++/CUDA GB10 engine, FP8/FP4 kernels, ConnectX-7 ring, Engram store, DSpark integration, `service.sh`, `dsfront`.
- **Pico / Patrick Moorhead ([`@Picom-code`](https://github.com/Picom-code)) — [`pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (MIT):** multi-user fork, 1M context, 16-slot scheduler, stack4/stack5, Gumbel-max coupled drafting.

Community PRs listed in Mia’s CREDITS: `@ajclark`, `@grisetio`, `@SvangenStudios`, `@meanaverage`, `@piresbruno`, `@mfellner`, `@cawilliamson`, `@cryptobandit-builds`. Validation suite: Eduardo Florencio, Alexbob0, Mia's AI Lab.

## Ash Hart / TensorFold (Mac)

**Ash Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), Apache-2.0) authored the native Metal DSV41 engine the Mac oneshot uses: `tensorfold-dsv41`, `TF_EXPERIMENTAL=deepseek`, packed Engram (`tf-dsv41-engram-pack`). Gated on TensorFold **1.4.2** on a 512 GB M5 Ultra. Homebrew tap `ashhart/tensorfold/tensorfold`.

## NVIDIA

DGX Spark / GB10, CUDA 13, ConnectX-7. Apple Silicon Macs use Metal, not CUDA.

## Keys layer (this repo)

L10–35 `attn.wo_b` projection (λ=3.5, k=1, 5120-d), sidecar `wo_b_l10_35_1214.safetensors`, `apply_wo_b_index.py` / `apply_wo_b_graft.py` / `patch_dsw_wob.py`. Same family as the 0731 / September V4.1-Flash / 1017 Keys overlays. Not Blackfrost `DERISKED=1`.
