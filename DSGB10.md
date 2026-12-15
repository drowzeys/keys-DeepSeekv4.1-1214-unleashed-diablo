# Mia dsgb10 — patch 1214 rank `.dsw` files

The 4× GB10 native engine (`dsgb10`) serves per-rank `.dsw` files, not the 48 safetensor shards. `dsw_convert` uses `O_DIRECT` and needs the full checkpoint on ext4. Faster path: **copy** stock `rank{N}.dsw` into a new subdir, then patch L10–35 `attn.wo_b` from this sidecar.

Never write `~/dsgb10/weights/ds41f-1214/` in place.

## Layout

| Tensor | Per-rank slice | Layout |
|---|---|---|
| `layers.{10–35}.attn.wo_b.weight` | F8_E4M3 `5120×2048` (cols of 8192) | L1 tiled |
| `layers.{10–35}.attn.wo_b.scale` | F8_E8M0 `160×64` (cols of 256) | natural |

`patch_dsw_wob.py` column-slices the sidecar, L1-tiles weights, writes the unpadded bytes, updates per-tensor CRC32C and `header.toc_crc32c`.

## Apply

```bash
# on a GB10 (aarch64) node
g++ -O2 -march=native -o crc32c_stdin crc32c_stdin.cpp

# copy stock rank file FIRST
mkdir -p ~/dsgb10/weights/ds41f-1214-ablit
cp -a ~/dsgb10/weights/ds41f-1214/rank0.dsw \
      ~/dsgb10/weights/ds41f-1214-ablit/rank0.dsw

python3 patch_dsw_wob.py \
  --dsw ~/dsgb10/weights/ds41f-1214-ablit/rank0.dsw \
  --sidecar wo_b_l10_35_1214.safetensors \
  --rank 0 --world 4 \
  --crc ./crc32c_stdin

~/dsgb10/bin/dsw_load ~/dsgb10/weights/ds41f-1214-ablit/rank0.dsw --verify-crc --rank 0
```

Repeat for ranks 1–3 (`--rank N` on that rank's copy). Reuse stock Engram (`cp -an` or hardlink). Copy `rank{N}.manifest` from the stock weights dir so `start.sh` `weights_ready` passes (sizes match).

Pin the recipe:

```
WEIGHTS_SUBDIR=ds41f-1214-ablit
```

Rollback: `WEIGHTS_SUBDIR=ds41f-1214`.

`dsw_verify` against **stock** shards will fail after the patch (edited tensors). Use `dsw_load --verify-crc` on the ablit file.
