#!/usr/bin/env python3
"""Hardlink a 1214 dest and remap L10-35 attn.wo_b to a Keys sidecar.

Does not rewrite 7.4 GiB shards. Extra unique bytes ~= sidecar (~1.1 GiB).
Never writes --src.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from safetensors import safe_open

LAYERS = range(10, 36)
SIDECAR_NAME = "wo_b_l10_35_1214.safetensors"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--wo-b", type=Path, default=None)
    args = ap.parse_args()
    if args.src.resolve() == args.dst.resolve():
        raise SystemExit("refuse to write stock in place")
    if args.wo_b is None:
        args.wo_b = Path(__file__).resolve().parent / SIDECAR_NAME

    wanted = []
    with safe_open(str(args.wo_b), framework="pt") as f:
        keys = set(f.keys())
        sample = f.get_tensor("layers.20.attn.wo_b.weight")
    for lid in LAYERS:
        for suf in (".weight", ".scale"):
            n = f"layers.{lid}.attn.wo_b{suf}"
            if n not in keys:
                raise SystemExit(f"sidecar missing {n}")
            wanted.append(n)

    idx = json.loads((args.src / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    stock_path = args.src / wm["layers.20.attn.wo_b.weight"]
    with safe_open(str(stock_path), framework="pt") as f:
        stock = f.get_tensor("layers.20.attn.wo_b.weight")
    print(
        f"sanity layers.20.attn.wo_b.weight stock {tuple(stock.shape)} {stock.dtype} "
        f"sidecar {tuple(sample.shape)} {sample.dtype}"
    )
    if tuple(stock.shape) != tuple(sample.shape) or stock.dtype != sample.dtype:
        raise SystemExit("shape/dtype mismatch — refuse to remap")

    args.dst.mkdir(parents=True, exist_ok=True)
    for p in args.src.iterdir():
        dest = args.dst / p.name
        if p.name == "model.safetensors.index.json":
            continue
        if dest.exists() or dest.is_symlink():
            continue
        if p.is_dir():
            shutil.copytree(p, dest, dirs_exist_ok=True)
        elif p.name.startswith("model-") and p.name.endswith(".safetensors"):
            os.link(p, dest)
        else:
            shutil.copy2(p, dest)

    sidecar_dst = args.dst / SIDECAR_NAME
    if sidecar_dst.exists() or sidecar_dst.is_symlink():
        sidecar_dst.unlink()
    shutil.copy2(args.wo_b, sidecar_dst)

    for n in wanted:
        wm[n] = SIDECAR_NAME
    (args.dst / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")
    meta = {
        "method": "index-remap-keys-l10-35-wo_b-1214",
        "source_stock": str(args.src),
        "sidecar": str(args.wo_b),
        "n_remapped": len(wanted),
        "layers": "10-35",
        "note": "weight_map points L10-35 attn.wo_b at the sidecar. All shards hardlinked stock.",
    }
    (args.dst / "ABLIT_META.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("DONE", args.dst, "remapped", len(wanted), "sidecar", sidecar_dst)


if __name__ == "__main__":
    main()
