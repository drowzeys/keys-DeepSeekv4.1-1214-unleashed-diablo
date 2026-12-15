#!/usr/bin/env python3
"""Hardlink a 1214 dest and remap L10-35 attn.wo_b to a Keys sidecar.

Reads safetensors JSON headers only (no torch / no float8 numpy).
Never writes --src.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from pathlib import Path

LAYERS = range(10, 36)
SIDECAR_NAME = "wo_b_l10_35_1214.safetensors"


def st_header(path: Path) -> dict:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr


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

    side = st_header(args.wo_b)
    keys = set(side)
    wanted = []
    for lid in LAYERS:
        for suf in (".weight", ".scale"):
            n = f"layers.{lid}.attn.wo_b{suf}"
            if n not in keys:
                raise SystemExit(f"sidecar missing {n}")
            wanted.append(n)

    idx = json.loads((args.src / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    stock_path = args.src / wm["layers.20.attn.wo_b.weight"]
    stock = st_header(stock_path)["layers.20.attn.wo_b.weight"]
    sample = side["layers.20.attn.wo_b.weight"]
    print(
        f"sanity layers.20.attn.wo_b.weight stock {stock.get('shape')} {stock.get('dtype')} "
        f"sidecar {sample.get('shape')} {sample.get('dtype')}",
        flush=True,
    )
    if stock.get("shape") != sample.get("shape") or stock.get("dtype") != sample.get("dtype"):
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
    print("DONE", args.dst, "remapped", len(wanted), "sidecar", sidecar_dst, flush=True)


if __name__ == "__main__":
    main()
