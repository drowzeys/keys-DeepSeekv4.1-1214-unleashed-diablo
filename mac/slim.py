"""Write slim copies of safetensors shards without the Engram embed tables (already in the packed row shards).

    python3 -I slim.py SRC_DIR OUT_DIR   # OUT_DIR gets slim model-000NN files + an index without .engram.embed. entries
Only shards that hold .engram.embed. tensors are rewritten; every other tensor's bytes are copied unchanged.
"""
import json, os, struct, sys, hashlib

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
wm = idx["weight_map"]
files = sorted({f for k, f in wm.items() if ".engram.embed." in k})
for f in files:
    p = os.path.join(src, f)
    with open(p, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
        base = 8 + n
        keep = {k: v for k, v in hdr.items() if k != "__metadata__" and ".engram.embed." not in k}
        new, off = {}, 0
        if "__metadata__" in hdr:
            new["__metadata__"] = hdr["__metadata__"]
        for k in sorted(keep, key=lambda k: keep[k]["data_offsets"][0]):
            a, b = keep[k]["data_offsets"]
            new[k] = dict(keep[k], data_offsets=[off, off + (b - a)])
            off += b - a
        hb = json.dumps(new, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        tmp = os.path.join(out, f + ".tmp")
        with open(tmp, "wb") as o:
            o.write(struct.pack("<Q", len(hb)) + hb)
            for k in sorted(keep, key=lambda k: keep[k]["data_offsets"][0]):
                a, b = keep[k]["data_offsets"]
                fh.seek(base + a)
                data = fh.read(b - a)
                assert len(data) == b - a
                o.write(data)
        os.replace(tmp, os.path.join(out, f))
        print(f, "kept", sorted(keep), "bytes", os.path.getsize(os.path.join(out, f)))
idx["weight_map"] = {k: f for k, f in wm.items() if ".engram.embed." not in k}
dropped = len(wm) - len(idx["weight_map"])
idx.setdefault("metadata", {})["note"] = "Engram embed tables removed; served from TensorFold packed row shards (tf-dsv41-engram-pack)"
json.dump(idx, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=2)
print("index: dropped", dropped, "entries")
