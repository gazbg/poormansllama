#!/usr/bin/env python3
"""DeepSeek-V4 disk probe, step 1: where the routed-expert bytes sit in a split GGUF.

Host-only, dependency-free.  Reads the header of every split of a GGUF set and
prints, for the routed-expert banks (ffn_{gate,up,down}_exps):

  * the model facts that size an expert (n_expert, n_expert_used, block_count),
  * per bank: split file, absolute file offset, bytes, ggml type, bytes/expert,
  * whether gate/up/down of one layer are adjacent in the file (one read per
    expert is only possible if they are; otherwise 3 reads per expert),
  * totals: routed-expert bytes vs everything else.

Output: a JSON file (--out) that disk_read_bench.py and route_replay.py read.
"""
import argparse
import glob
import json
import os
import re
import struct
import sys

GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17),
}

# gguf value types
(U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64) = range(13)
SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
          F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d"}


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("short read")
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, t, keep):
        if t in SCALAR:
            fmt = SCALAR[t]
            v = struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]
            return v
        if t == STR:
            s = self.string()
            return s if keep else None
        if t == ARR:
            et = self.u32()
            n = self.u64()
            if et in SCALAR:
                sz = struct.calcsize(SCALAR[et])
                raw = self.take(sz * n)
                if keep and n <= 4096:
                    return list(struct.unpack("<%d%s" % (n, SCALAR[et][1:]), raw))
                return "[%d x scalar]" % n
            for _ in range(n):
                self.value(et, False)
            return "[%d x other]" % n
        raise ValueError("bad gguf value type %d" % t)


def parse(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        r = Reader(f)
        if r.take(4) != b"GGUF":
            raise ValueError("%s: not a GGUF" % path)
        ver = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        kv = {}
        for _ in range(n_kv):
            k = r.string()
            t = r.u32()
            kv[k] = r.value(t, True)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            ty = r.u32()
            off = r.u64()
            tensors.append({"name": name, "dims": dims, "type": ty, "off": off})
        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["off"])
    for j, i in enumerate(order):
        end = tensors[order[j + 1]]["off"] if j + 1 < len(order) else size - data_start
        tensors[i]["bytes"] = end - tensors[i]["off"]
        tensors[i]["abs"] = data_start + tensors[i]["off"]
    return {"path": path, "size": size, "ver": ver, "kv": kv, "tensors": tensors, "data_start": data_start}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first_split", help="path of any split, e.g. ...-00001-of-00004.gguf")
    ap.add_argument("--out", default=None, help="write the extent table as JSON")
    ap.add_argument("--n-expert", type=int, default=None,
                    help="expert count when the metadata shard is absent (partial download); V4.1 Flash = 384")
    a = ap.parse_args()

    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", a.first_split)
    files = sorted(glob.glob(m.group(1) + "-*-of-" + m.group(3) + ".gguf")) if m else [a.first_split]
    parts = [parse(p) for p in files]

    kv = {}
    for p in parts:
        for k, v in p["kv"].items():
            kv.setdefault(k, v)
    arch = kv.get("general.architecture")
    get = lambda s, d=None: kv.get("%s.%s" % (arch, s), d)
    facts = {
        "arch": arch, "name": kv.get("general.name"),
        "n_layer": get("block_count"), "n_embd": get("embedding_length"),
        "n_expert": get("expert_count"), "n_expert_used": get("expert_used_count"),
        "n_ff_exp": get("expert_feed_forward_length"), "n_shared": get("expert_shared_count"),
        "hash_layers": get("hash_layer_count"), "gating": get("expert_gating_func"),
    }
    print("model facts:", json.dumps(facts))

    pat = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
    banks = {}
    other_bytes = 0
    exp_bytes = 0
    total = 0
    for pi, p in enumerate(parts):
        for t in p["tensors"]:
            total += t["bytes"]
            mm = pat.match(t["name"])
            if not mm:
                other_bytes += t["bytes"]
                continue
            il, kind = int(mm.group(1)), mm.group(2)
            exp_bytes += t["bytes"]
            tn, bs, bb = GGML_TYPES.get(t["type"], ("T%d" % t["type"], 0, 0))
            banks.setdefault(il, {})[kind] = {
                "file": os.path.basename(p["path"]), "split": pi, "abs": t["abs"], "bytes": t["bytes"],
                "type": tn, "dims": t["dims"],
            }

    n_exp = facts["n_expert"] or a.n_expert
    if not n_exp:
        sys.exit("no expert_count in the metadata (partial download?); pass --n-expert")
    if facts["n_expert"] is None:
        print("NOTE: metadata shard absent; using --n-expert %d, the model facts above are unknown" % n_exp)
        facts["n_expert"] = n_exp
    layers = sorted(banks)
    print("moe layers with expert banks: %d (first %s, last %s)" % (len(layers), layers[:1], layers[-1:]))
    per_expert = {}
    types = {}
    adj = 0
    adj_total = 0
    for il in layers:
        b = banks[il]
        if set(b) != {"gate", "up", "down"}:
            print("layer %d: incomplete bank set %s" % (il, sorted(b)))
            continue
        pe = sum(b[k]["bytes"] for k in b) // n_exp
        per_expert[il] = pe
        types.setdefault(tuple(b[k]["type"] for k in ("gate", "up", "down")), []).append(il)
        # adjacency: sort the three banks by offset within the same file
        same = len({b[k]["file"] for k in b}) == 1
        spans = sorted((b[k]["abs"], b[k]["abs"] + b[k]["bytes"]) for k in b)
        gaps = [spans[i + 1][0] - spans[i][1] for i in range(2)]
        adj_total += 1
        if same and all(0 <= g < 4096 for g in gaps):
            adj += 1
    pe_vals = sorted(set(per_expert.values()))
    print("bytes per expert (gate+up+down): %s" % ", ".join("%.2f MB" % (v / 1e6) for v in pe_vals))
    print("quant types (gate,up,down) -> layers:")
    for k, v in types.items():
        print("   %s : %d layers (%s..%s)" % (k, len(v), v[0], v[-1]))
    print("banks with gate/up/down adjacent in one file: %d of %d" % (adj, adj_total))
    print("routed-expert bytes %.2f GB (%.1f GiB), everything else %.2f GB, total %.2f GB"
          % (exp_bytes / 1e9, exp_bytes / 2**30, other_bytes / 1e9, total / 1e9))
    sample = layers[len(layers) // 2]
    print("layer %d bank spans:" % sample)
    for k in ("gate", "up", "down"):
        b = banks[sample][k]
        print("   %-5s %s abs %d  %.1f MB  %s" % (k, b["file"], b["abs"], b["bytes"] / 1e6, b["type"]))
    big = sorted(((t["bytes"], t["name"], pi) for pi, p in enumerate(parts) for t in p["tensors"]
                  if not pat.match(t["name"])), reverse=True)[:8]
    print("largest non-expert tensors:")
    for b, n, _ in big:
        print("   %10.1f MB  %s" % (b / 1e6, n))

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({"facts": facts, "files": [p["path"] for p in parts],
                   "banks": {str(il): banks[il] for il in layers}}, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
