#!/usr/bin/env python3
"""Write the server configs of the unified-expert-pool runs (docs/plans/unified-expert-pool-plan.md).

  python tools/pool/mk-configs.py --model FILE.gguf [--base-bin build/pool/bin-base] [--new-bin build/pool/bin-new] [--out build/pool/cfg]

Every config starts from the baseline of T-POOL-00: --hybrid-moe --lm-prefill -np 1 -fitt 16000 with q8_0 KV and a 262000-token context, LLAMA_LM_LOG=1.
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--base-bin", default="build/pool/bin-base")
ap.add_argument("--new-bin", default="build/pool/bin-new")
ap.add_argument("--out", default="build/pool/cfg")
a = ap.parse_args()

root = os.getcwd().replace("\\", "/")


def exe(d):
    return (d if os.path.isabs(d) else root + "/" + d).replace("\\", "/") + "/llama-server.exe"


COMMON = ["--model", a.model.replace("\\", "/"), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "-c", "262000", "-np", "1",
          "--hybrid-moe", "--lm-prefill", "-fitt", "16000"]
FROZEN = ["--hybrid-moe-frozen", "--hybrid-moe-slots", "16"]
POOL = ["--hybrid-moe-pool"]
REUSE = {"LLAMA_LM_REUSE_RESIDENT": "1"}
INPLACE = {"LLAMA_LM_POOL_INPLACE": "1"}

arms = {
    # name: (binary, extra args, extra env)
    "base":                (a.base_bin, [], {}),
    "base-frozen":         (a.base_bin, FROZEN, {}),
    "off":                 (a.new_bin, [], {}),
    "off-frozen":          (a.new_bin, FROZEN, {}),
    "reuse":               (a.new_bin, [], REUSE),
    "reuse-frozen":        (a.new_bin, FROZEN, REUSE),
    "reuse-slack":         (a.new_bin, [], dict(REUSE, LLAMA_HYBRID_SLACK_MIB="0")),
    "reuse-frozen-corrupt": (a.new_bin, FROZEN, dict(REUSE, LLAMA_LM_REUSE_CORRUPT="1")),
    "pool":                (a.new_bin, POOL, {}),
    "pool-frozen":         (a.new_bin, POOL + FROZEN, {}),
    "pool-frozen-corrupt": (a.new_bin, POOL + FROZEN, {"LLAMA_LM_REUSE_CORRUPT": "1"}),
    "pool-inplace":        (a.new_bin, POOL, INPLACE),
    "pool-frozen-inplace": (a.new_bin, POOL + FROZEN, INPLACE),
    "pool-frozen-inplace-corrupt": (a.new_bin, POOL + FROZEN, dict(INPLACE, LLAMA_LM_REUSE_CORRUPT="1")),
    "base-soak":           (a.base_bin, [], {"LLAMA_HYBRID_FREE_WATCH_MS": "50"}),
    "pool-soak":           (a.new_bin, POOL, {"LLAMA_HYBRID_FREE_WATCH_MS": "50"}),
    "base-mt":             (a.base_bin, ["--lm-prefill-prearm", "auto"], {}),
    "pool-mt":             (a.new_bin, POOL + ["--lm-prefill-prearm", "auto"], {}),
    "reuse-frozen-banklog": (a.new_bin, FROZEN, dict(REUSE, LLAMA_LM_REUSE_LOG="1")),
    "pool-banklog":        (a.new_bin, POOL, {"LLAMA_LM_REUSE_LOG": "1"}),
    "pool-verify":         (a.new_bin, POOL, {"LLAMA_MOE_HYBRID_RESIZE_VERIFY": "1", "LLAMA_HYBRID_SLACK_MIB": "0", "LLAMA_HYBRID_REGROW_STRESS": "3"}),
}

os.makedirs(a.out, exist_ok=True)
for name, (d, extra, env) in arms.items():
    cfg = {"exe": exe(d), "args": COMMON + extra, "env": dict({"LLAMA_LM_LOG": "1"}, **env)}
    with open(os.path.join(a.out, "cfg-%s.json" % name), "w") as f:
        json.dump(cfg, f, indent=1)
print("wrote %d configs to %s" % (len(arms), a.out))
