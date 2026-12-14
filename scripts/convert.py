"""Convert GPT-2 small (Hugging Face safetensors, fp32) into browser shards.

All tensors are rounded to float16 and laid end to end in one logical blob, which is cut into
fixed-size parts (GitHub rejects files over 100 MB). model/manifest.json records each tensor's
name, shape and element offset in the blob, plus the part files. Layout is unchanged from the
checkpoint: Conv1D weights are [in, out] (y = x @ W + b); the token embedding [vocab, d] doubles
as the output head (GPT-2 ties them).
"""
import json, os, sys
import numpy as np
from safetensors.numpy import load_file

SRC = sys.argv[1] if len(sys.argv) > 1 else ".cache/gpt2"
OUT = sys.argv[2] if len(sys.argv) > 2 else "model"
PART = 40 * 1024 * 1024  # bytes per part file

t = load_file(os.path.join(SRC, "model.safetensors"))
cfg = json.load(open(os.path.join(SRC, "config.json")))
names = ["wte.weight", "wpe.weight"]
for i in range(cfg["n_layer"]):
    p = f"h.{i}."
    names += [p + n for n in ["ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias",
                               "attn.c_proj.weight", "attn.c_proj.bias", "ln_2.weight", "ln_2.bias",
                               "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"]]
names += ["ln_f.weight", "ln_f.bias"]
key = lambda n: n if n in t else "transformer." + n
missing = [n for n in names if key(n) not in t]
assert not missing, missing

tensors, chunks, offset = [], [], 0
for n in names:
    a = t[key(n)].astype(np.float16)
    tensors.append({"name": n, "shape": list(a.shape), "offset": offset, "size": int(a.size)})
    chunks.append(a.ravel())
    offset += a.size
blob = np.concatenate(chunks).tobytes()

os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):
    if f.startswith("weights-") and f.endswith(".bin"):
        os.remove(os.path.join(OUT, f))
parts = []
for i in range(0, len(blob), PART):
    fn = f"weights-{i // PART:02d}.bin"
    open(os.path.join(OUT, fn), "wb").write(blob[i:i + PART])
    parts.append({"file": fn, "bytes": len(blob[i:i + PART])})

config = {k: cfg[k] for k in ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "layer_norm_epsilon"]}
json.dump({"model": "openai-community/gpt2", "dtype": "float16", "config": config,
           "elements": offset, "parts": parts, "tensors": tensors}, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
print(f"{len(tensors)} tensors, {offset:,} values, {len(blob)/1e6:.1f} MB in {len(parts)} parts")
