"""Reference outputs from Hugging Face transformers, for checking the JavaScript engine.

Runs GPT-2 small twice: with the weights rounded to float16 exactly as the browser receives them
("half", what spectromodel should reproduce to float32 precision) and with the original float32
weights ("full", to show how much the rounding itself moves the predictions).
"""
import json, sys
import numpy as np, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

SRC = ".cache/gpt2"
OUT = "tests/reference"
PROMPTS = {
    "fox": "The quick brown fox",
    "sky": "The sky is blue because",
    "france": "The capital of France is",
    "code": "def fibonacci(n):\n    if n <",
}
TOKENIZER_CASES = [
    "Hello world", "  leading spaces", "trailing   ", "It's they're we've I'm you'll he'd",
    "Numbers: 12345 and 3.14159", "naïve café — “quotes” 😀 日本語", "tabs\tand\nnewlines\n\n",
    "Rayleigh scattering", "<|endoftext|>", "ALLCAPS lowercase MiXeD", "a" * 50,
]

tok = GPT2TokenizerFast.from_pretrained(SRC)
torch.set_grad_enabled(False)
models = {}
full = GPT2LMHeadModel.from_pretrained(SRC, attn_implementation="eager").eval()
half = GPT2LMHeadModel.from_pretrained(SRC, attn_implementation="eager").eval()
for p in half.parameters():
    p.copy_(p.to(torch.float16).to(torch.float32))
models = {"half": half, "full": full}

ref = {"tokenizer": [{"text": t, "ids": tok.encode(t)} for t in TOKENIZER_CASES], "prompts": {}}
for name, text in PROMPTS.items():
    ids = tok.encode(text)
    entry = {"text": text, "ids": ids}
    for kind, m in models.items():
        o = m(torch.tensor([ids]), output_hidden_states=True, output_attentions=True)
        logits = o.logits[0, -1].numpy().astype(np.float32)
        logits.tofile(f"{OUT}/{name}-{kind}.bin")
        top = np.argsort(-logits)[:10]
        probs = torch.softmax(o.logits[0, -1], -1).numpy()
        hs = [h[0, -1].numpy() for h in o.hidden_states]  # 0 = embeddings, i = after layer i (last has ln_f)
        entry[kind] = {
            "top": [{"id": int(i), "logit": float(logits[i]), "p": float(probs[i])} for i in top],
            "resid": [{"first": [float(v) for v in h[:6]], "norm": float(np.linalg.norm(h))} for h in hs],
            "att_l0_h0": [float(v) for v in o.attentions[0][0, 0, -1, : len(ids)].numpy()],
            "att_l11_h5": [float(v) for v in o.attentions[11][0, 5, -1, : len(ids)].numpy()],
        }
    # greedy continuation of 8 tokens on the half model
    g = half.generate(torch.tensor([ids]), max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
    entry["greedy8"] = g[0, len(ids):].tolist()
    ref["prompts"][name] = entry
    print(name, repr(text), "->", repr(tok.decode(entry["greedy8"])), "| top:", repr(tok.decode([entry["half"]["top"][0]["id"]])))
json.dump(ref, open(f"{OUT}/reference.json", "w"), indent=1)
