# spectromodel

Type a prompt and step through **GPT-2** as it predicts the next word, running entirely in your
browser. Nothing is sent to a server, and nothing is installed.

![Stepping through GPT-2: the token "fox" at layer 9's GELU step, before and after.](docs/phase2.png)

## Status

**Phases 1 and 2 are done.**

- **Phase 1, the engine:** GPT-2 small runs in the browser. The page splits your text into tokens,
  predicts the next token, and continues the text.
- **Phase 2, stepping:** every token is run once with a full trace, so you can step through all 136
  stages it passes through, and back again: the embedding, 12 layers × 11 operations, the final norm,
  the scores and the pick. Step by **operation**, **layer** or **token**, or press Play. Each stage
  explains itself in plain language and shows its numbers. Vectors appear as colour grids; hover over
  a cell for its value. Attention appears as a head × token grid, the end shows the probabilities, and
  inside the prompt the model's guess is compared with the real next token. Stepping past the end picks
  a new token (the top choice, or a sample at your temperature) and runs it.

Keys: ← → step · Shift+← → by layer · Space play · Home/End.

Next:

3. Richer 2D views: the prediction forming layer by layer (the "logit lens"), a residual-stream
   overview across all layers and tokens, and a number inspector that follows one coordinate.
4. A 3D scene of the same data.
5. A guided tour and a glossary.

## How it works

- **Model:** [GPT-2 small](https://huggingface.co/openai-community/gpt2), with 124 million weights,
  12 layers, 12 attention heads and a 768-wide residual stream. `scripts/convert.py` rounds its weights
  to float16 and cuts them into six files under `model/` (249 MB in total).
- **Stages:** `src/stages.js` defines the 136 stages per token, the plain-language explanation for each,
  and how stepping moves between them. `src/view.js` draws the grids and bars, and `src/app.js` runs
  the page.
- **Engine:** `src/gpt2.js` is the whole forward pass, written out step by step in plain JavaScript:
  embeddings, layer norm, attention with a key/value cache, the GELU feed-forward layer, and the output
  head. It can return every intermediate vector. The arithmetic is float32. It runs in a Web Worker
  (`src/worker.js`) and stores the downloaded weights in the browser's Cache Storage.
- **Tokenizer:** `src/tokenizer.js` is GPT-2's byte-level BPE, using the original `vocab.json` and
  `merges.txt`.

## Is it right?

`tests/reference.py` runs the official Hugging Face `transformers` implementation on the same
float16-rounded weights. `npm test` checks the JavaScript engine against it on four prompts. The checks
cover tokenization, the residual stream after every layer, attention weights, all 50,257 next-token
scores, and an 8-token greedy continuation.

| Prompt | Largest difference in any next-token score |
| --- | ---: |
| The quick brown fox | 6.1e-5 |
| The sky is blue because | 9.2e-5 |
| The capital of France is | 6.9e-5 |
| `def fibonacci(n):` … | 9.9e-5 |

Rounding the weights to float16 moves next-token probabilities by at most 0.16 percentage points,
compared with the original float32 weights, and leaves the top choice unchanged on all four prompts.

Speed is about 0.1 s per token in Node and roughly 0.4–0.6 s per token in Chrome.

## Run it locally

```sh
node scripts/serve.mjs          # http://127.0.0.1:4180/
npm test                         # needs tests/reference/reference.json (checked in)
```

To rebuild the weights or the reference, use Python 3 with `torch`, `transformers`, `safetensors` and
`huggingface_hub`. Download `openai-community/gpt2` into `.cache/gpt2`, then run
`python scripts/convert.py` and `python tests/reference.py`.

## Credits

GPT-2 is by OpenAI, released under a [modified MIT license](model/LICENSE-GPT2.txt). Inspired by
Sasha Saw's [Neural Atlas](https://github.com/sashasaw/qwen-atlas) and Brendan Bycroft's
[LLM Visualization](https://bbycroft.net/llm).
