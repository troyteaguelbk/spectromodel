# spectromodel

Type a prompt and step through **GPT-2** as it predicts the next word, running entirely in your
browser. Nothing is sent to a server, and nothing is installed.

![Stepping through GPT-2: the token "fox" at layer 9's GELU step, before and after.](docs/phase2.png)

## Status

**All five phases are done.**

- **Phase 1, the engine:** GPT-2 small runs in the browser. The page splits your text into tokens,
  predicts the next token, and continues the text.
- **Phase 2, stepping:** every token is run once with a full trace, so you can step through all 136
  stages it passes through, and back again: the embedding, 12 layers × 11 operations, the final norm,
  the scores and the pick. Step by **operation**, **layer** or **token**, or press Play. Each stage
  explains itself in plain language and shows its numbers. Vectors appear as colour grids; hover over
  a cell for its value. Attention appears as a head × token grid, the end shows the probabilities, and
  inside the prompt the model's guess is compared with the real next token. Stepping past the end picks
  a new token (the top choice, or a sample at your temperature) and runs it.
- **Phase 3, three views of the whole run:**
  - **Prediction by layer (logit lens):** reads the residual stream after every layer as if it were the
    last, so you can watch the answer form. A chart follows the final answer, and the real next token
    when it differs, through the layers. Click any guess in the table to track it as well.
  - **All layers at a glance:** the size of every attention and feed-forward update, for every token
    and layer, in one grid. Click a cell to jump there.
  - **Follow one number:** pick any of the 768 residual-stream coordinates (or click one in a grid) and
    chart it from the embedding to the last layer, for this token and faintly for the others. The
    coordinates with the largest values are offered as shortcuts; GPT-2 has a few unusually large ones.
- **Phase 4, 3D, in [three.js](https://threejs.org), with two modes:**
  - **Model** (the default): one token flows left to right. It fans from the input into the embedding
    sheet, through 12 layer sheets and the output head, and out as the predicted token, with glowing
    fibres between the sheets. Each sheet is the token's 768 numbers at that point. Particles run along
    the fibres into the step you're on, and a gold frame marks it.
    - **Click a layer to open it.** Its 11 operations spread out side by side: stream in, norm, Q·K·V
      (12 heads), attention over the earlier tokens, mix, project, add, norm, the 3,072-wide expansion,
      GELU, contraction, add. The two residual connections arc over the top. The other layers slide
      aside and stay clickable.
    - **Click Attention to split it into its 12 heads.** Each head shows where it looks (one cell per
      earlier token, labelled with its favourite token and weight) and the 64 numbers it passes on.
      Fibres run from Q·K·V into every head and from every head into Mix.
    - **Going back up:** a trail at the top left (Whole model › Layer N › Attention · 12 heads) shows
      where you are; click any part of it. **↑ Up** or **Esc** goes up one level, and so does zooming
      well out.
    - Stepping by *Operation* opens layers automatically. Hovering names what's under the pointer.
  - **Board:** every token at once. Rows are tokens and columns are blocks; each tile is the residual
    stream after that block. It has attention arches between tokens, the current step's vector on a
    standing panel, and the top predictions as bars.
  - Drag to orbit, scroll to zoom, right-drag to pan. Three.js loads only when the 3D view is shown.

![Model view: "fox" flowing through the embedding, 12 layers and the output head to "es 13.0%".](docs/phase4-model.png)

![Layer 6 opened: its operations side by side, with the residual connections arcing over the top.](docs/phase4-layer-open.png)

![Layer 10's attention split into its 12 heads for "The capital of France is", with the navigation trail at the top left.](docs/phase4-heads.png)

![Prediction by layer for "The capital of France is": "Paris" peaks at layer 10, then "the" wins at layer 12.](docs/phase3-lens.png)

- **Phase 5, guided tour and glossary:**
  - **Take the tour** (top right; first-time visitors are offered it) has 13 short steps that carry one
    example, “The capital of France is”, through the whole model. It covers tokens, the embedding, the
    residual stream, a layer's two halves, attention and the attention sink, the 12 heads, the
    feed-forward network, the answer forming layer by layer (“ Paris” peaks at layer 10), scores to
    probabilities, and generation. Each step moves the app to the right place, outlines it in gold,
    and pairs the explanation with a small diagram. It ends with a one-picture recap, a three-question
    self-check, an honesty note and a method note. It's built on the lantern teaching approach:
    scaffolding, one worked example, and a diagram for every idea.
  - **Glossary** (top right, or any dotted-underlined word in the tour) has 22 terms in plain language,
    10 of them with diagrams. It's searchable; Esc closes it.

![The tour at "Twelve heads, twelve questions": layer 10's attention split into heads, with the tour card.](docs/phase5-tour.png)

Keys: ← → step · Shift+← → by layer · Space play · Home/End.

## How it works

- **Model:** [GPT-2 small](https://huggingface.co/openai-community/gpt2), with 124 million weights,
  12 layers, 12 attention heads and a 768-wide residual stream. `scripts/convert.py` rounds its weights
  to float16 and cuts them into six files under `model/` (249 MB in total).
- **Stages:** `src/stages.js` defines the 136 stages per token, the plain-language explanation for each,
  and how stepping moves between them. `src/view.js` draws the grids and bars, `src/views3.js` draws
  the three whole-run views, and `src/app.js` runs the page. The logit lens runs in the worker
  (`GPT2.lensRead`) and is cached per token.
- **Engine:** `src/gpt2.js` is the whole forward pass, written out step by step in plain JavaScript:
  embeddings, layer norm, attention with a key/value cache, the GELU feed-forward layer, and the output
  head. It can return every intermediate vector. The arithmetic is float32. It runs in a Web Worker
  (`src/worker.js`) and stores the downloaded weights in the browser's Cache Storage.
- **Tour and glossary:** `src/tour.js` (steps and spotlight), `src/glossary.js` (terms and drawer), and
  `src/diagrams.js` (the small inline-SVG diagrams both use).
- **3D:** `src/scene3d.js` holds the scene and the board mode, `src/scene3d-model.js` the model view
  and its opening layers, and `src/three-util.js` shared helpers. All of them draw from the same traces. Three.js 0.187 is vendored, unmodified,
  in `src/vendor/three/` (MIT) and loaded through an import map, so there is no build step.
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

GPT-2 is by OpenAI, released under a [modified MIT license](model/LICENSE-GPT2.txt). 3D rendering by
[three.js](https://threejs.org) (MIT, `src/vendor/three/LICENSE`). Inspired by
Sasha Saw's [Neural Atlas](https://github.com/sashasaw/qwen-atlas) and Brendan Bycroft's
[LLM Visualization](https://bbycroft.net/llm).
