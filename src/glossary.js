// The glossary: plain-language definitions, several with a diagram, in a side drawer.
import { DIAGRAMS } from "./diagrams.js";

export const TERMS = [
  { id: "token", term: "Token", diagram: "tokens", text: "A piece of text the model reads and writes: often a whole word with its leading space (“ France”), sometimes part of a word or a punctuation mark. GPT-2 knows 50,257 of them." },
  { id: "token-id", term: "Token ID", text: "A token's number in the vocabulary, e.g. “ France” is 4881. The model only ever sees these numbers, never letters." },
  { id: "tokenizer", term: "Tokenizer (BPE)", text: "The rules that split text into tokens. GPT-2 uses byte-pair encoding: it starts from single bytes and repeatedly merges the most common pairs it learned from training text." },
  { id: "embedding", term: "Embedding", diagram: "embedding", text: "A learned list of 768 numbers for each token, looked up by its ID. A second table adds a vector for the position in the text. Their sum is where the residual stream begins." },
  { id: "residual-stream", term: "Residual stream", diagram: "stream", text: "The token's 768-number running total. Every layer reads it and adds an update to it rather than replacing it, so information from early layers is still there at the end." },
  { id: "layer", term: "Layer (transformer block)", diagram: "layer", text: "One round of processing. Each of GPT-2's 12 layers has two halves: attention (tokens exchange information) and a feed-forward network (each token is processed on its own). Each half adds its result to the residual stream." },
  { id: "layer-norm", term: "Layer norm", text: "Rescales the 768 numbers to average 0 and spread 1, then applies a learned gain and offset. It keeps values in a steady range before attention, before the feed-forward network, and at the very end." },
  { id: "attention", term: "Attention", diagram: "attention", text: "The step where a token gathers information from earlier tokens. It compares its query with every earlier token's key, turns the scores into weights with a softmax, and takes the weighted mix of their values. Tokens can look back but never ahead." },
  { id: "qkv", term: "Query, key, value", text: "Three vectors made from each token. The query asks “what am I looking for?”, the key says “what do I contain?”, and the value is what gets passed along when a query matches a key." },
  { id: "head", term: "Attention head", diagram: "heads", text: "One of 12 independent attention mechanisms in each layer, each working in its own 64-number slice. Different heads learn to look for different things, e.g. the previous word or the subject of the sentence." },
  { id: "attention-sink", term: "Attention sink", text: "GPT-2 heads with nothing useful to look at park their attention on the first token. That's why so many heads show “The” with high weight." },
  { id: "softmax", term: "Softmax", diagram: "softmax", text: "Turns a list of scores into probabilities that are all positive and add up to 1. Bigger scores get exponentially more of the share." },
  { id: "ffn", term: "Feed-forward network (MLP)", diagram: "ffn", text: "The second half of each layer: it expands the token's 768 numbers to 3,072, passes them through GELU, and contracts them back to a 768-number update. It works on each token separately; much of what the model “knows” is thought to live here." },
  { id: "gelu", term: "GELU", text: "The bend in the feed-forward network: it keeps positive values and pushes negative ones toward zero, so only patterns that are clearly present pass on. Without a bend, two matrices in a row would collapse into one." },
  { id: "logit", term: "Logit (score)", text: "The raw score for one vocabulary token at the end: the dot product of the final residual stream with that token's embedding. There is one for each of the 50,257 tokens; softmax turns them into probabilities." },
  { id: "logit-lens", term: "Logit lens", diagram: "lens", text: "A way to peek inside: take the residual stream after any layer and read it through the final norm and output scores as if it were the last layer. It shows the answer forming layer by layer." },
  { id: "temperature", term: "Temperature", text: "A dial applied before softmax: below 1 it sharpens the probabilities toward the top choice, above 1 it flattens them so unlikely tokens get picked more often." },
  { id: "greedy", term: "Greedy vs. sampling", diagram: "loop", text: "Greedy decoding always takes the top token. Sampling draws at random using the probabilities, so the same prompt can continue differently each time. Either way, the chosen token is appended and the model runs again." },
  { id: "kv-cache", term: "KV cache", text: "Keys and values of earlier tokens are kept, so adding one token only needs one new pass instead of recomputing the whole text. spectromodel steps exactly this way." },
  { id: "context", term: "Context window", text: "How many tokens the model can see at once: 1,024 for GPT-2." },
  { id: "parameters", term: "Parameters (weights)", text: "The learned numbers inside the model: 124 million for GPT-2 small, in its embedding tables, attention and feed-forward matrices, and norms. They're fixed after training; only the activations change from prompt to prompt." },
  { id: "activation", term: "Activation", text: "Any number computed while the model runs on your text: the vectors shown in the grids. Unlike weights, they change with every prompt." },
];

let drawer = null;

export function openGlossary(focusId) {
  if (!drawer) {
    drawer = document.createElement("aside");
    drawer.className = "glossary";
    drawer.innerHTML = `
      <div class="g-head"><h2>Glossary</h2><button class="g-close" title="Close">✕</button></div>
      <input class="g-search" type="search" placeholder="Search terms…" aria-label="Search the glossary">
      <div class="g-list"></div>`;
    document.body.append(drawer);
    drawer.querySelector(".g-close").onclick = closeGlossary;
    const list = drawer.querySelector(".g-list");
    for (const x of TERMS) {
      const d = document.createElement("section");
      d.className = "g-term";
      d.id = `g-${x.id}`;
      d.innerHTML = `<h3>${x.term}</h3><p>${x.text}</p>${x.diagram ? DIAGRAMS[x.diagram]() : ""}`;
      list.append(d);
    }
    drawer.querySelector(".g-search").oninput = (e) => {
      const q = e.target.value.trim().toLowerCase();
      for (const sec of list.children) sec.classList.toggle("hidden", q && !sec.textContent.toLowerCase().includes(q));
    };
  }
  drawer.classList.add("open");
  if (focusId) {
    const el = drawer.querySelector(`#g-${focusId}`);
    if (el) {
      el.scrollIntoView({ block: "start" });
      el.classList.add("flash");
      setTimeout(() => el.classList.remove("flash"), 1600);
    }
  }
}

// Esc closes the glossary first, before it reaches the page's own Esc (going up a 3D level).
window.addEventListener(
  "keydown",
  (e) => {
    if (e.key === "Escape" && drawer?.classList.contains("open")) {
      closeGlossary();
      e.stopImmediatePropagation();
      e.preventDefault();
    }
  },
  true,
);

export function closeGlossary() {
  drawer?.classList.remove("open");
}

/** Make any [data-term] link inside root open the glossary at that term. */
export function wireTerms(root) {
  root.querySelectorAll("[data-term]").forEach((a) => {
    a.onclick = (e) => {
      e.preventDefault();
      openGlossary(a.dataset.term);
    };
  });
}
