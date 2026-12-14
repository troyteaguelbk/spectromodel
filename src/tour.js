// The guided tour: 13 short steps that build understanding one layer at a time, all on one
// worked example, "The capital of France is". Each step moves the app to the right place,
// spotlights it, and pairs the explanation with a diagram.

import { DIAGRAMS } from "./diagrams.js";
import { wireTerms } from "./glossary.js";

const EXAMPLE = "The capital of France is";
const term = (id, label) => `<a href="#" data-term="${id}">${label}</a>`;

/** @typedef {{ runPrompt(t:string):Promise<void>, jump(t:number,s:number):Promise<void>, setBy(v:string):void, setView(v:string):Promise<void>, show3d():Promise<void>, level3d(layer:number|null, split?:boolean):void, track(t:number,id:number):void, facts():object, layerStart(l:number):number, attnStage(l:number):number, pick:number, encode(s:string):number[] }} TourApi */

const STEPS = [
  {
    title: "How to read this tour",
    spot: null,
    diagram: "pipeline",
    body: () => `
      <p>GPT-2 does one thing: given some text, it scores every possible next token. Everything else is how it gets there.</p>
      <p>These 13 steps build that up one idea at a time, all on one example: <b>“${EXAMPLE}”</b>. At each step the page moves to the right place and a <span class="gold">gold outline</span> shows where to look. Each idea comes with a small diagram like the one below.</p>
      <p class="muted">You can click around at any time; Next picks up where the tour left off. Words in <a href="#" data-term="token">this colour</a> open the glossary.</p>`,
  },
  {
    title: "The job: guess the next token",
    spot: ".stage",
    setup: async (api) => {
      await api.runPrompt(EXAMPLE);
      await api.show3d();
      api.level3d(null);
      await api.jump(4, api.pick);
    },
    body: (f) => `
      <p>Here GPT-2 has read “${EXAMPLE}” and produced a probability for each of its 50,257 tokens. The top five:</p>
      <ol class="mini">${f.top.map((x) => `<li><code>${x.w}</code> ${x.p}</li>`).join("")}</ol>
      <p>Its top guess is <code>${f.top[0].w}</code>, not “Paris”. That's honest GPT-2 small: “the capital of France is <i>the</i> city of…” is a common way such sentences go. Watch where “Paris” shows up as we go deeper.</p>`,
  },
  {
    title: "Text becomes tokens",
    spot: ".stepper",
    diagram: "tokens",
    body: () => `
      <p>First the text is cut into ${term("token", "tokens")}. Common words are one token each, and the space in front belongs to the token (shown as ·). Each token is just an ID number, which is all the model sees.</p>
      <p>Below the tokens is the <b>track</b>: Embed, layers L1–L12, Output. Every token passes through all of them, in order.</p>`,
  },
  {
    title: "Each token becomes 768 numbers",
    spot: ".stage",
    diagram: "embedding",
    setup: async (api) => {
      api.setBy("layer");
      await api.jump(4, 0);
    },
    body: () => `
      <p>We follow the last token, “ is”. Its ID selects one row of the ${term("embedding", "embedding table")}: 768 learned numbers. A second table adds where it sits (position 5). Their sum starts the ${term("residual-stream", "residual stream")}.</p>
      <p>In the grids, cyan means positive, violet negative and dark near zero. Hover a cell to read its value.</p>`,
  },
  {
    title: "Twelve layers add to one stream",
    spot: ".three-card",
    diagram: "stream",
    setup: async (api) => {
      await api.show3d();
      api.level3d(null);
      await api.jump(4, api.layerStart(5));
    },
    body: () => `
      <p>In 3D you're looking at the whole model for this one token: it enters on the left, passes through the embedding and 12 ${term("layer", "layers")}, and leaves on the right as the prediction. Each sheet is the token's 768 numbers at that point.</p>
      <p>The key idea: a layer doesn't replace the stream, it <b>adds</b> an update to it. The stream carries everything forward, and each layer adds a little.</p>`,
  },
  {
    title: "Inside a layer: two halves",
    spot: ".three-card",
    diagram: "layer",
    setup: async (api) => {
      api.setBy("op");
      await api.jump(4, api.layerStart(0));
      api.level3d(0);
    },
    body: () => `
      <p>Layer 1 is now open in 3D. Every layer has the same two halves:</p>
      <ul class="mini"><li><b>Attention</b>: tokens share information with each other.</li><li><b>Feed-forward</b>: each token is processed on its own.</li></ul>
      <p>Each half starts with a ${term("layer-norm", "layer norm")} and ends by adding its result to the stream. The two teal arcs over the top are those additions, the residual connections.</p>
      <p class="muted">The trail at the top left of the 3D view shows where you are. Click “Whole model”, press ↑ Up or Esc, or zoom out to go back.</p>`,
  },
  {
    title: "Attention: looking back",
    spot: ".stage",
    diagram: "attention",
    setup: async (api) => {
      api.setBy("op");
      await api.jump(4, api.attnStage(0));
    },
    body: () => `
      <p>${term("attention", "Attention")} is the only step where tokens exchange information. “ is” makes a ${term("qkv", "query")}, every token so far offers a key, and the matches become weights that add to 100%. Each row in the grid is one of 12 heads.</p>
      <p>Notice how much weight lands on “The”. That's GPT-2's ${term("attention-sink", "attention sink")}: a head with nothing to find parks its attention on the first token.</p>`,
  },
  {
    title: "Twelve heads, twelve questions",
    spot: ".three-card",
    diagram: "heads",
    setup: async (api) => {
      api.setBy("op");
      await api.jump(4, api.attnStage(9));
      api.level3d(9, true);
    },
    body: (f) => `
      <p>Layer 10's attention is now split into its 12 ${term("head", "heads")} in 3D. Each panel shows where that head looks (top strip, one cell per word) and the 64 numbers it passes on (bottom).</p>
      <p>${f.heads10.length ? `Unlike early layers, here ${f.heads10.length === 1 ? "head" : "heads"} ${f.heads10.map((h) => `${h.head} (→${h.word} ${h.p})`).join(", ")} ${f.heads10.length === 1 ? "looks" : "look"} past “The” at the actual content.` : "Look for heads that look past “The” at the actual words."} This is where “France” starts to matter.</p>`,
  },
  {
    title: "Feed-forward: each token on its own",
    spot: ".stage",
    diagram: "ffn",
    setup: async (api) => {
      api.setBy("op");
      await api.jump(4, api.layerStart(9) + 8);
      api.level3d(9, false);
    },
    body: () => `
      <p>The second half of the layer, the ${term("ffn", "feed-forward network")}, works on “ is” alone. It expands the 768 numbers to 3,072 patterns, then ${term("gelu", "GELU")} switches off most of them. Compare the two grids: the right one is mostly dark. The survivors are contracted back into a 768-number update.</p>
      <p>Much of what the model “knows” is thought to be stored in these weights.</p>`,
  },
  {
    title: "Watch the answer form",
    spot: ".views",
    diagram: "lens",
    setup: async (api) => {
      const paris = api.encode(" Paris")[0];
      api.track(4, paris);
      api.setBy("layer");
      await api.jump(4, api.pick);
      api.level3d(null);
      await api.setView("lens");
    },
    body: () => `
      <p>The ${term("logit-lens", "logit lens")} reads the stream after each layer as if it were the last. For “ is”:</p>
      <ul class="mini"><li>Layers 1–9 mostly guess “ now” (“the capital of France is now…”).</li><li>At layer 10, “ France” and “ Paris” jump to the top; the gold line is “ Paris”.</li><li>Layers 11–12 settle on “ the”.</li></ul>
      <p>The model clearly “thinks of” Paris along the way, then the final layers prefer a more generic continuation.</p>`,
  },
  {
    title: "From scores to a choice",
    spot: ".stage",
    diagram: "softmax",
    setup: async (api) => {
      await api.jump(4, api.pick);
    },
    body: () => `
      <p>At the end, the stream is compared with every token's embedding, giving 50,257 ${term("logit", "scores")}. A ${term("softmax", "softmax")} turns them into probabilities.</p>
      <p>Try the <b>Temperature</b> slider at the top: below 1 sharpens toward the top choice, above 1 flattens. It only matters when <b>Next token</b> is set to <i>Sample</i>.</p>`,
  },
  {
    title: "Your turn: keep it going",
    spot: ".controls",
    diagram: "loop",
    setup: async (api) => {
      api.setBy("token");
    },
    body: () => `
      <p>Press <b>▶</b> (or →) with <b>Step by: Token</b>. The model picks a token, appends it, and runs the whole pipeline again for it. That's all text generation is (see ${term("greedy", "greedy vs. sampling")}).</p>
      <p>New tokens appear in gold. Switch <b>Next token</b> to <i>Sample</i> and the same prompt can go somewhere different each time.</p>`,
  },
  {
    title: "The whole thing in one picture",
    spot: null,
    diagram: "pipeline",
    body: () => `
      <p>Tokens → embedding → 12 × (attention, then feed-forward, each adding to the residual stream) → scores → softmax → a choice, appended and run again.</p>
      <p><b>More to explore:</b> <i>All layers at a glance</i> and <i>Follow one number</i> (tabs at the bottom), the 3D <i>Board</i> mode (every token at once), and the ${term("token", "glossary")}.</p>
      <details class="quiz"><summary>Check yourself (3 questions)</summary>
        <ol>
          <li>Can a token's attention look at tokens after it? <span class="ans">No: attention only looks back, which is what lets the model write left to right.</span></li>
          <li>Does a layer replace the residual stream? <span class="ans">No: it adds an update. Earlier information is still in the stream at the end.</span></li>
          <li>Where did “ Paris” peak for this prompt? <span class="ans">Around layer 10, before the last layers preferred “ the”.</span></li>
        </ol>
      </details>
      <p class="muted small"><b>Honesty note:</b> all numbers are GPT-2 small's real computations, run in your browser. Two simplifications: colours are scaled per vector so patterns show, and the glowing fibres in 3D are illustrative, not individual weights. The small diagrams in this tour are schematic.</p>
      <p class="muted small"><b>How this tour teaches:</b> layers built one at a time (scaffolding), one example carried throughout (worked example), and a diagram with every idea (dual coding).</p>`,
  },
];

export class Tour {
  /** @param {TourApi} api */
  constructor(api) {
    this.api = api;
    this.i = 0;
    this.card = null;
    this.spotted = null;
  }

  async start(at = 0) {
    if (!this.card) this.build();
    this.card.classList.remove("hidden");
    await this.show(at);
  }

  build() {
    const c = document.createElement("aside");
    c.className = "tour hidden";
    c.innerHTML = `
      <div class="t-top"><span class="t-count"></span><button class="t-x" title="Close the tour">✕</button></div>
      <h3 class="t-title"></h3>
      <div class="t-diag"></div>
      <div class="t-body"></div>
      <div class="t-dots"></div>
      <div class="t-nav"><button class="t-back">← Back</button><button class="t-next primary">Next →</button></div>`;
    document.body.append(c);
    c.querySelector(".t-x").onclick = () => this.end();
    c.querySelector(".t-back").onclick = () => this.show(this.i - 1);
    c.querySelector(".t-next").onclick = () => (this.i === STEPS.length - 1 ? this.end() : this.show(this.i + 1));
    this.card = c;
  }

  async show(i) {
    if (i < 0 || i >= STEPS.length || this.busy) return;
    this.busy = true;
    this.i = i;
    const step = STEPS[i];
    const c = this.card;
    c.querySelector(".t-count").textContent = `Tour · ${i + 1} of ${STEPS.length}`;
    c.querySelector(".t-title").textContent = step.title;
    c.querySelector(".t-body").innerHTML = `<p class="muted">Setting up…</p>`;
    c.querySelector(".t-diag").innerHTML = "";
    c.querySelector(".t-back").disabled = i === 0;
    c.querySelector(".t-next").textContent = i === STEPS.length - 1 ? "Finish" : "Next →";
    c.querySelector(".t-dots").innerHTML = STEPS.map((_, k) => `<i class="${k === i ? "on" : k < i ? "done" : ""}"></i>`).join("");
    try {
      // Every step after the welcome needs the example loaded.
      if (i > 0 && !this.api.hasExample(EXAMPLE)) await this.api.runPrompt(EXAMPLE);
      if (step.setup) await step.setup(this.api);
      const f = this.api.facts();
      c.querySelector(".t-body").innerHTML = step.body(f);
      c.querySelector(".t-diag").innerHTML = step.diagram ? DIAGRAMS[step.diagram]() : "";
      wireTerms(c);
      this.spot(step.spot);
    } finally {
      this.busy = false;
    }
    localStorage.setItem("spectromodel.toured", "1");
  }

  spot(sel) {
    this.spotted?.classList.remove("tour-spot");
    this.spotted = sel ? document.querySelector(sel) : null;
    if (this.spotted) {
      this.spotted.classList.add("tour-spot");
      this.spotted.scrollIntoView({ behavior: "smooth", block: "center" });
    } else window.scrollTo({ top: 0, behavior: "smooth" });
  }

  end() {
    this.spotted?.classList.remove("tour-spot");
    this.spotted = null;
    this.card?.classList.add("hidden");
  }
}
