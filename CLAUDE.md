# CLAUDE.md

Working notes for coding agents in this repository. `AGENTS.md` is the engineering contract for every contributor, on any
tool. The development process is `docs/ML_DEVELOPMENT_PROCESS.md` and the stage rules are `docs/SSL_STAGES.md`; read both before
changing data, models or checkpoints.

## Foundation models: self-supervised only

FFM is the foundation layer. It exists to produce **reusable checkpoints**. Every model trained here (any encoder, adapter or
stage) learns from the market data itself and nothing else. Read `docs/SSL_STAGES.md` before adding or changing a training stage.

- **One rule: train self-supervised.** Every training target, grouping and loss weight is computed from the market data itself.
- **Allowed objectives:**
  - masked or block reconstruction;
  - forecasting a series' own future (prices, volume or any other raw channel: the target is the data itself);
  - consistency and contrastive objectives whose positives are augmentations of the same window;
  - contrastive or auxiliary objectives whose groups are **states computed by a causal statistic of the window itself**, with
    every threshold fitted on the training period only. The efficiency (choppy against efficient) and range-dynamics
    (compression, stable, expansion) stages are the reference examples.
- **Not allowed, in training or in checkpoint selection:** anything that comes from trading. No entries, exits, stops or
  targets; no trade outcome or profit; no strategy setup, rule or hand-marked label; no picking a checkpoint by how a strategy
  performs on it.
- **New inputs** (for example order flow) enter as raw channels in a new versioned optional stream, with matched controls
  (shuffled and price-derived stand-ins) and no engineered indicators.
- **Trade-specific work lives downstream.** Heads, probes that fit labels, entry rules, strategy models trained on top of a
  checkpoint, and strategy evaluation belong in the strategy repositories that read FFM's frozen embeddings. The Probe Atlas is an
  evaluation of a frozen checkpoint; it never trains one.
- **New stages follow the existing templates.** Do not invent a new training layout; start from the nearest existing stage
  (`docs/SSL_STAGES.md` lists them and the steps they share).
- **Replacing a checkpoint** is justified only by a general gap that any downstream model would benefit from (a missing raw
  input, a missing time scale). The old checkpoint is kept; the new one gets its own adapter name, contract and output folder.
- A change that adds a trading-derived objective here is not done, whatever else it improves.
