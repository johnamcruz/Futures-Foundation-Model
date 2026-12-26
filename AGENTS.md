# AGENTS.md

Instructions for every coding agent and assistant working in this repository, whichever tool or model it runs on. People
should read this too. `CLAUDE.md` carries the same working notes; `docs/SSL_STAGES.md` is the full reference.

## What this repository is for

FFM builds **reusable foundation checkpoints**. Anything specific to a trading strategy is built downstream, in the strategy
repositories, on top of a checkpoint from here.

## The one rule: train self-supervised

Every training target, grouping and loss weight is computed from the market data itself.

**Allowed**

- Masked or block reconstruction.
- Forecasting a series' own future (prices, volume or any other raw channel).
- Consistency and contrastive objectives whose positives are augmentations of the same window.
- Contrastive or auxiliary objectives whose groups are states computed by a causal statistic of the window itself, with every
  threshold fitted on the training period only. The efficiency and range-dynamics stages are the reference examples.

**Not allowed, in training or in checkpoint selection**

- Entries, exits, stops, targets, trade outcomes or profit.
- A strategy's setups or rules, or hand-marked labels.
- Choosing a checkpoint, an epoch or a setting by how a strategy performs.

A quick test: could the target be computed by someone who has the bars and raw streams but has never heard of any strategy?
If yes, it is self-supervised here. If it needs to know what a trade did, it belongs downstream.

## Before you add or change a training stage

1. Read `docs/SSL_STAGES.md`: the existing stages, the steps every stage follows, and the checklist.
2. Start from the nearest existing stage. Do not invent a new training layout.
3. New inputs enter as raw channels in their own versioned stream, with matched controls (the input shuffled, and a
   price-derived stand-in).
4. Fit normalisers and thresholds on the fold's training window only.
5. Promote a stage on the quality of its own embeddings against its parent, never on a downstream result.
6. Have someone who did not write the stage try to break the design before any long run.

## Replacing a checkpoint

Only for a general gap that any downstream model would benefit from (a missing raw input, a missing time scale). Show the gap
with a small downstream experiment first. Keep the old checkpoint; give the new one its own adapter name, contract and
output folder.

## What stays out of this repository

Labels, heads and probes that fit labels, strategy models, entry rules, strategy results, market data, caches, checkpoints
and run folders.
