# Self-supervised stages: the rule and the template

This page is for anyone adding or changing a training stage in this repository. It records decisions that were otherwise
explained again each time. The engineering process every experiment follows is
[`ML_DEVELOPMENT_PROCESS.md`](ML_DEVELOPMENT_PROCESS.md); this page covers what a stage may learn from and how a stage is laid out.

## What this repository is for

- This repository builds **reusable foundation checkpoints**.
- Anything specific to a trading strategy is built **downstream**, in the strategy repositories, on top of a frozen or
  fine-tuned checkpoint from here.

| Belongs here | Belongs downstream |
|---|---|
| Encoders, adapters and stages trained self-supervised | Models trained on top of a checkpoint for a strategy |
| Raw input streams and their controls | Entry rules, stops, targets, sizing, execution |
| Evaluation of a frozen checkpoint (Probe Atlas, retention, stage gates) | Labels of any kind, probes that fit them, strategy results |

## The rule: self-supervised only

Every training target, grouping and loss weight is computed from the market data itself.

**Allowed**

- Masked or block reconstruction.
- Forecasting a series' own future. This covers prices, volume and any other raw channel.
- Consistency and contrastive objectives whose positives are augmentations of the same window.
- Contrastive or auxiliary objectives whose groups are states computed by a causal statistic of the window itself. Thresholds
  are fitted on the training period only. Direction is ignored unless the stage's contract says otherwise.

**Not allowed, in training or in checkpoint selection**

- Entries, exits, stops, targets, trade outcomes or profit.
- A strategy's setups or rules, or hand-marked labels.
- Choosing a checkpoint, an epoch or a setting by how a strategy performs.

A useful test: could the target be computed by someone who has the bars and raw streams but has never heard of any strategy?
If yes, it is self-supervised here. If it needs to know what a trade did, it belongs downstream.

## The existing stages

Start from the nearest one. Do not invent a new layout.

| Stage | Script (`scripts/chronos/`) | What it teaches |
|---|---|---|
| Masked reconstruction | `chronos2_ssl_pretrain.py` | Fill in hidden bars |
| Volume structure | `chronos2_ssl_volume_structure.py` | Masked volume and price, plus participation, concentration, displacement and order in time |
| Efficiency contrastive | `chronos2_ssl_contrastive.py` | Choppy windows against efficient ones; direction ignored |
| Range-dynamics contrastive | `chronos2_ssl_volatility_contrastive.py` | Compression, stable, expansion |
| Forecast direction | `chronos2_ssl_forecast_direction.py` | The series' own next bars |
| Flow cause | `chronos2_ssl_flow_cause.py` | Order flow to price over a hidden span, and price back to flow |

Shared library code is in `futures_foundation/finetune/classifiers/chronos2/` (`ssl_stages.py`, `ssl_masks.py`,
`multivariate.py`, and `flow_cause/`).

## The template every stage follows

1. **Contract first.** Write the stage's frozen contract (inputs, objective, folds, gates) before training. Options are
   checked fail-closed.
2. **Preflight.** Authenticate the data streams and count examples per period and per state.
3. **Authenticate the parent.** Name the checkpoint the stage builds on and verify it and its report. A parent that stopped at
   its epoch limit is not verified.
4. **Fit on training data only.** Normalisers, bucket edges and any state thresholds come from the fit window of the fold.
   Purge the days between fit and test.
5. **Train.** Use the stage's objective with the existing guards: class-balanced sampling for state objectives, augmentations
   for contrastive positives, distinct records in a batch.
6. **Discard temporary heads.** Projection and objective heads are thrown away. The product is the adapter and the input layers.
7. **Promote on native quality only.** A stage passes when the model's own embeddings beat the parent's by the contract's margin,
   pass the no-collapse check and keep what the parent could do (retention). Never promote on a downstream result.
8. **Leave a record.** Run identity, resumable state and `report.json`, with the reasons a run passed or failed.

## Checklist for a new or changed stage

- [ ] The target can be computed from the data alone (see the test above).
- [ ] Thresholds and normalisers are fitted on the fold's training window only.
- [ ] New inputs are raw channels in their own versioned stream and cache module. Editing a shared feature module changes
      cache identities and rebuilds caches that take hours.
- [ ] Matched controls exist: the new input shuffled, and a price-derived stand-in. The stage must beat both.
- [ ] The task cannot be solved by a trivial summary of the inputs. Measure a simple baseline first and state its score.
- [ ] State objectives are balanced against easy shortcuts, at least time of day and neighbouring windows.
- [ ] Settings from an earlier sweep are reused only when the stage has the same shape (base model, adapter, sequence length,
      loss scales). Check them on the small inner fold; run a new sweep if that check fails.
- [ ] A reviewer who did not write the stage has tried to break the design before any long run.
- [ ] Nothing in the change names a strategy, a setup or a trade result. `tests/test_chronos2_flow_cause_no_labels.py`
      enforces this for the flow-cause training modules.

## Replacing a checkpoint

- Replace only for a **general gap**: something any downstream model would benefit from, such as a raw input the checkpoint
  never saw or a time scale it never covered.
- First show the gap is real with a small downstream experiment on top of the existing checkpoint. If adding the missing
  information beside the checkpoint does not help, a rebuild will not either.
- Keep the old checkpoint. Give the new one its own adapter name, contract version and output folder.
- The new checkpoint passes the same gates as the old one, on days it never saw, before anything depends on it.
