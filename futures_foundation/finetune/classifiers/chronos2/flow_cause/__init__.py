"""NQ order-flow cause -> price-action effect SSL (``chronos2_flow_cause``).

Self-supervised only (``CLAUDE.md``): every training target, input, loss weight
and selection criterion comes from the market data itself — masked price of the
hidden window, the same or later price and flow windows, and the frozen Mask
price embedding. No hand-defined state (absorption, exhaustion, imbalance,
quadrant, setup) enters training, checkpoint selection or the pass rule; the
evaluation grids live in :mod:`.report`, which training and selection code
never imports (``tests/test_chronos2_flow_cause_no_labels.py``).

Modules (torch-free unless noted):

* :mod:`.contract`   frozen stage contracts and their identity
* :mod:`.store`      format-5 flow store reader, session masks, identity
* :mod:`.touch`      L1 touch sizes per minute from the raw parquet
* :mod:`.features`   per-day raw channels, price-sorted ladders, feature cache
* :mod:`.folds`      walk-forward folds, purge, validation tail
* :mod:`.normalize`  per-fold fitted transforms (refit every fold)
* :mod:`.dataset`    decision rows, targets, arm-specific inputs (PROXY, SHUF)
* :mod:`.price_cache` frozen ``de8dc18e`` REG cache (torch)
* :mod:`.model`      flow encoder F with a new LoRA adapter, heads (torch)
* :mod:`.lin`        linear quantile regression baseline (torch, CPU)
* :mod:`.train`      seeded, resumable training of one arm (torch)
* :mod:`.stats`      pinball, day-block bootstrap, power, Holm
* :mod:`.decision`   predeclared pass rules (stage A and C)
* :mod:`.checks`     collapse checks, CKA, retention
* :mod:`.temporal`   stage C history rows, inputs and fold metrics
* :mod:`.temporal_model` stage C model family (torch)
* :mod:`.stage_a`, :mod:`.stage_c` orchestrator hooks
* :mod:`.report_temporal` stage C evaluation-only reports
* :mod:`.contrastive` stage B infrastructure (design pending; refuses to run)
* :mod:`.report`     evaluation-only grids and effect -> cause tools
"""
SCHEMA = "ffm_chronos2_flow_cause_v1"
