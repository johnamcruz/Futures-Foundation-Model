"""Backward extension of the NQ order-flow corpus (2020-12 -> 2021-04) for the flow-cause pipeline.

Kept outside ``finetune/classifiers/chronos2/flow_cause`` on purpose: the flow-cause runner hashes every
``*.py`` there into its run code identity, so a module added there would invalidate running run ids.

- :mod:`.bars`: 1-minute OHLCV bars from L1 trade prints in the ``NQ_1min.csv`` convention, the
  back-adjustment and the bar-by-bar comparison against the CSV.

All paths (parquet root, CSV) are arguments; nothing here names a machine path.
"""
