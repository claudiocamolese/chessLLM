"""Post-training pipeline for the 1M-parameter ChessGPT.

The package implements on-policy distillation from a shallow search teacher:

* :mod:`posttrain.teacher`  -- per-move value labels (Q) from alpha-beta search.
* :mod:`posttrain.collect`  -- game generation (vs engine, vs base model, self-play).
* :mod:`posttrain.train`    -- fine-tuning with ranking, legality and distillation losses.
* :mod:`posttrain.soup`     -- uniform weight averaging of fine-tuned models.
* :mod:`posttrain.dev_eval` -- held-out evaluation with the official match code.

The official ``chess_hw`` package is used as-is and is never modified.
"""
