"""Filesystem locations and shared constants of the post-training pipeline."""
from __future__ import annotations

from pathlib import Path

#: Repository root (the directory that contains ``chess_hw`` and ``posttrain``).
ROOT: Path = Path(__file__).resolve().parents[1]

#: Pre-trained checkpoint provided with the homework. It is never overwritten.
BASE_MODEL: Path = ROOT / "base_model"

#: Final post-trained checkpoint (the submitted model).
FINAL_MODEL: Path = ROOT / "final_model"

#: Working directory for datasets, checkpoints, logs and results (not versioned).
DATA: Path = ROOT / "data2"

#: Size of the move-level vocabulary of the official tokenizer.
VOCAB_SIZE: int = 1971

#: Openings reserved for evaluation, as ``{seed: number of openings}``.
#: Data collection never starts a game from one of these openings.
DEV_SEEDS: dict[int, int] = {777: 100, 4242: 200, 9001: 200}
