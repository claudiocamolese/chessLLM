"""Diagnostics on labelled games: what does the model get wrong, and when?

Two reports, both computed with the official move rule (first legal move among the
three highest logits, random legal move otherwise) on a labelled dataset that the
model was not trained on:

* ``by-ply``   -- move quality per game phase. It shows the main limit of the model:
  legality and move quality fall as the game gets longer (board tracking).
* ``fallback`` -- in which positions none of the top-3 tokens is legal. Half of
  those positions are checks.

Examples::

    python -m posttrain.diagnostics by-ply   --model final_model --data games.pkl
    python -m posttrain.diagnostics fallback --model final_model --data games.pkl
"""
from __future__ import annotations

import argparse
import pickle
import random
from typing import Dict, List, Sequence, Tuple

import chess
import numpy as np
import torch

from chess_hw import load_model
from posttrain.collect import GameRecord
from posttrain.train import make_batch

#: Ply ranges ``[start, end)`` of the ``by-ply`` report.
PLY_BUCKETS: Tuple[Tuple[int, int], ...] = ((0, 40), (40, 80), (80, 120), (120, 260))

#: Ranges ``[lo, hi]`` of the number of legal moves in the ``fallback`` report.
LEGAL_MOVE_BUCKETS: Tuple[Tuple[int, int], ...] = ((1, 3), (4, 8), (9, 20), (21, 100))

_PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def load_sample(path: str, n_games: int, seed: int = 0) -> List[GameRecord]:
    """Load a dataset and return a reproducible random sample of ``n_games`` games."""
    with open(path, "rb") as f:
        games = pickle.load(f)
    random.Random(seed).shuffle(games)
    return games[:n_games]


@torch.no_grad()
def quality_by_ply(model: torch.nn.Module, games: Sequence[GameRecord], device: str,
                   batch_size: int = 64) -> Dict[str, Dict[str, float]]:
    """Measure move quality on the labelled plies, per ply bucket.

    Returns:
        ``{bucket: metrics}`` with the metrics

        * ``n``: number of labelled plies,
        * ``acc``: top-1 token is the teacher's best move,
        * ``legal1``: top-1 token is legal,
        * ``fallback``: none of the top-3 tokens is legal,
        * ``regret``: mean loss in centipawns of the move the official rule plays
          (a random fallback counts as the mean value of the legal moves).
    """
    model.eval()
    sums = {bucket: np.zeros(5) for bucket in PLY_BUCKETS}
    for start in range(0, len(games), batch_size):
        batch = make_batch(games[start:start + batch_size], device)
        top3 = model(batch.ids).float().topk(3, -1).indices
        top3_legal = batch.legal.gather(-1, top3)
        any_legal = top3_legal.any(-1)
        first_legal = top3_legal.float().argmax(-1, keepdim=True)
        played = top3.gather(-1, first_legal)
        q_played = batch.q.gather(-1, played).squeeze(-1)
        finite = torch.isfinite(batch.q)
        q_mean = batch.q.masked_fill(~finite, 0).sum(-1) / finite.sum(-1).clamp(min=1)
        regret = -torch.where(any_legal & torch.isfinite(q_played), q_played, q_mean)
        correct = top3[..., 0] == batch.q.argmax(-1)
        ply = torch.arange(batch.ids.shape[1], device=device).expand_as(batch.valid)
        labelled = batch.labelled
        for lo, hi in PLY_BUCKETS:
            mask = labelled & (ply >= lo) & (ply < hi)
            if mask.any():
                sums[(lo, hi)] += np.array([
                    mask.sum().item(), correct[mask].sum().item(),
                    top3_legal[..., 0][mask].sum().item(), (~any_legal)[mask].sum().item(),
                    regret[mask].sum().item(),
                ])

    def metrics(total: np.ndarray) -> Dict[str, float]:
        n = max(total[0], 1)
        return {"n": int(total[0]), "acc": total[1] / n, "legal1": total[2] / n,
                "fallback": total[3] / n, "regret": total[4] / n}

    report = {"all": metrics(sum(sums.values()))}
    report |= {f"ply {lo}-{hi}": metrics(total) for (lo, hi), total in sums.items() if total[0]}
    return report


@torch.no_grad()
def fallback_positions(model: torch.nn.Module, games: Sequence[GameRecord], device: str,
                       batch_size: int = 64) -> np.ndarray:
    """Describe every student decision of on-policy games.

    Returns:
        Array of shape (decisions, 4) with the columns ``fallback`` (1 if none of the
        top-3 tokens is legal), ``in_check``, ``n_legal`` (number of legal-move
        tokens) and ``material`` (student material minus opponent material, pawns).
    """
    model.eval()
    rows: List[Tuple[int, int, int, int]] = []
    for start in range(0, len(games), batch_size):
        chunk = games[start:start + batch_size]
        batch = make_batch(chunk, device)
        top3 = model(batch.ids).float().topk(3, -1).indices
        any_legal = batch.legal.gather(-1, top3).any(-1).cpu().numpy()
        n_legal = batch.legal.sum(-1).cpu().numpy()
        for b, game in enumerate(chunk):
            student = chess.WHITE if game["color"] == "white" else chess.BLACK
            board = chess.Board()
            for ply, uci in enumerate(game["moves"]):
                if board.turn == student and ply in game["legals"]:
                    material = sum(_PIECE_VALUE[p.piece_type] * (1 if p.color == student else -1)
                                   for p in board.piece_map().values())
                    rows.append((int(not any_legal[b, ply]), int(board.is_check()),
                                 int(n_legal[b, ply]), material))
                board.push_uci(uci)
    return np.array(rows, dtype=float)


def print_fallback_report(rows: np.ndarray) -> None:
    """Print where the fallback moves happen."""
    fallback, in_check, n_legal, material = rows.T
    is_fallback = fallback == 1
    print(f"decisions {len(rows)}  fallback rate {fallback.mean():.4f}")
    print(f"fallback rate in check {fallback[in_check == 1].mean():.4f}"
          f" | not in check {fallback[in_check == 0].mean():.4f}")
    print(f"share of fallbacks that are in check {in_check[is_fallback].mean():.3f}"
          f" (share of all decisions in check {in_check.mean():.3f})")
    print(f"fallbacks with material <= -5: {(material[is_fallback] <= -5).mean():.3f}"
          f" | material >= -2: {(material[is_fallback] >= -2).mean():.3f}")
    for lo, hi in LEGAL_MOVE_BUCKETS:
        mask = (n_legal >= lo) & (n_legal <= hi)
        if mask.any():
            print(f"legal moves {lo}-{hi}: decisions {int(mask.sum())}"
                  f" fallback rate {fallback[mask].mean():.4f}")


def main(argv: List[str] | None = None) -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report", choices=["by-ply", "fallback"])
    p.add_argument("--model", required=True, help="model directory")
    p.add_argument("--data", required=True, help="labelled dataset (pickle) the model did not train on")
    p.add_argument("--n_games", type=int, default=800)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    model = load_model(args.model, device=args.device)
    games = load_sample(args.data, args.n_games)
    if args.report == "by-ply":
        for bucket, m in quality_by_ply(model, games, args.device).items():
            print(f"{bucket:12s} n={m['n']:7d} acc={m['acc']:.3f} legal1={m['legal1']:.3f}"
                  f" fallback={m['fallback']:.4f} regret={m['regret']:.1f}")
    else:
        on_policy = [g for g in games if g["opp"] not in ("base", "self")]
        print_fallback_report(fallback_positions(model, on_policy, args.device))


if __name__ == "__main__":
    main()
