"""Held-out evaluation with the official match code.

Runs ``chess_hw.match.evaluate_vs_engine`` (the function behind ``evaluate.py``) on
the openings of one seed, and optionally a direct match against another model on the
same openings with both colours. The summary is written to
``data2/results/dev/<name>_s<seed>.json`` and logged to Weights & Biases.

``P`` is the mean score against engine levels 1, 2 and 3: the first grading
criterion of the homework. The direct score against the base model is a proxy for
the second criterion (tournament Elo).

Example::

    python -m posttrain.dev_eval --model final_model --name final --seed 4242 \\
        --n 200 --vs base_model
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import List

import chess

from chess_hw.match import _pair_task, evaluate_vs_engine, run_tasks, score_for, select_openings
from posttrain.paths import DATA

RESULTS_DIR = DATA / "results" / "dev"
GRADED_LEVELS = (1, 2, 3)


def play_direct_match(model: str, opponent: str, seed: int, n_openings: int, workers: int,
                      games_out: Path) -> dict:
    """Play ``model`` against ``opponent`` on the seed's openings with both colours.

    Returns:
        Score of ``model``, win/draw/loss counts and the termination counts.
    """
    tasks = [("a", "b", opening_id, a_white)
             for opening_id in select_openings(seed, n_openings) for a_white in (True, False)]
    records = run_tasks(_pair_task, tasks, {"a": model, "b": opponent}, workers, progress=False)
    with open(games_out, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    scores = [
        score_for(r["result"], chess.WHITE if r["meta"]["a_white"] else chess.BLACK)
        for r in records
    ]
    return {
        "vs": opponent,
        "score": sum(scores) / len(scores),
        "wins": scores.count(1.0),
        "draws": scores.count(0.5),
        "losses": scores.count(0.0),
        "terminations": dict(Counter(r["termination"] for r in records)),
    }


def evaluate(args: argparse.Namespace) -> dict:
    """Run the evaluation described by ``args`` and return the summary."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = RESULTS_DIR / f"{args.name}_s{args.seed}"
    levels = [int(level) for level in args.levels.split(",") if level]
    summary: dict = {}
    if levels:
        summary = evaluate_vs_engine(args.model, levels, args.n, args.seed, args.workers,
                                     progress=False, games_out=f"{stem}.games.jsonl")
        graded = [summary["per_level"][str(level)]["score"] for level in levels
                  if level in GRADED_LEVELS]
        summary["P_L123"] = sum(graded) / len(GRADED_LEVELS)
    if args.vs:
        summary["direct"] = play_direct_match(args.model, args.vs, args.seed, args.n,
                                              args.workers, Path(f"{stem}.direct.jsonl"))
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=1))
    return summary


def log_to_wandb(args: argparse.Namespace, summary: dict) -> None:
    """Log the headline numbers of ``summary`` as one W&B evaluation run."""
    import wandb

    run = wandb.init(project=os.environ.get("WANDB_PROJECT", "chess-llm"), group=args.group,
                     name=f"eval-{args.name}-s{args.seed}", job_type="eval", config=vars(args),
                     dir=str(DATA / "logs"))
    metrics = {f"L{level}": entry["score"] for level, entry in summary.get("per_level", {}).items()}
    metrics |= {key: summary[key] for key in ("P_L123", "legal_within_3", "random_move_rate")
                if key in summary}
    if "direct" in summary:
        metrics["direct_score"] = summary["direct"]["score"]
    run.log(metrics)
    run.summary.update(metrics)
    run.finish()


def main(argv: List[str] | None = None) -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model directory to evaluate")
    p.add_argument("--name", required=True, help="label used for the result files and W&B")
    p.add_argument("--seed", type=int, default=4242, help="seed that selects the openings")
    p.add_argument("--n", type=int, default=200, help="openings (each played with both colours)")
    p.add_argument("--levels", default="1,2,3", help="comma list of engine levels ('' = none)")
    p.add_argument("--vs", default="", help="opponent model directory for a direct match")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--group", default="eval", help="W&B group")
    p.add_argument("--no_wandb", action="store_true", help="do not log to W&B")
    args = p.parse_args(argv)

    summary = evaluate(args)
    levels = {level: entry["score"] for level, entry in summary.get("per_level", {}).items()}
    print(args.name, "levels", levels, "P", summary.get("P_L123"),
          "legal3", summary.get("legal_within_3"), "direct", summary.get("direct"))
    if not args.no_wandb:
        log_to_wandb(args, summary)


if __name__ == "__main__":  # required: the worker processes re-import this module
    main()
