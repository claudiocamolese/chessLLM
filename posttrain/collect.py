"""Game generation with per-move value labels.

Two kinds of games are produced, always from book openings that are not reserved for
evaluation, and always with the official inference rule for the student (greedy top-3,
random legal move as fallback):

* **On-policy games** (``--opponents 1,2,3`` or ``1,2,3,base``): the student plays an
  engine level or the base model. With probability ``beta`` the teacher's best move is
  played instead of the student's move (DAgger mixing).
* **Self-play games** (``--opponents self``): the student plays both sides. With
  probability ``eps`` a move is sampled from the student's distribution over legal
  moves, for diversity.

Each game is stored as a dictionary (see :class:`GameRecord`), and the list of games
is pickled to ``--out``. A JSON summary is written next to it.

Example::

    python -m posttrain.collect --student final_model --opponents 1,2,3 \\
        --games 8000 --beta 0.1 --label_both --out data2/datasets/eng/r0.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Set, Tuple, TypedDict

import chess
import numpy as np
import torch

from chess_hw import load_model
from chess_hw.engine import Engine
from chess_hw.match import MAX_PLIES, EnginePlayer, load_openings, select_openings
from chess_hw.play import TOKENIZER, ModelPlayer
from posttrain.paths import BASE_MODEL, DEV_SEEDS
from posttrain.teacher import MoveValue, label_moves

#: Sparse value labels of one position: ``(token ids, Q - max Q)``.
SoftLabel = Tuple[np.ndarray, np.ndarray]


class GameRecord(TypedDict):
    """One collected game. Dictionary keys of per-ply fields are ply indices."""

    oid: int                      # opening id in the official book
    color: str                    # student colour ("white" in self-play)
    opp: str                      # "1".."3", "base" or "self"
    moves: List[str]              # UCI moves, opening included
    labels: Dict[int, int]        # hard target token: teacher move or engine move
    kinds: Dict[int, int]         # 1 = student turn, 2 = engine opponent turn
    legals: Dict[int, np.ndarray]  # ids of the legal-move tokens
    soft: Dict[int, SoftLabel]    # value labels
    result: str                   # "1-0", "0-1" or "1/2-1/2"
    score: float                  # score of the student (of White in self-play)
    fallbacks: int                # random moves played for the student


@dataclass(frozen=True)
class EngineGameTask:
    """Parameters of one on-policy game."""

    opening_id: int
    color: str
    opponent: str
    beta: float
    teacher_depth: int
    seed: str
    label_both: bool
    label_version: int


@dataclass(frozen=True)
class SelfPlayTask:
    """Parameters of one self-play game."""

    opening_id: int
    eps: float
    teacher_depth: int
    seed: str
    label_version: int


def reserved_openings() -> Set[int]:
    """Return the ids of the openings reserved for evaluation."""
    reserved: Set[int] = set()
    for seed, n in DEV_SEEDS.items():
        reserved.update(select_openings(seed, n))
    return reserved


def legal_token_ids(board: chess.Board) -> np.ndarray:
    """Return the sorted token ids of all legal moves of ``board``.

    Castling has two spellings in the vocabulary (``e1g1`` and the king-takes-rook
    alias ``e1h1``); the official parser accepts both, so both count as legal.
    """
    ids = []
    for move in board.legal_moves:
        ids.append(TOKENIZER.token_to_id[move.uci()])
        if board.is_castling(move):
            rook_file = 7 if chess.square_file(move.to_square) == 6 else 0
            rook_square = chess.square(rook_file, chess.square_rank(move.from_square))
            alias = chess.square_name(move.from_square) + chess.square_name(rook_square)
            if alias in TOKENIZER.token_to_id:
                ids.append(TOKENIZER.token_to_id[alias])
    return np.array(sorted(set(ids)), dtype=np.int16)


def _pack(values: List[MoveValue]) -> Tuple[SoftLabel, chess.Move]:
    """Convert teacher values to a sparse label (best move = 0) and return the best move."""
    best_value = max(v for _, v in values)
    best_move = max(values, key=lambda mv: mv[1])[0]
    token_ids = np.array([TOKENIZER.token_to_id[m.uci()] for m, _ in values], dtype=np.int16)
    regrets = np.array([v - best_value for _, v in values], dtype=np.float32)
    return (token_ids, regrets), best_move


def _random_legal_move(board: chess.Board, opening_id: int) -> chess.Move:
    """Deterministic random legal move, seeded like the official fallback."""
    legal = sorted(board.legal_moves, key=lambda m: m.uci())
    return random.Random(f"fallback-{opening_id}-{board.ply()}").choice(legal)


def _start_position(opening_id: int) -> chess.Board:
    """Return the board after the moves of the given book opening."""
    board = chess.Board()
    for uci in load_openings()[opening_id]:
        board.push_uci(uci)
    return board


def _finished(board: chess.Board) -> str | None:
    """Return the result string if the game is over, else None (official rules)."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        return outcome.result()
    if board.ply() >= MAX_PLIES:
        return "1/2-1/2"
    return None


# Per-process models, loaded once by the pool initializer.
_WORKER: Dict[str, ModelPlayer] = {}


def _init_worker(student_path: str, base_path: str) -> None:
    """Load the student and the base model on CPU in a worker process."""
    torch.set_num_threads(1)
    _WORKER["student"] = ModelPlayer(load_model(student_path, device="cpu"), "student")
    _WORKER["base"] = ModelPlayer(load_model(base_path, device="cpu"), "base")


def play_engine_game(task: EngineGameTask) -> GameRecord:
    """Play one on-policy game and label the visited positions.

    Student turns always get value labels. Opponent turns get them only with
    ``task.label_both``; they double the number of labelled positions for the cost
    of the search alone. Engine moves are kept as auxiliary hard targets (kind 2).
    """
    rng = random.Random(task.seed)
    board = _start_position(task.opening_id)
    student = _WORKER["student"]
    if task.opponent == "base":
        opponent = _WORKER["base"]
    else:
        opponent = EnginePlayer(int(task.opponent), seed=f"c{task.seed}")
    engine = Engine(level=task.teacher_depth)
    student_color = chess.WHITE if task.color == "white" else chess.BLACK
    labels: Dict[int, int] = {}
    kinds: Dict[int, int] = {}
    legals: Dict[int, np.ndarray] = {}
    soft: Dict[int, SoftLabel] = {}
    fallbacks = 0

    while (result := _finished(board)) is None:
        ply = board.ply()
        legals[ply] = legal_token_ids(board)
        if board.turn == student_color:
            values = label_moves(task.label_version, engine, board, task.teacher_depth, student)
            soft[ply], teacher_move = _pack(values)
            labels[ply] = TOKENIZER.token_to_id[teacher_move.uci()]
            kinds[ply] = 1
            move = student.choose(board).move
            if move is None:
                fallbacks += 1
                move = _random_legal_move(board, task.opening_id)
            if rng.random() < task.beta:
                move = teacher_move
        else:
            if task.label_both:
                values = label_moves(task.label_version, engine, board, task.teacher_depth, student)
                soft[ply], _ = _pack(values)
            move = opponent.choose(board).move
            if move is None:  # only the base model can fail to find a legal move
                move = _random_legal_move(board, task.opening_id)
            elif task.opponent != "base":
                labels[ply] = TOKENIZER.token_to_id[move.uci()]
                kinds[ply] = 2
        board.push(move)

    if result == "1/2-1/2":
        score = 0.5
    else:
        score = float((result == "1-0") == (student_color == chess.WHITE))
    return GameRecord(oid=task.opening_id, color=task.color, opp=task.opponent,
                      moves=[m.uci() for m in board.move_stack], labels=labels, kinds=kinds,
                      legals=legals, soft=soft, result=result, score=score, fallbacks=fallbacks)


def play_selfplay_game(task: SelfPlayTask) -> GameRecord:
    """Play one self-play game; every position of both sides gets value labels."""
    rng = random.Random(task.seed)
    board = _start_position(task.opening_id)
    student = _WORKER["student"]
    engine = Engine(level=task.teacher_depth)
    legals: Dict[int, np.ndarray] = {}
    soft: Dict[int, SoftLabel] = {}

    while (result := _finished(board)) is None:
        ply = board.ply()
        legals[ply] = legal_token_ids(board)
        values = label_moves(task.label_version, engine, board, task.teacher_depth, student)
        soft[ply], _ = _pack(values)
        if rng.random() < task.eps:
            move = _sample_legal_move(student, board, rng)
        else:
            move = student.choose(board).move
            if move is None:
                move = rng.choice(sorted(board.legal_moves, key=lambda m: m.uci()))
        board.push(move)

    score = 0.5 if result == "1/2-1/2" else float(result == "1-0")
    return GameRecord(oid=task.opening_id, color="white", opp="self",
                      moves=[m.uci() for m in board.move_stack], labels={}, kinds={},
                      legals=legals, soft=soft, result=result, score=score, fallbacks=0)


def _sample_legal_move(student: ModelPlayer, board: chess.Board, rng: random.Random) -> chess.Move:
    """Sample a move from the student's distribution restricted to legal moves."""
    with torch.inference_mode():
        ids = torch.tensor([TOKENIZER.encode([m.uci() for m in board.move_stack])])
        log_probs = torch.log_softmax(student.model(ids)[0, -1].float(), -1)
    moves = list(board.legal_moves)
    move_log_probs = torch.tensor([log_probs[TOKENIZER.token_to_id[m.uci()]].item() for m in moves])
    return rng.choices(moves, weights=torch.softmax(move_log_probs, 0).tolist())[0]


def build_tasks(args: argparse.Namespace) -> list:
    """Create the list of game tasks for one collection run."""
    reserved = reserved_openings()
    pool = [i for i in range(len(load_openings())) if i not in reserved]
    rng = random.Random(f"collect-{args.round_seed}")
    if args.opponents == "self":
        return [
            SelfPlayTask(rng.choice(pool), args.eps, args.teacher_depth,
                         f"{args.round_seed}-{g}", args.label_version)
            for g in range(args.games)
        ]
    opponents = args.opponents.split(",")
    tasks = []
    for g in range(args.games):
        opening_id = rng.choice(pool)
        color = rng.choice(["white", "black"])
        tasks.append(EngineGameTask(opening_id, color, opponents[g % len(opponents)], args.beta,
                                    args.teacher_depth, f"{args.round_seed}-{g}",
                                    args.label_both, args.label_version))
    return tasks


def summarize(games: List[GameRecord], seconds: float) -> dict:
    """Return the per-opponent score and fallback rate of a collection run."""
    stats: Dict[str, list] = {}
    for game in games:
        entry = stats.setdefault(game["opp"], [0, 0.0, 0])
        entry[0] += 1
        entry[1] += game["score"]
        entry[2] += game["fallbacks"]
    summary: dict = {
        opp: {"games": n, "score": score / n, "fallbacks_per_game": fallbacks / n}
        for opp, (n, score, fallbacks) in stats.items()
    }
    summary["seconds"] = seconds
    return summary


def collect(args: argparse.Namespace) -> dict:
    """Run a collection: play the games in a process pool and write the dataset."""
    if args.label_version == 2 and args.teacher_depth != 2:
        raise SystemExit("--label_version 2 requires --teacher_depth 2")
    tasks = build_tasks(args)
    worker = play_selfplay_game if args.opponents == "self" else play_engine_game
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    games: List[GameRecord] = []
    pool_args = dict(initializer=_init_worker, initargs=(args.student, args.base))
    with get_context("spawn").Pool(args.workers, **pool_args) as pool:
        for done, game in enumerate(pool.imap_unordered(worker, tasks, chunksize=1), start=1):
            games.append(game)
            if done % 1000 == 0:
                print(f"{done}/{len(tasks)} games {time.time() - start:.0f}s", flush=True)

    with open(out, "wb") as f:
        pickle.dump(games, f)
    summary = summarize(games, time.time() - start)
    print(json.dumps(summary), flush=True)
    Path(f"{out}.summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse the command line of ``python -m posttrain.collect``."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", required=True, help="model directory of the playing student")
    p.add_argument("--base", default=str(BASE_MODEL), help="base model (opponent 'base')")
    p.add_argument("--out", required=True, help="output pickle file")
    p.add_argument("--games", type=int, default=8000)
    p.add_argument("--opponents", default="1,2,3",
                   help="comma list of engine levels and/or 'base', or 'self' for self-play")
    p.add_argument("--beta", type=float, default=0.1,
                   help="on-policy games: probability of playing the teacher move")
    p.add_argument("--eps", type=float, default=0.1,
                   help="self-play: probability of a sampled move")
    p.add_argument("--teacher_depth", type=int, default=2, help="search depth of the labels")
    p.add_argument("--label_version", type=int, default=2, choices=[1, 2, 3, 4],
                   help="label version (see posttrain.teacher)")
    p.add_argument("--label_both", action="store_true",
                   help="on-policy games: also label the opponent's positions")
    p.add_argument("--round_seed", default="r0", help="seed string; use a new one per run")
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args(argv)


if __name__ == "__main__":
    collect(parse_args())
