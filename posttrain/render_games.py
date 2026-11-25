"""Render snapshots of a game as SVG boards (green-and-cream board theme).

The game is replayed with the official match code, which is deterministic for a
given model, opponent, opening and colour. The model always sits at the bottom of
the board. The last move is highlighted, and a king in check is marked in red.

Example (the model plays White against engine level 1)::

    python -m posttrain.render_games --model final_model --opponent 1 --seed 9001 \\
        --opening 28776 --color white --plies 12,24,40,-1 --out docs/games/example
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence

import chess
import chess.svg

from chess_hw import load_model
from chess_hw.match import EnginePlayer, GameRecord, load_openings, play_game
from chess_hw.play import ModelPlayer

#: Board colours in the style of the green chess.com theme.
BOARD_COLORS = {
    "square light": "#ebecd0",
    "square dark": "#739552",
    "square light lastmove": "#f5f682",
    "square dark lastmove": "#b9ca43",
    "margin": "#312e2b",
    "coord": "#e8e6e3",
}

#: Fill colour of the square of a king in check.
CHECK_COLOR = "#eb6150"


def play(model_dir: str, opponent: str, seed: int, opening_id: int, model_color: str) -> GameRecord:
    """Replay one evaluation game.

    Args:
        model_dir: Directory of the model to show.
        opponent: Engine level (``"1"``..``"3"``) or the directory of another model.
        seed: Evaluation seed; it seeds the engine exactly like ``evaluate.py``.
        opening_id: Id of the book opening.
        model_color: ``"white"`` or ``"black"``.

    Returns:
        The official game record.
    """
    model = ModelPlayer(load_model(model_dir, device="cpu"), name="model")
    if opponent.isdigit():
        level = int(opponent)
        other = EnginePlayer(level, seed=f"engine-{seed}-{level}-{opening_id}-{model_color}")
    else:
        other = ModelPlayer(load_model(opponent, device="cpu"), name="opponent")
    white, black = (model, other) if model_color == "white" else (other, model)
    return play_game(white, black, load_openings()[opening_id], opening_id)


def board_after(moves: Sequence[str], ply: int) -> chess.Board:
    """Return the board after the first ``ply`` moves."""
    board = chess.Board()
    for uci in moves[:ply]:
        board.push_uci(uci)
    return board


def render_board(board: chess.Board, orientation: chess.Color, size: int = 360) -> str:
    """Return the SVG text of ``board`` with the last move and checks highlighted."""
    last_move = board.peek() if board.move_stack else None
    # A solid fill is used for the checked king: it renders the same in every viewer.
    fill = {board.king(board.turn): CHECK_COLOR} if board.is_check() else {}
    return chess.svg.board(board, orientation=orientation, lastmove=last_move, fill=fill,
                           colors=BOARD_COLORS, size=size)


def render_game(record: GameRecord, model_color: str, plies: Sequence[int], out_dir: Path) -> List[Path]:
    """Write one SVG per requested ply and return the file paths.

    Negative plies count from the end of the game (``-1`` is the final position).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    orientation = chess.WHITE if model_color == "white" else chess.BLACK
    n_moves = len(record.moves)
    files = []
    for ply in plies:
        ply = n_moves + 1 + ply if ply < 0 else min(ply, n_moves)
        path = out_dir / f"ply{ply:03d}.svg"
        path.write_text(render_board(board_after(record.moves, ply), orientation))
        files.append(path)
    return files


def main(argv: List[str] | None = None) -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model directory")
    p.add_argument("--opponent", required=True, help="engine level 1-3 or a model directory")
    p.add_argument("--seed", type=int, default=9001, help="evaluation seed (engine opponents)")
    p.add_argument("--opening", type=int, required=True, help="book opening id")
    p.add_argument("--color", choices=["white", "black"], default="white", help="colour of the model")
    p.add_argument("--plies", default="12,24,40,-1", help="comma list of plies to draw; -1 = final")
    p.add_argument("--out", required=True, help="output directory")
    args = p.parse_args(argv)

    record = play(args.model, args.opponent, args.seed, args.opening, args.color)
    plies = [int(x) for x in args.plies.split(",")]
    files = render_game(record, args.color, plies, Path(args.out))
    print(f"{record.white} vs {record.black}: {record.result} ({record.termination}),"
          f" {len(record.moves)} plies")
    for path in files:
        print(path)


if __name__ == "__main__":
    main()
