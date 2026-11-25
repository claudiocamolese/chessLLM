"""Search teacher: a value for every legal move of a position.

The teacher reuses the search and the evaluation function of the official engine
(``chess_hw.engine``). For a position it returns ``Q(move)`` in centipawns from the
point of view of the side to move. The training code later shifts the values so that
the best move has ``Q = 0``; all other moves are negative ("regret").

Three label versions were used to build the training data of ``final_model``:

====== ==================================================================
version meaning
====== ==================================================================
1      :func:`root_q` -- plain alpha-beta of depth ``d`` for every move.
2      :func:`root_q2` -- depth 2 with an explicit model of the opponent:
       the engine ignores repetitions, so a reply that repeats a position
       is scored as a draw.
3      :func:`root_q3_selective` -- depth 3 for the student's 10 preferred
       moves, version 2 for the others.
4      version 2 with a "mop-up" evaluation that rewards driving the enemy
       king to the edge; depth 3 when at most 10 pieces are left.
====== ==================================================================

Conventions shared by all versions: checkmate is worth ``MATE``, a move that repeats
a position or reaches the 50-move rule is worth 0, and values are clipped from below
at ``best - margin`` (a blunder of 8 pawns and one of 20 pawns are equally bad).
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import chess
import torch

from chess_hw.engine import MATE, Engine, _ordered, evaluate
from chess_hw.play import TOKENIZER, ModelPlayer

#: A labelled move: ``(move, value in centipawns for the side to move)``.
MoveValue = Tuple[chess.Move, int]

_INF = MATE + 1

#: Material values used only by the mop-up evaluation.
_MATERIAL = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
}


def _is_drawish(board: chess.Board) -> bool:
    """Return True if the last move repeated a position or hit the 50-move rule."""
    return board.is_repetition(2) or board.halfmove_clock >= 100


def _clip(values: Sequence[MoveValue], margin: int) -> List[MoveValue]:
    """Clip every value from below at ``best - margin``."""
    best = max(v for _, v in values)
    return [(m, max(v, best - margin)) for m, v in values]


def root_q(engine: Engine, board: chess.Board, depth: int, margin: int = 800) -> List[MoveValue]:
    """Value of every legal move with a depth-``depth`` alpha-beta search (label version 1).

    Args:
        engine: Engine that provides ``_search`` (alpha-beta with quiescence).
        board: Position to label. It is not modified.
        depth: Search depth in plies, counted from the root position.
        margin: Values below ``best - margin`` are clipped to that bound.

    Returns:
        One ``(move, value)`` pair per legal move.
    """
    b = board.copy(stack=True)
    out: List[MoveValue] = []
    best = -_INF
    for move in _ordered(board):
        b.push(move)
        if b.is_checkmate():
            value = MATE
        elif _is_drawish(b):
            value = 0
        else:
            # A move that is already worse than best - margin needs no exact value.
            lower = max(best - margin, -_INF)
            value = max(-engine._search(b, depth - 1, -_INF, -lower, 1), lower)
        b.pop()
        best = max(best, value)
        out.append((move, value))
    return _clip(out, margin)


def root_q2(engine: Engine, board: chess.Board, depth: int = 2, margin: int = 800) -> List[MoveValue]:
    """Depth-2 values that model the repetition-blind opponent (label version 2).

    For each of our moves the opponent answers with its evaluation-best reply
    (quiescence search after the reply). The official engine has no knowledge of
    repetitions and its move depends only on the position, so when its best reply
    repeats a position it tends to complete the cycle: the value for us is then 0.

    Args:
        engine: Engine that provides ``_quiesce`` and ``qdepth``.
        board: Position to label. It is not modified.
        depth: Must be 2; kept as a parameter for a uniform labeller signature.
        margin: Values below ``best - margin`` are clipped to that bound.

    Returns:
        One ``(move, value)`` pair per legal move.
    """
    if depth != 2:
        raise ValueError("root_q2 is defined for depth 2 only")
    b = board.copy(stack=True)
    out: List[MoveValue] = []
    for move in _ordered(b):
        b.push(move)
        if b.is_checkmate():
            value = MATE
        elif _is_drawish(b):
            value = 0
        else:
            replies = _ordered(b)
            if not replies:  # stalemate
                value = 0
            else:
                best_reply_value, best_reply_repeats = -_INF, False
                alpha = -_INF
                for reply in replies:
                    b.push(reply)
                    if b.is_checkmate():
                        v = MATE
                    else:
                        v = -engine._quiesce(b, -_INF, -alpha, engine.qdepth)
                    repeats = b.is_repetition(2)
                    b.pop()
                    if v > best_reply_value:
                        best_reply_value, best_reply_repeats = v, repeats
                    alpha = max(alpha, v)
                drawn = best_reply_repeats and best_reply_value < MATE // 2
                value = 0 if drawn else -best_reply_value
        b.pop()
        out.append((move, value))
    return _clip(out, margin)


def root_q3_selective(engine: Engine, board: chess.Board, top_ucis: Iterable[str],
                      margin: int = 800) -> List[MoveValue]:
    """Depth-3 values for selected moves, depth-2 values for the rest (label version 3).

    A full depth-3 search of every move is about three times slower. The moves that
    matter are those the student is likely to play, so only they get the deep search.

    Args:
        engine: Engine that provides ``_search`` and ``_quiesce``.
        board: Position to label. It is not modified.
        top_ucis: UCI strings of the moves that get the depth-3 search.
        margin: Values below ``best - margin`` are clipped to that bound.

    Returns:
        One ``(move, value)`` pair per legal move.
    """
    shallow = {m.uci(): (m, v) for m, v in root_q2(engine, board, 2, margin=10 ** 6)}
    b = board.copy(stack=True)
    out: dict[str, MoveValue] = {}
    best = -_INF
    # Search the most promising moves first: this tightens the pruning bound early.
    for uci in sorted((u for u in top_ucis if u in shallow), key=lambda u: -shallow[u][1]):
        move = shallow[uci][0]
        b.push(move)
        if b.is_checkmate():
            value = MATE
        elif _is_drawish(b):
            value = 0
        else:
            lower = max(best - 300, -_INF)
            value = max(-engine._search(b, 2, -_INF, -lower, 1), lower)
        b.pop()
        best = max(best, value)
        out[uci] = (move, value)
    for uci, move_value in shallow.items():
        out.setdefault(uci, move_value)
    return _clip(list(out.values()), margin)


def evaluate_mopup(board: chess.Board) -> int:
    """Engine evaluation plus a mop-up bonus, from the side to move.

    When one side is at least 300 cp ahead in material, it gets a bonus for an enemy
    king near the edge and for a short distance between the two kings. The official
    evaluation has no such term, so without it the teacher cannot tell which moves
    make progress in a won endgame.
    """
    score = evaluate(board)
    material = sum(
        _MATERIAL[piece.piece_type] * (1 if piece.color == board.turn else -1)
        for piece in board.piece_map().values()
    )
    if abs(material) < 300:
        return score
    winner = board.turn if material > 0 else not board.turn
    loser_king, winner_king = board.king(not winner), board.king(winner)
    if loser_king is None or winner_king is None:
        return score
    file, rank = chess.square_file(loser_king), chess.square_rank(loser_king)
    edge_distance = max(3 - file, file - 4) + max(3 - rank, rank - 4)  # 0 (centre) .. 6 (corner)
    king_distance = (abs(file - chess.square_file(winner_king))
                     + abs(rank - chess.square_rank(winner_king)))
    bonus = 10 * edge_distance + 4 * (14 - king_distance)
    return score + bonus if winner == board.turn else score - bonus


class MopupEngine(Engine):
    """Official search with :func:`evaluate_mopup` at the leaves (teacher only)."""

    def _quiesce(self, board: chess.Board, alpha: int, beta: int, qd: int) -> int:
        """Quiescence search; identical to ``Engine._quiesce`` except for the evaluation."""
        self.nodes += 1
        stand_pat = evaluate_mopup(board)
        if stand_pat >= beta:
            return beta
        alpha = max(alpha, stand_pat)
        if qd == 0:
            return alpha
        for move in _ordered(board, captures_only=True):
            board.push(move)
            score = -self._quiesce(board, -beta, -alpha, qd - 1)
            board.pop()
            if score >= beta:
                return beta
            alpha = max(alpha, score)
        return alpha


_MOPUP_ENGINE = MopupEngine(level=3)

#: Below this number of pieces, label version 4 uses a full depth-3 search.
_ENDGAME_PIECES = 10


def student_top_moves(student: ModelPlayer, board: chess.Board, k: int) -> List[str]:
    """Return the UCI strings of the ``k`` legal moves the student ranks highest."""
    with torch.inference_mode():
        ids = torch.tensor([TOKENIZER.encode([m.uci() for m in board.move_stack])])
        logits = student.model(ids)[0, -1].float()
    legal = {m.uci() for m in board.legal_moves}
    top: List[str] = []
    for token_id in torch.argsort(logits, descending=True).tolist():
        token = TOKENIZER.id_to_token[token_id]
        if token in legal:
            top.append(token)
            if len(top) == k:
                break
    return top


def label_moves(version: int, engine: Engine, board: chess.Board, depth: int,
                student: ModelPlayer | None = None) -> List[MoveValue]:
    """Label every legal move of ``board`` with the requested label version.

    Args:
        version: Label version, 1 to 4 (see the module docstring).
        engine: Engine used for the search of versions 1 to 3.
        board: Position to label. It is not modified.
        depth: Search depth for versions 1 and 2.
        student: Student model; required by version 3 to choose the deep moves.

    Returns:
        One ``(move, value)`` pair per legal move.
    """
    if version == 4:
        if chess.popcount(board.occupied) <= _ENDGAME_PIECES:
            return root_q(_MOPUP_ENGINE, board, 3)
        return root_q2(_MOPUP_ENGINE, board, 2)
    if version == 3:
        if student is None:
            raise ValueError("label version 3 needs the student model")
        return root_q3_selective(engine, board, student_top_moves(student, board, 10))
    if version == 2:
        return root_q2(engine, board, depth)
    if version == 1:
        return root_q(engine, board, depth)
    raise ValueError(f"unknown label version: {version}")
