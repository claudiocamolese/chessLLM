"""Tests of the search teacher (``posttrain.teacher``)."""
import unittest

import chess

from chess_hw.engine import MATE, Engine
from posttrain.teacher import label_moves, root_q, root_q2


class TeacherTest(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = Engine(level=2)

    def test_every_legal_move_is_labelled_once(self) -> None:
        board = chess.Board()
        for version in (1, 2, 4):
            values = label_moves(version, self.engine, board, 2)
            self.assertEqual(sorted(m.uci() for m, _ in values),
                             sorted(m.uci() for m in board.legal_moves))

    def test_mate_in_one_is_the_best_move(self) -> None:
        # Back-rank mate: Ra8#.
        board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        for labeller in (root_q, root_q2):
            values = dict((m.uci(), v) for m, v in labeller(self.engine, board, 2))
            self.assertEqual(values["a1a8"], MATE)
            self.assertEqual(max(values, key=values.get), "a1a8")

    def test_values_are_clipped_at_the_margin(self) -> None:
        board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        values = [v for _, v in root_q(self.engine, board, 2, margin=800)]
        self.assertEqual(min(values), max(values) - 800)

    def test_hanging_queen_is_a_blunder(self) -> None:
        # After 1. e4 e5 2. Qh5 Nc6, the move Qxf7+ loses the queen to Kxf7.
        board = chess.Board()
        for uci in ("e2e4", "e7e5", "d1h5", "b8c6"):
            board.push_uci(uci)
        values = dict((m.uci(), v) for m, v in root_q2(self.engine, board, 2))
        self.assertLess(values["h5f7"], max(values.values()) - 500)

    def test_board_is_not_modified(self) -> None:
        board = chess.Board()
        fen = board.fen()
        label_moves(2, self.engine, board, 2)
        self.assertEqual(board.fen(), fen)

    def test_unknown_version_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            label_moves(9, self.engine, chess.Board(), 2)


if __name__ == "__main__":
    unittest.main()
