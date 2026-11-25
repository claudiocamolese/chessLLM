"""Tests of batching and losses (``posttrain.train``)."""
import argparse
import unittest

import chess
import numpy as np
import torch

from chess_hw.play import TOKENIZER
from posttrain.collect import legal_token_ids
from posttrain.paths import VOCAB_SIZE
from posttrain.train import (blunder_loss, compute_losses, hinge_loss, legality_loss,
                             lr_schedule, make_batch, parse_args, reverse_kl)

NEG_INF = float("-inf")


def toy_game(moves: list[str]) -> dict:
    """Build a game record with value labels at every ply (first legal move is best)."""
    board = chess.Board()
    legals, soft = {}, {}
    for ply, uci in enumerate(moves):
        ids = legal_token_ids(board)
        legals[ply] = ids
        regrets = np.full(len(ids), -300.0, dtype=np.float32)
        regrets[0] = 0.0
        soft[ply] = (ids, regrets)
        board.push_uci(uci)
    return dict(oid=0, color="white", opp="self", moves=moves, labels={}, kinds={},
                legals=legals, soft=soft, result="1/2-1/2", score=0.5, fallbacks=0)


class BatchTest(unittest.TestCase):
    def test_shapes_and_masks(self) -> None:
        games = [toy_game(["e2e4", "e7e5", "g1f3"]), toy_game(["d2d4"])]
        batch = make_batch(games, "cpu")
        self.assertEqual(batch.ids.shape, (2, 3))
        self.assertEqual(batch.legal.shape, (2, 3, VOCAB_SIZE))
        self.assertEqual(batch.valid.tolist(), [[True, True, True], [True, False, False]])
        self.assertEqual(batch.labelled.tolist(), batch.valid.tolist())
        self.assertEqual(int(batch.legal[0, 0].sum()), 20)  # 20 legal moves at the start
        self.assertEqual(float(batch.q[0, 0].max()), 0.0)

    def test_inputs_are_shifted_by_bos(self) -> None:
        batch = make_batch([toy_game(["e2e4", "e7e5"])], "cpu")
        tokens = TOKENIZER.encode(["e2e4", "e7e5"])
        self.assertEqual(batch.ids[0].tolist(), tokens[:2])


class LossTest(unittest.TestCase):
    def setUp(self) -> None:
        # One position, four tokens: good move, bad move, unlabelled legal, illegal.
        self.q = torch.tensor([[0.0, -400.0, NEG_INF, NEG_INF]])
        self.legal = torch.tensor([[True, True, True, False]])

    def test_hinge_is_zero_when_the_good_move_leads_by_the_margin(self) -> None:
        logits = torch.tensor([[3.0, 1.0, 0.0, 0.0]])
        self.assertEqual(hinge_loss(logits, self.q, 100, 200, 1.0).item(), 0.0)

    def test_hinge_penalises_a_preferred_bad_move(self) -> None:
        logits = torch.tensor([[1.0, 3.0, 0.0, 0.0]])
        self.assertAlmostEqual(hinge_loss(logits, self.q, 100, 200, 1.0).item(), 3.0)

    def test_hinge_ignores_positions_without_bad_moves(self) -> None:
        q = torch.tensor([[0.0, -50.0, NEG_INF, NEG_INF]])
        logits = torch.tensor([[0.0, 5.0, 0.0, 0.0]])
        self.assertEqual(hinge_loss(logits, q, 100, 200, 1.0).item(), 0.0)

    def test_reverse_kl_is_zero_at_the_teacher_distribution(self) -> None:
        logits = torch.tensor([[0.0, -400.0 / 30.0, 9.0, 9.0]])  # unlabelled logits are ignored
        self.assertAlmostEqual(reverse_kl(logits, self.q, 30.0).item(), 0.0, places=6)

    def test_reverse_kl_is_positive_otherwise(self) -> None:
        logits = torch.tensor([[0.0, 2.0, 0.0, 0.0]])
        self.assertGreater(reverse_kl(logits, self.q, 30.0).item(), 0.1)

    def test_blunder_loss_grows_with_the_mass_on_bad_moves(self) -> None:
        safe = torch.log_softmax(torch.tensor([[5.0, 0.0, 0.0, 0.0]]), -1)
        risky = torch.log_softmax(torch.tensor([[0.0, 5.0, 0.0, 0.0]]), -1)
        self.assertLess(blunder_loss(safe, self.q, 200).item(), blunder_loss(risky, self.q, 200).item())

    def test_legality_loss_is_zero_without_mass_on_illegal_tokens(self) -> None:
        log_probs = torch.log_softmax(torch.tensor([[1.0, 1.0, 1.0, -1e9]]), -1)
        self.assertAlmostEqual(legality_loss(log_probs, self.legal).item(), 0.0, places=5)

    def test_total_loss_is_finite_and_differentiable(self) -> None:
        args = parse_args(["--init", "x", "--data", "x", "--out", "x"])
        batch = make_batch([toy_game(["e2e4", "e7e5", "g1f3"]), toy_game(["d2d4"])], "cpu")
        logits = torch.randn(2, 3, VOCAB_SIZE, requires_grad=True)
        base_log_probs = torch.log_softmax(torch.randn(2, 3, VOCAB_SIZE), -1)
        losses = compute_losses(logits, base_log_probs, batch, args)
        self.assertTrue(torch.isfinite(losses["total"]))
        losses["total"].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[1, 1:].abs().sum().item(), 0.0)  # padding gets no gradient


class ScheduleTest(unittest.TestCase):
    def test_warmup_then_cosine_decay(self) -> None:
        self.assertAlmostEqual(lr_schedule(0, warmup=10, total=100), 0.1, places=3)
        self.assertGreater(lr_schedule(10, 10, 100), lr_schedule(50, 10, 100))
        self.assertAlmostEqual(lr_schedule(100, 10, 100), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
