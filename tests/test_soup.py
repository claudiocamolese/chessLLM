"""Tests of weight averaging (``posttrain.soup``) and of the final checkpoint."""
import unittest

import torch
from safetensors.torch import load_file

from chess_hw.checks import check_safetensors_file
from posttrain.paths import BASE_MODEL, FINAL_MODEL
from posttrain.soup import average_state_dicts, weights_path


class SoupTest(unittest.TestCase):
    def test_average_is_the_elementwise_mean(self) -> None:
        a = {"w": torch.tensor([0.0, 2.0])}
        b = {"w": torch.tensor([2.0, 4.0])}
        self.assertEqual(average_state_dicts([a, b])["w"].tolist(), [1.0, 3.0])

    def test_average_of_one_model_is_the_model(self) -> None:
        state = load_file(str(weights_path(BASE_MODEL)))
        average = average_state_dicts([state])
        self.assertTrue(all(torch.equal(average[k], state[k]) for k in state))

    def test_mismatched_models_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            average_state_dicts([{"a": torch.zeros(1)}, {"b": torch.zeros(1)}])
        with self.assertRaises(ValueError):
            average_state_dicts([])


class FinalModelTest(unittest.TestCase):
    def test_final_model_passes_the_official_checks(self) -> None:
        self.assertEqual(check_safetensors_file(weights_path(FINAL_MODEL)), [])


if __name__ == "__main__":
    unittest.main()
