"""Uniform weight averaging ("model soup") of fine-tuned checkpoints.

All inputs must descend from the same checkpoint through fine-tuning, so that they
stay in one loss basin; the average of such models is itself a valid model and was
more robust than any single run. The output is a plain ``ChessGPT`` state dict.

``final_model`` is the uniform average of the previous candidate and one model
fine-tuned from it.

Example::

    python -m posttrain.soup --models data2/checkpoints/prev data2/checkpoints/new \\
        --out data2/checkpoints/soup
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from safetensors.torch import load_file, save_file

from chess_hw.checks import check_safetensors_file

WEIGHTS_NAME = "model.safetensors"


def weights_path(model: str | Path) -> Path:
    """Return the weights file of ``model`` (a directory or the file itself)."""
    path = Path(model)
    return path / WEIGHTS_NAME if path.is_dir() else path


def average_state_dicts(states: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Return the element-wise mean of several state dicts.

    Args:
        states: State dicts with identical keys and tensor shapes.

    Returns:
        The averaged state dict, with the dtypes of the first input.

    Raises:
        ValueError: If no state is given or the keys differ.
    """
    if not states:
        raise ValueError("at least one model is required")
    reference = states[0]
    for state in states[1:]:
        if state.keys() != reference.keys():
            raise ValueError("models have different parameter names")
    return {
        name: (sum(state[name].float() for state in states) / len(states))
        .to(reference[name].dtype).contiguous()
        for name in reference
    }


def make_soup(models: Sequence[str | Path], out: str | Path) -> List[str]:
    """Average ``models`` and save the result in directory ``out``.

    Returns:
        The list of errors found by the official submission checks (empty if valid).
    """
    states = [load_file(str(weights_path(model))) for model in models]
    out_file = Path(out) / WEIGHTS_NAME
    out_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(average_state_dicts(states), str(out_file))
    return check_safetensors_file(out_file)


def main(argv: List[str] | None = None) -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="model directories to average")
    p.add_argument("--out", required=True, help="output model directory")
    args = p.parse_args(argv)
    errors = make_soup(args.models, args.out)
    print("checks:", errors or "OK")


if __name__ == "__main__":
    main()
