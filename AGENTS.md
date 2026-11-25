# Project instructions

- Read `README.md` for the layout and `DIARY.md` for the history before project work.
  Update the diary whenever code, experiments or findings change. Separate measured
  results from hypotheses.
- `final_model/` is the submitted checkpoint. Do not overwrite it or `base_model/`.
- Keep the provided `chess_hw/` package and the official `evaluate.py`, `submit.py`,
  `app.py` and `examples/` unchanged. Pipeline code belongs in `posttrain/`.
- Every model must descend from `base_model` by training alone. Save only the official
  `ChessGPT` state dict (finite float32) and validate it with
  `chess_hw.checks.check_safetensors_file`.
- Log every training run and evaluation to Weights & Biases.
- Store datasets, checkpoints, caches and logs under `data2/` (not versioned).
- Never collect training games from the openings of the evaluation seeds
  (`posttrain.paths.DEV_SEEDS`).
- Compare candidates on the same held-out seeds with both colours. Report the score
  against engine levels 1–3 and the direct score against `base_model` separately.
- Public functions have docstrings and type hints. Run
  `python -m unittest discover -s tests -t .` before committing.
- The professor asks for a personally written final write-up.
