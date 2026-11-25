# Chess post-training: `final_model`

Post-training of a 1M-parameter chess language model (ChessGPT: 4 layers, 128
dimensions, one token per move) for the LLM course 2026 homework. The assignment and
its rules are in [HOMEWORK.md](HOMEWORK.md).

The model reads the moves of the game so far and does **one forward pass**. The
highest-scoring token is played if it is a legal move; otherwise the second, then the
third; otherwise a random legal move is played. Only the weights can change.

[`final_model/`](final_model) is the submitted checkpoint. It was obtained from
[`base_model/`](base_model) by fine-tuning alone, with on-policy distillation from a
shallow search teacher.

## Results

Official evaluation code, 200 held-out openings per seed, both colours (400 games per
engine level). `P` is the mean score against engine levels 1–3.

| Model | Level 1 | Level 2 | Level 3 | **P** | Score vs `base_model` |
|---|---|---|---|---|---|
| `base_model` (seed 4242) | 0.154 | 0.065 | 0.029 | 0.083 | — |
| **`final_model`** (mean of 5 seeds) | 0.400 | 0.237 | 0.154 | **0.264** | 0.594 |

`final_model` per seed (4242 / 9001 / 2027 / 31337 / 555): P = 0.263 / 0.272 / 0.263 /
0.258 / 0.261. One seed has a noise of about ±0.007. The seeds were held out from
training but were used to choose between candidates.

## Games played by `final_model`

All games below are real evaluation games. `final_model` sits at the bottom of each
board. The last move is highlighted in yellow and a checked king in red. To redraw
them, see [Rendering games](#rendering-games).

### Win against engine level 1 (White, back-rank mate)

<table>
<tr>
<td><img src="docs/games/win_vs_level1/ply014.svg" width="205"></td>
<td><img src="docs/games/win_vs_level1/ply026.svg" width="205"></td>
<td><img src="docs/games/win_vs_level1/ply036.svg" width="205"></td>
<td><img src="docs/games/win_vs_level1/ply041.svg" width="205"></td>
</tr>
<tr>
<td align="center">after 7…Bc5+</td>
<td align="center">after 13…Rfe8</td>
<td align="center">after 18…Qxe2</td>
<td align="center">21. Rxe8# — 1-0</td>
</tr>
</table>

The engine takes material and overlooks its weak back rank.

`1. e4 e5 2. f3 Nc6 3. g3 Nf6 4. Ne2 d5 5. exd5 Nxd5 6. Bg2 Be6 7. O-O Bc5+ 8. Kh1 O-O
9. d3 Qd6 10. Nd2 Rad8 11. Ne4 Qe7 12. Nxc5 Qxc5 13. c3 Rfe8 14. f4 a6 15. fxe5 Nxe5
16. d4 Qd6 17. dxe5 Qxe5 18. Qa4 Qxe2 19. Rd1 Nxc3 20. Rxd8 Nxa4 21. Rxe8#`

### Win against `base_model` (Black)

<table>
<tr>
<td><img src="docs/games/win_vs_base/ply016.svg" width="205"></td>
<td><img src="docs/games/win_vs_base/ply030.svg" width="205"></td>
<td><img src="docs/games/win_vs_base/ply044.svg" width="205"></td>
<td><img src="docs/games/win_vs_base/ply050.svg" width="205"></td>
</tr>
<tr>
<td align="center">after 8…Nd5</td>
<td align="center">after 15…e5</td>
<td align="center">after 22…Kg7</td>
<td align="center">25…Qxd1# — 0-1</td>
</tr>
</table>

`1. e4 g6 2. b3 Bg7 3. Nc3 b5 4. Bb2 b4 5. Nce2 Bxb2 6. Rb1 Ba3 7. Nf3 Nf6 8. e5 Nd5
9. c4 Nc3 10. Nxc3 bxc3 11. dxc3 Nc6 12. Bd3 O-O 13. O-O d6 14. exd6 cxd6 15. Re1 e5
16. Be4 Rb8 17. Bxc6 Be6 18. Qd5 Bxd5 19. cxd5 f5 20. Ng5 Rf6 21. Ne6 Rxe6 22. dxe6 Kg7
23. Rbd1 h6 24. Rxd6 Qxd6 25. Rd1 Qxd1#`

### Draw against engine level 3 (Black, threefold repetition)

<table>
<tr>
<td><img src="docs/games/draw_vs_level3/ply016.svg" width="205"></td>
<td><img src="docs/games/draw_vs_level3/ply032.svg" width="205"></td>
<td><img src="docs/games/draw_vs_level3/ply048.svg" width="205"></td>
<td><img src="docs/games/draw_vs_level3/ply056.svg" width="205"></td>
</tr>
<tr>
<td align="center">after 8…Nxe5</td>
<td align="center">after 16…Re8</td>
<td align="center">after 24…Rc8</td>
<td align="center">28…Rc8 — ½-½</td>
</tr>
</table>

This is the typical result against the stronger levels: the model is behind in
material, but it stops blundering and holds a repetition. The engine does not know
about repetitions, so most of the score against it comes from such draws and not
from wins.

`1. e4 Nf6 2. Nf3 Nxe4 3. Ne5 Nf6 4. Bc4 e6 5. Nc3 d5 6. Bb5+ c6 7. Ba4 Nbd7 8. d4 Nxe5
9. dxe5 Nd7 10. Bf4 Be7 11. Bb3 O-O 12. Qg4 g6 13. Rd1 c5 14. O-O c4 15. Ba4 Nc5
16. Bh6 Re8 17. Bxe8 Qxe8 18. Be3 Nd7 19. Bd4 a6 20. Rfe1 b5 21. a3 Bb7 22. Qf3 Rc8
23. Ne2 Ra8 24. Bc3 Rc8 25. Nd4 Nc5 26. Ba5 Nd7 27. Bc3 Ra8 28. Ba5 Rc8`

## Method

One round has four steps ([`scripts/run_round.sh`](scripts/run_round.sh)):

1. **Collect** ([`posttrain/collect.py`](posttrain/collect.py)). The current model
   plays the engine levels 1–3, the base model and itself with the official move
   rule. Openings used for evaluation are never used here.
2. **Label** ([`posttrain/teacher.py`](posttrain/teacher.py)). Every legal move of
   every visited position gets a value `Q` in centipawns from a depth-2 alpha-beta
   search on the engine's own evaluation. The best move has `Q = 0`. A move that
   lets the opponent repeat a position is valued as a draw.
3. **Train** ([`posttrain/train.py`](posttrain/train.py)). The model is fine-tuned on
   whole games with a weighted sum of losses:

   | Loss | Purpose | Weight |
   |---|---|---|
   | reverse KL to `softmax(Q/τ)` | put the mass on *some* good move (mode-seeking) | 1.0 |
   | cross-entropy to `p_base · exp(Q/τ)` | remove blunders, keep the base preferences | 0.3 |
   | hinge, good vs bad moves | every blunder at least 1 logit below a good move | 3.0 |
   | hinge, good vs illegal tokens | keep the top move legal | 0.5 |
   | blunder mass | `-log(1 − p(bad moves))` | 1.0 |
   | legality | `-log p(legal moves)` | 1.0 |
   | engine-move cross-entropy, KL to base | auxiliary / regularisation | 0.3 / 0.05 |

   AdamW, learning rate 1e-4, 4 epochs, batches of 32 games, cosine schedule, and an
   exponential moving average of the weights (decay 0.999) as output.
4. **Average** ([`posttrain/soup.py`](posttrain/soup.py)). The weights of the current
   model and of the new fine-tuned models are averaged. A single run is often
   stronger against the engine but weaker against other models; the average keeps
   both. The average replaces the current model only if it is better on (almost) all
   held-out seeds and not weaker against the base model.

### Lineage of `final_model`

Every model descends from `base_model`. Each row is the uniform weight average of the
previous row and the listed fine-tuned models.

| Stage | Built from | P (seed 4242 / 9001) |
|---|---|---|
| 1 | two 10-epoch runs from `base_model` (hinge losses, lr 3e-4) | 0.219 / 0.210 |
| 2 | stage 1 + one fine-tune on new data | 0.225 / 0.227 |
| 3 | stage 2 + two fine-tunes with reverse KL (0.3) and weight EMA | 0.235 / 0.247 |
| 4 | stage 3 + two fine-tunes with reverse KL 0.3 and 1.0 | 0.242 / 0.255 |
| 5 | stage 4 + one fine-tune with reverse KL 1.0, cross-entropy 0.3 | 0.250 / 0.262 |
| **`final_model`** | stage 5 + one fine-tune with legality weight 1.0 | **0.263 / 0.272** |

The full account, with what did not work, is in [WRITEUP.md](WRITEUP.md). The
day-by-day log (in Italian) is in [DIARY.md](DIARY.md); it also describes earlier
experiments whose code is no longer part of this repository.

## Repository layout

```
final_model/         submitted weights (model.safetensors)
base_model/          pre-trained weights of the homework (unchanged)
posttrain/           the post-training pipeline
  teacher.py           value labels from alpha-beta search
  collect.py           on-policy and self-play game generation
  train.py             losses and fine-tuning loop
  soup.py              weight averaging
  dev_eval.py          held-out evaluation (official match code) + W&B logging
  diagnostics.py       move quality by game phase, fallback analysis
  render_games.py      SVG board snapshots of a game
  paths.py             locations and shared constants
scripts/run_round.sh one complete round: collect, train, average, evaluate
tests/               unit tests
docs/games/          board snapshots shown above
chess_hw/, evaluate.py, submit.py, examples/, app.py
                     official homework code (unchanged)
WRITEUP.md           method and results
DIARY.md             experiment log
```

## Usage

Setup (Python ≥ 3.10, [uv](https://docs.astral.sh/uv/), git-lfs for the weights):

```bash
git lfs install && git lfs pull
uv sync
```

`pyproject.toml` pins the homework's torch build. A recent GPU can need a newer
torch; the commands below then use the Python of that environment.

Evaluate `final_model` with the official script:

```bash
uv run evaluate.py --model final_model --levels 1 2 3 --n_openings 200 --seed 4242
```

Evaluate with a direct match against the base model (results in `data2/results/dev/`):

```bash
uv run python -m posttrain.dev_eval --model final_model --name final --seed 4242 --vs base_model --no_wandb
```

Run one more post-training round from `final_model`:

```bash
scripts/run_round.sh final_model r20
```

Or step by step:

```bash
uv run python -m posttrain.collect --student final_model --opponents 1,2,3 --games 8000 \
    --label_both --round_seed r20-engine --out data2/datasets/r20/engine.pkl
uv run python -m posttrain.train --init final_model --data data2/datasets/r20/engine.pkl \
    --out data2/checkpoints/r20/finetuned
uv run python -m posttrain.soup --models final_model data2/checkpoints/r20/finetuned \
    --out data2/checkpoints/r20/soup
```

Training logs to Weights & Biases (`WANDB_MODE=offline` to disable the upload).
Datasets, checkpoints and logs go to `data2/`, which is not versioned.

Diagnostics on a labelled dataset:

```bash
uv run python -m posttrain.diagnostics by-ply   --model final_model --data data2/datasets/r20/engine.pkl
uv run python -m posttrain.diagnostics fallback --model final_model --data data2/datasets/r20/engine.pkl
```

### Rendering games

```bash
uv run python -m posttrain.render_games --model final_model --opponent 1 --seed 9001 \
    --opening 14543 --color white --plies 14,26,36,-1 --out docs/games/win_vs_level1
uv run python -m posttrain.render_games --model final_model --opponent base_model \
    --opening 25813 --color black --plies 16,30,44,-1 --out docs/games/win_vs_base
uv run python -m posttrain.render_games --model final_model --opponent 3 --seed 9001 \
    --opening 26362 --color black --plies 16,32,48,-1 --out docs/games/draw_vs_level3
```

Games are deterministic for a given model, opponent, seed, opening and colour.

### Tests

```bash
uv run python -m unittest discover -s tests -t .
```

## Known limits

- **Board tracking.** The model sees only the move list. The legality of its top move
  falls from 0.96 before ply 40 to about 0.75 after ply 80, and its mean regret
  triples.
- **Checks.** Half of the random fallback moves happen when the model is in check.
- **Repetitions.** About 70% of the games against other models are draws by
  repetition, even when the model is ahead.

## Credits

Homework, base model, engine and evaluation code: LLM course 2026 (see
[HOMEWORK.md](HOMEWORK.md)). Board images are drawn with
[python-chess](https://python-chess.readthedocs.io/).
