# Write-up: Claudio Camolese (billyth10)

## Summary

I post-trained the base ChessGPT with on-policy distillation from a small search teacher. The model plays games with the official inference rule (greedy top-3, random fallback) against the engine levels 1–3, against the base model and against itself. Every position it visits gets a value for each legal move, computed by a shallow alpha-beta search that uses the evaluation function of the provided engine. The model is then trained to rank moves like the teacher, with a mix of a mode-seeking distillation loss (reverse KL), a margin loss that pushes blunders below good moves, and legality terms. I repeated this loop for about fifteen rounds, each time collecting new games with the current model, and I averaged the weights of models from the same lineage ("model soup") to build each new starting point. The submitted file is one such average. On five sets of 200 held-out openings it scores P = 0.264 (L1 0.400, L2 0.237, L3 0.154) against P ≈ 0.083 for the base model, and it scores 0.59 in direct games against the base model.

## Method

### Data

All training positions come from games played by the current student, never from human games.

- **Games against the engine (on-policy, DAgger style).** The student plays levels 1, 2 and 3 (and sometimes the base model) from book openings, with the official move rule. With a small probability (0.1–0.2) the teacher's move is played instead, to reach slightly better positions. 4,000–12,000 games per round.
- **Self-play.** The student plays itself with the official rule, with 10–15% of the moves sampled from its own distribution over legal moves for diversity. 16,000–32,000 games per round. Self-play needs no engine moves, so it is cheap; it helped mostly in direct games against other models.
- **Labels.** For every position (both sides to move), each legal move a gets a value Q(a) in centipawns relative to the best move (best = 0, clipped at −800). Q comes from a depth-2 search with quiescence on the engine's own evaluation: for each of our moves, the best engine reply is found and evaluated. A move that lets the opponent repeat a position is valued as a draw (0). I also tried a selective depth-3 labeller.
- **Held-out openings.** The openings of the seeds I use for evaluation (777, 4242, 9001, and later 2027, 31337, 555) are excluded from data collection.

In total the pipeline produced roughly 300k labelled games. Each round trains on the newest on-policy games (counted twice) mixed with a few older sets.

### Objectives

The loss is a weighted sum, computed at every labelled ply:

- **Soft cross-entropy** to the target p(a) ∝ p_base(a) · exp(Q(a)/τ) over legal moves, τ = 30 cp. This target is the solution of max E[Q] − τ·KL(π ‖ base): it removes blunders but keeps the preferences of the base model. Weight 1.0 at first, 0.3 in the last rounds.
- **Reverse KL** KL(student ‖ softmax(Q/τ)), with both distributions restricted to the labelled legal moves. This is mode-seeking: it only asks the student to put its mass on *some* good move, which matches greedy inference better than cross-entropy. Weight 0.3, then 1.0.
- **Hinge (margin) loss**: the best logit among bad moves (Q ≤ −200) must be at least 1 below the best logit among good moves (Q > −100). Weight 3. A second hinge asks the best good move to also beat every illegal token (weight 0.5–1).
- **Blunder loss**: −log(1 − Σ p(a) over moves with Q ≤ −200). Weight 1.
- **Legality loss**: −log Σ p(a) over legal moves. Weight 0.2, then 1.0.
- A small KL to the base model on unlabelled plies, and a small cross-entropy on the opponent's moves.

### Algorithm and hyper-parameters

- First phase (from the base model): AdamW, learning rate 3e-4, cosine schedule, batch of 32 games, 10 epochs over all data collected so far (up to ~96k steps).
- Later rounds (fine-tuning the previous candidate): learning rate 1e-4, 4 epochs, 200 warm-up steps, EMA of the weights with decay 0.999; the EMA weights are the output.
- **Weight averaging.** After each round I average (uniformly) the weights of the previous candidate and the new fine-tuned models. All of them descend from the base checkpoint through the same chain, so they stay in the same basin and the average is a valid ChessGPT. The average was more robust than any single run: a single run is often better against the engine but weaker against other models, and the average recovers both.
- **Selection.** A new candidate replaces the old one only if it has a higher P on (almost) all evaluation seeds and is not weaker in direct games against the base model. Each evaluation uses the official `evaluate_vs_engine` with 200 openings × 2 colours × 3 levels, plus 400 direct games against the base model. The noise of P for one seed is about ±0.007.

The submitted model is the uniform average of the previous candidate and one fine-tuned model that used a stronger legality loss.

### Compute

One workstation with 24 CPU cores and an RTX 5090 shared with another project. Data collection and labelling run on CPU (8 workers): about 30–60 minutes for 8,000 engine games or 20,000 self-play games. A fine-tuning round takes about 15 minutes on the GPU; the long runs from the base model take a few hours. An evaluation on one seed takes about 6 minutes. The final pipeline ran for about three days.

## Results

Official evaluation code, 200 openings per seed, both colours (400 games per level). The seeds were held out from training but were used to select between candidates, so the numbers are slightly optimistic.

| Model | L1 | L2 | L3 | P | vs base |
|---|---|---|---|---|---|
| Base model (seed 4242) | 0.154 | 0.065 | 0.029 | 0.083 | — |
| First model with hinge loss (seed 4242) | 0.298 | 0.176 | 0.085 | 0.186 | 0.554 |
| Submitted model (mean of 5 seeds) | 0.400 | 0.237 | 0.154 | **0.264** | 0.594 |

Submitted model per seed (4242 / 9001 / 2027 / 31337 / 555): P = 0.263 / 0.272 / 0.263 / 0.258 / 0.261. Legal move within the top 3: 96.7% (base: 97.0%).

Where the gains came from, in order:

| Step | P |
|---|---|
| Base | 0.08 |
| Soft target base·exp(Q/τ) on on-policy games | 0.12–0.15 |
| + hinge loss on good/bad moves, more data | 0.19–0.21 |
| + weight averaging, more rounds | 0.22–0.23 |
| + reverse KL, EMA | 0.24–0.25 |
| + reverse KL as the main loss (cross-entropy at 0.3) | 0.26 |

Most of the score against the engine comes from draws by repetition, not from wins: the engine ignores repetitions, so a model that stops blundering early can often hold a repetition even when it is behind. Wins are rare (about 8 of 400 games at level 1, almost none at levels 2–3).

## What did not work

- **Imitating one teacher move.** DAgger with a hard target (the single best move of a depth-3 search) gave no gain (P 0.085). The same happened earlier with supervised fine-tuning on filtered Lichess games and on Stockfish moves. The value of *all* moves was needed.
- **Policy-gradient RL.** PPO against the engine, with sparse and with dense (material) rewards, GAE and an opening curriculum, did not beat the base model in my runs. DPO on (good, bad) pairs did not transfer either. In hindsight these early runs used very small learning rates (1e-5) and barely moved the weights.
- **Deeper labels.** Depth-3 labels did not improve over depth-2. A loss audit showed that about 80% of the lost games contain a mistake that depth 2 already sees.
- **Fixing repetition draws.** The model draws about 70% of its games against other models by repetition, even when it is ahead. The labels already mark the repeating move as bad in 97% of those cases; training only on these positions destroyed the play against the engine (P 0.14), and adding them to the mix changed nothing.
- **Pure cross-entropy and more data.** A diagnostic on held-out games showed that soft cross-entropy makes the greedy move *worse* (regret 77 → 90 cp), even with 40k games: the model memorises games, since the move history identifies the game. Only the reverse KL improved the greedy move.
- **Reverse KL alone or too strong.** It lowers legality (legal top-3 0.937 with weight 2), so it needs the legality loss.
- **Dropout during fine-tuning** (0.1) against memorisation: much worse (regret 76 → 92 cp).
- **Auxiliary board-state head** (64 squares × 13 classes from the hidden state, used only in training, never saved): no measurable effect.
- **Up-weighting forced positions.** Half of the random fallback moves happen when the model is in check (18% fallback rate in check against 1.7% otherwise), and games with a fallback score much lower. Giving more weight to positions with at most 8 legal moves raised legality (96.7% → 97.3%) but not P, and it weakened the model against the base.

The main limit I found is board tracking: the legality of the top move falls from 0.96 before ply 40 to about 0.77 after ply 80, and the regret triples. An oracle that plays argmax of log p_base + Q/τ scores P ≈ 0.63, so the target is good; the 1M-parameter student, which reads only the move list, cannot follow it in long games. After P ≈ 0.26 every new round moved the score by less than the evaluation noise.

## Use of AI tools

I used AI coding agents (mainly Claude Code) throughout the project: to write the training, data-collection, labelling and diagnostic scripts in `posttrain/`, to launch and monitor the experiments, to search the literature (on-policy distillation / GKD, model soups, searchless chess, state tracking in chess language models), and to keep an experiment diary. The decisions on what to try were made in discussion with the agent. This write-up was drafted from that diary with the help of the agent and then reviewed by me. The official `chess_hw` package and the evaluation and submission scripts were not modified.
