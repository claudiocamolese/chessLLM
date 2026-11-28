# Write-up: Claudio Camolese (claudiocamolese)

## Summary

I fine-tuned ChessGPT on its own games using a search teacher that scores every legal move. The final model combines distillation, move ranking, legality penalties and weight averaging. Its mean score against engine levels 1–3 rose from 0.083 for the base model to 0.263. Across five development seeds used for model selection, it averaged 0.264 against the engine and scored 0.594 in separate games against the base model. Each seed used 200 openings played with both colours.

## Method

- **Data** — I collected games from the opening book against engine levels 1–3, the base model and through self-play. During collection, occasional teacher moves and sampling in self-play added variety. The teacher used mainly depth-2 search with quiescence to score every legal move relative to the best one. Later rounds mixed fresh games with earlier collections. The collector explicitly reserved openings for three seeds.
- **Objectives** — The final fine-tune used reverse KL to the teacher over legal moves (weight 1.0) and soft cross-entropy to a target combining the teacher values with the frozen base model's probabilities (0.3). Margin losses ranked good moves above blunders and illegal tokens (3.0 and 0.5). I also penalised probability on blunders (1.0) and rewarded probability on legal moves (1.0), with auxiliary imitation of engine moves (0.3) and KL to the base on unlabelled positions (0.05).
- **Algorithm and hyperparameters** — AdamW with batches of 32 games and cosine learning-rate decay. Early runs from the base used ten epochs at `3e-4` (up to about 96,000 updates). Later fine-tunes used four epochs at `1e-4`, 200 warm-up steps and weight EMA with decay 0.999. `final_model` is the 50/50 weight average of the previous candidate and a fine-tune with a higher legality weight.
- **Compute** — Collection and labelling ran on CPU, usually with eight workers. Later fine-tunes took about 15 minutes on an RTX 5090. The longest runs from the base took several hours.

## What did not work

- Imitating only the teacher's best move or increasing search depth produced little improvement. Scoring all legal moves gave the student more information about which mistakes to avoid.
- PPO, DPO and supervised fine-tuning on human games or Stockfish moves did not yield consistent gains across the engine and direct match scores.
- Soft cross-entropy alone increased validation move regret. Reverse KL with a legality loss worked better in that diagnostic. Giving extra weight to positions with few legal moves improved legality but reduced the direct score against the base.

## Use of AI tools

I used Claude Code to help implement methods from the literature and maintain the experiment diary.
