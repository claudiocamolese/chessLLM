"""Fine-tuning on labelled games.

Every game is one training sequence. At each labelled ply the model's next-move
logits are trained with a weighted sum of the losses below (``Q`` is the teacher
value relative to the best move, so ``Q <= 0``):

=================== ============================================================
loss                 meaning
=================== ============================================================
``soft_ce``          cross-entropy to ``p_base * exp(Q / tau)`` over legal moves
``reverse_kl``       ``KL(student || softmax(Q / tau))`` over the labelled moves
``hinge``            best bad move at least ``margin`` below the best good move
``hinge_illegal``    best illegal token at least ``margin`` below the best good move
``blunder``          ``-log(1 - probability mass on bad moves)``
``legality``         ``-log(probability mass on legal moves)``
``opponent_ce``      cross-entropy on the engine opponent's moves
``kl_base``          ``KL(base || student)`` on plies without value labels
=================== ============================================================

The default arguments are the recipe of the last fine-tuning rounds of
``final_model``. Extra modules are never added to the model: the saved file is a
plain ``ChessGPT`` state dict that passes the official checks.

Example::

    python -m posttrain.train --init final_model --out data2/checkpoints/next \\
        --data data2/datasets/eng/r0.pkl,data2/datasets/selfplay/sp0.pkl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from chess_hw import load_model, save_model
from chess_hw.checks import check_safetensors_file
from chess_hw.play import TOKENIZER
from posttrain.collect import GameRecord
from posttrain.paths import BASE_MODEL, DATA, VOCAB_SIZE

#: ``kind`` codes of hard targets in a game record.
KIND_STUDENT, KIND_OPPONENT = 1, 2


@dataclass
class Batch:
    """A padded batch of games. ``B`` games, ``T`` plies, ``V`` vocabulary tokens.

    Position ``t`` of a sequence holds the token that precedes move ``t`` (BOS for
    ``t = 0``), so the logits at position ``t`` predict move ``t``.
    """

    ids: torch.Tensor     # (B, T) long: input tokens
    target: torch.Tensor  # (B, T) long: hard target token, -100 where absent
    kind: torch.Tensor    # (B, T) long: KIND_STUDENT, KIND_OPPONENT or 0
    legal: torch.Tensor   # (B, T, V) bool: legal-move tokens
    valid: torch.Tensor   # (B, T) bool: real (non-padding) plies
    q: torch.Tensor       # (B, T, V) float: Q - max Q, -inf where unlabelled

    @property
    def labelled(self) -> torch.Tensor:
        """(B, T) bool mask of the plies that have value labels."""
        return torch.isfinite(self.q).any(-1)


def make_batch(games: Sequence[GameRecord], device: str | torch.device) -> Batch:
    """Build a :class:`Batch` from game records.

    The per-ply legal sets and value labels are stored sparsely. They are gathered
    into index lists on the CPU and scattered into dense tensors on ``device``.
    """
    n_games = len(games)
    n_plies = max(len(g["moves"]) for g in games)
    ids = torch.zeros(n_games, n_plies, dtype=torch.long)
    target = torch.full((n_games, n_plies), -100, dtype=torch.long)
    kind = torch.zeros(n_games, n_plies, dtype=torch.long)
    legal_b, legal_t, legal_v = [], [], []
    q_b, q_t, q_v, q_values = [], [], [], []
    for b, game in enumerate(games):
        n = len(game["moves"])
        tokens = TOKENIZER.encode(game["moves"])  # BOS + moves
        ids[b, :n] = torch.tensor(tokens[:n])
        for ply, token_ids in game["legals"].items():
            legal_b.append(np.full(len(token_ids), b))
            legal_t.append(np.full(len(token_ids), ply))
            legal_v.append(token_ids)
        for ply, (token_ids, regrets) in game.get("soft", {}).items():
            q_b.append(np.full(len(token_ids), b))
            q_t.append(np.full(len(token_ids), ply))
            q_v.append(token_ids)
            q_values.append(regrets)
        for ply, token_id in game["labels"].items():
            target[b, ply] = token_id
            kind[b, ply] = game["kinds"][ply]

    def to_device(chunks: List[np.ndarray], dtype: type) -> torch.Tensor:
        if not chunks:
            return torch.zeros(0, dtype=torch.long, device=device)
        return torch.from_numpy(np.concatenate(chunks).astype(dtype)).to(device)

    legal = torch.zeros(n_games, n_plies, VOCAB_SIZE, dtype=torch.bool, device=device)
    legal[to_device(legal_b, np.int64), to_device(legal_t, np.int64), to_device(legal_v, np.int64)] = True
    q = torch.full((n_games, n_plies, VOCAB_SIZE), float("-inf"), device=device)
    if q_b:
        q[to_device(q_b, np.int64), to_device(q_t, np.int64), to_device(q_v, np.int64)] = \
            to_device(q_values, np.float32)
    return Batch(ids.to(device), target.to(device), kind.to(device), legal, legal.any(-1), q)


# --------------------------------------------------------------------------- losses
# Each loss takes tensors restricted to the N labelled plies: logits / log-probs of
# shape (N, V) and Q of shape (N, V) with -inf at unlabelled tokens.

def _mean(x: torch.Tensor) -> torch.Tensor:
    """Mean that returns 0 (with a graph) for an empty tensor."""
    return x.sum() / max(x.numel(), 1)


def soft_cross_entropy(log_probs: torch.Tensor, base_log_probs: torch.Tensor,
                       q: torch.Tensor, tau: float) -> torch.Tensor:
    """Cross-entropy to the target ``p_base(a) * exp(Q(a) / tau)`` over labelled moves.

    This target solves ``max_pi E[Q] - tau * KL(pi || base)``: it removes the
    blunders but keeps the move preferences of the base model.
    """
    target_log = F.log_softmax(base_log_probs + q / tau, -1)
    labelled = torch.isfinite(target_log)
    return _mean(-(target_log.exp() * log_probs.masked_fill(~labelled, 0)).sum(-1))


def reverse_kl(logits: torch.Tensor, q: torch.Tensor, tau: float) -> torch.Tensor:
    """``KL(student || softmax(Q / tau))``, both normalised over the labelled moves.

    The reverse direction is mode-seeking: the student is only asked to put its
    mass on some good move, which matches greedy decoding better than the
    mass-covering cross-entropy.
    """
    labelled = torch.isfinite(q)
    student_log = F.log_softmax(logits.masked_fill(~labelled, float("-inf")), -1)
    teacher_log = F.log_softmax((q / tau).masked_fill(~labelled, float("-inf")), -1)
    difference = student_log.masked_fill(~labelled, 0) - teacher_log.masked_fill(~labelled, 0)
    return _mean((student_log.exp() * difference).sum(-1))


def _best_logit(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Largest logit among the tokens selected by ``mask`` (-inf if none)."""
    return logits.masked_fill(~mask, float("-inf")).max(-1).values


def hinge_loss(logits: torch.Tensor, q: torch.Tensor, good_margin: float,
               bad_margin: float, margin: float) -> torch.Tensor:
    """Margin loss between good moves (``Q > -good_margin``) and bad moves (``Q <= -bad_margin``).

    Only plies that have at least one good and one bad move contribute.
    """
    good = torch.isfinite(q) & (q > -good_margin)
    bad = torch.isfinite(q) & (q <= -bad_margin)
    usable = good.any(-1) & bad.any(-1)
    violation = F.relu(_best_logit(logits, bad) - _best_logit(logits, good) + margin)
    return _mean(violation[usable])


def hinge_illegal_loss(logits: torch.Tensor, q: torch.Tensor, legal: torch.Tensor,
                       good_margin: float, margin: float) -> torch.Tensor:
    """Margin loss between the best good move and the best illegal token.

    The plain hinge loss moves logits without regard to legality and so raises the
    rate of random fallback moves; this term restores the legality of the top move.
    """
    good = torch.isfinite(q) & (q > -good_margin)
    usable = good.any(-1)
    violation = F.relu(_best_logit(logits, ~legal) - _best_logit(logits, good) + margin)
    return _mean(violation[usable])


def blunder_loss(log_probs: torch.Tensor, q: torch.Tensor, bad_margin: float) -> torch.Tensor:
    """``-log(1 - p_bad)`` where ``p_bad`` is the probability mass on bad moves."""
    bad = torch.isfinite(q) & (q <= -bad_margin)
    p_bad = log_probs.masked_fill(~bad, float("-inf")).logsumexp(-1).exp().clamp(max=1 - 1e-6)
    return -torch.log1p(-p_bad).mean()


def legality_loss(log_probs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """``-log`` of the probability mass on legal moves; inputs are (N, V)."""
    return _mean(-torch.logsumexp(log_probs.masked_fill(~legal, -1e9), -1))


def compute_losses(logits: torch.Tensor, base_log_probs: torch.Tensor, batch: Batch,
                   args: argparse.Namespace) -> Dict[str, torch.Tensor]:
    """Compute every loss term for one batch.

    Args:
        logits: (B, T, V) student logits.
        base_log_probs: (B, T, V) log-probabilities of the frozen base model.
        batch: The batch that produced ``logits``.
        args: Training arguments (temperatures, margins and weights).

    Returns:
        A dictionary of scalar loss terms plus ``"total"``, their weighted sum.
    """
    zero = logits.sum() * 0
    log_probs = F.log_softmax(logits, -1)
    labelled = batch.labelled
    student_turn = batch.kind == KIND_STUDENT
    opponent_turn = batch.kind == KIND_OPPONENT
    terms = {name: zero for name in
             ("soft_ce", "reverse_kl", "hinge", "hinge_illegal", "blunder", "opponent_ce", "kl_base")}

    if labelled.any():
        z, lp, q = logits[labelled], log_probs[labelled], batch.q[labelled]
        terms["soft_ce"] = soft_cross_entropy(lp, base_log_probs[labelled], q, args.tau)
        if args.w_rkl > 0:
            terms["reverse_kl"] = reverse_kl(z, q, args.rkl_tau)
        if args.w_hinge > 0:
            terms["hinge"] = hinge_loss(z, q, args.good_margin, args.bad_margin, args.hinge_margin)
        if args.w_hinge_illegal > 0:
            terms["hinge_illegal"] = hinge_illegal_loss(z, q, batch.legal[labelled],
                                                        args.good_margin, args.hinge_margin)
        if args.w_blunder > 0:
            terms["blunder"] = blunder_loss(lp, q, args.bad_margin)
    elif student_turn.any():
        # Data without value labels: imitate the teacher's move.
        terms["soft_ce"] = F.nll_loss(log_probs[student_turn], batch.target[student_turn])

    if opponent_turn.any():
        terms["opponent_ce"] = F.nll_loss(log_probs[opponent_turn], batch.target[opponent_turn])
    terms["legality"] = legality_loss(log_probs[batch.valid], batch.legal[batch.valid])
    unlabelled = batch.valid & ~labelled
    if unlabelled.any():
        kl = (base_log_probs.exp() * (base_log_probs - log_probs)).sum(-1)
        terms["kl_base"] = kl[unlabelled].mean()

    terms["total"] = (args.w_ce * terms["soft_ce"] + args.w_rkl * terms["reverse_kl"]
                      + args.w_hinge * terms["hinge"] + args.w_hinge_illegal * terms["hinge_illegal"]
                      + args.w_blunder * terms["blunder"] + args.w_leg * terms["legality"]
                      + args.w_opp * terms["opponent_ce"] + args.w_kl * terms["kl_base"])
    return terms


# --------------------------------------------------------------------------- data

def load_games(paths: Sequence[str]) -> List[GameRecord]:
    """Load and concatenate datasets.

    A path that appears several times (to give a dataset more weight) is read once;
    its games are referenced again, not copied.
    """
    cache: Dict[str, List[GameRecord]] = {}
    games: List[GameRecord] = []
    for path in paths:
        if path not in cache:
            with open(path, "rb") as f:
                cache[path] = pickle.load(f)
        games.extend(cache[path])
    return games


def count_games(paths: Sequence[str]) -> int:
    """Return the total number of games of ``paths`` (repetitions included).

    Counts are cached on disk, keyed by path and modification time, so that the
    streaming mode does not need to load every file before training starts.
    """
    cache_file = DATA / "cache" / "game_counts.json"
    counts = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    for path in dict.fromkeys(paths):
        key = f"{path}:{os.path.getmtime(path)}"
        if key not in counts:
            counts[key] = len(load_games([path]))
        counts[path] = counts[key]
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(counts))
    return sum(counts[path] for path in paths)


class GameSource:
    """Shuffled games for each epoch, fully in memory or streamed from disk.

    With ``stream = 0`` all datasets are loaded once. With ``stream = k`` only ``k``
    dataset files are in memory at a time: the file order is shuffled each epoch and
    the games are shuffled inside each group of ``k`` files. This keeps the memory
    use low at the price of a weaker shuffle.
    """

    def __init__(self, paths: Sequence[str], stream: int, rng: random.Random) -> None:
        self.paths = list(paths)
        self.stream = stream
        self.rng = rng
        self._games = None if stream else load_games(self.paths)
        self.n_games = count_games(self.paths) if stream else len(self._games)

    def epoch(self) -> Iterator[List[GameRecord]]:
        """Yield the games of one epoch in one or more shuffled chunks."""
        if self._games is not None:
            self.rng.shuffle(self._games)
            yield self._games
            return
        order = self.paths[:]
        self.rng.shuffle(order)
        for start in range(0, len(order), self.stream):
            chunk = load_games(order[start:start + self.stream])
            self.rng.shuffle(chunk)
            yield chunk
            del chunk


# --------------------------------------------------------------------------- training

class WeightEMA:
    """Exponential moving average of a model's floating-point weights."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        """Move the average one step towards the current weights."""
        for name, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                self.shadow[name].mul_(self.decay).add_(value.float(), alpha=1 - self.decay)
            else:
                self.shadow[name].copy_(value)

    def copy_to(self, model: torch.nn.Module) -> None:
        """Load the averaged weights into ``model``."""
        state = model.state_dict()
        model.load_state_dict({k: self.shadow[k].to(state[k].dtype) for k in state})


def lr_schedule(step: int, warmup: int, total: int) -> float:
    """Linear warm-up followed by a cosine decay to zero (multiplier of the base LR)."""
    warm = min(1.0, (step + 1) / max(1, warmup))
    return warm * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))


@torch.no_grad()
def batch_metrics(logits: torch.Tensor, batch: Batch) -> Dict[str, float]:
    """Return monitoring metrics: agreement with the teacher and top-1 legality."""
    top1 = logits.argmax(-1)
    student_turn = batch.kind == KIND_STUDENT
    agreement = 0.0
    if student_turn.any():
        agreement = (top1[student_turn] == batch.target[student_turn]).float().mean().item()
    top1_legal = batch.legal.gather(-1, top1.unsqueeze(-1)).squeeze(-1)[batch.valid]
    return {"acc_teacher": agreement, "top1_legal": top1_legal.float().mean().item()}


def train(args: argparse.Namespace) -> None:
    """Fine-tune ``args.init`` on ``args.data`` and save the result to ``args.out``."""
    import wandb  # imported here so that the loss functions can be used without it

    device = args.device
    torch.manual_seed(args.seed)
    model = load_model(args.init, device=device).train()
    base = load_model(args.base, device=device).eval()
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    ema = WeightEMA(model, args.ema) if args.ema > 0 else None

    source = GameSource(args.data.split(","), args.stream, random.Random(args.seed))
    total_steps = math.ceil(source.n_games / args.batch) * args.epochs
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_schedule(step, args.warmup, total_steps))
    run = wandb.init(project=os.environ.get("WANDB_PROJECT", "chess-llm"), group=args.group,
                     name=args.name, job_type="train",
                     config=vars(args) | {"n_games": source.n_games}, dir=str(DATA / "logs"))

    step, start = 0, time.time()
    for epoch in range(args.epochs):
        for games in source.epoch():
            for first in range(0, len(games), args.batch):
                batch = make_batch(games[first:first + args.batch], device)
                logits = model(batch.ids).float()
                with torch.no_grad():
                    base_log_probs = F.log_softmax(base(batch.ids).float(), -1)
                losses = compute_losses(logits, base_log_probs, batch, args)

                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                step += 1
                if ema is not None:
                    ema.update(model)

                if step % args.log_every == 0 or step == total_steps:
                    record = {name: value.item() for name, value in losses.items()}
                    record |= batch_metrics(logits, batch)
                    record |= {"grad_norm": grad_norm.item(), "lr": scheduler.get_last_lr()[0],
                               "epoch": epoch}
                    run.log(record, step=step)
                    if step % (5 * args.log_every) == 0 or step == total_steps:
                        fields = " ".join(f"{k}={v:.4f}" for k, v in record.items())
                        print(f"step {step}/{total_steps} {fields} {time.time() - start:.0f}s", flush=True)

    model.eval()
    out = Path(args.out)
    if ema is not None:
        # Keep the last raw weights too; the main output is the weight average.
        save_model(model.cpu(), Path(f"{out}_raw"))
        ema.copy_to(model)
    save_model(model.cpu(), out)
    errors = check_safetensors_file(out / "model.safetensors")
    print("checks:", errors or "OK", flush=True)
    run.summary["checks_ok"] = not errors
    run.finish()


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse the command line of ``python -m posttrain.train``."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="model directory to start from")
    p.add_argument("--base", default=str(BASE_MODEL), help="frozen base model (prior and KL)")
    p.add_argument("--data", required=True,
                   help="comma list of dataset pickles; repeat a path to give it more weight")
    p.add_argument("--out", required=True, help="output model directory")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    optim = p.add_argument_group("optimisation")
    optim.add_argument("--lr", type=float, default=1e-4)
    optim.add_argument("--batch", type=int, default=32, help="games per batch")
    optim.add_argument("--epochs", type=int, default=4)
    optim.add_argument("--warmup", type=int, default=200, help="warm-up steps")
    optim.add_argument("--ema", type=float, default=0.999,
                       help="decay of the weight average (0 = off); the average is the output")
    optim.add_argument("--stream", type=int, default=4,
                       help="dataset files in memory at a time (0 = load all)")
    loss = p.add_argument_group("loss")
    loss.add_argument("--tau", type=float, default=30.0, help="temperature of soft_ce (centipawns)")
    loss.add_argument("--rkl_tau", type=float, default=30.0, help="temperature of reverse_kl")
    loss.add_argument("--good_margin", type=float, default=100.0, help="good move: Q > -good_margin")
    loss.add_argument("--bad_margin", type=float, default=200.0, help="bad move: Q <= -bad_margin")
    loss.add_argument("--hinge_margin", type=float, default=1.0, help="logit margin of the hinges")
    loss.add_argument("--w_ce", type=float, default=0.3, help="weight of soft_ce")
    loss.add_argument("--w_rkl", type=float, default=1.0, help="weight of reverse_kl")
    loss.add_argument("--w_hinge", type=float, default=3.0, help="weight of hinge")
    loss.add_argument("--w_hinge_illegal", type=float, default=0.5, help="weight of hinge_illegal")
    loss.add_argument("--w_blunder", type=float, default=1.0, help="weight of blunder")
    loss.add_argument("--w_leg", type=float, default=1.0, help="weight of legality")
    loss.add_argument("--w_opp", type=float, default=0.3, help="weight of opponent_ce")
    loss.add_argument("--w_kl", type=float, default=0.05, help="weight of kl_base")
    log = p.add_argument_group("logging")
    log.add_argument("--group", default="posttrain", help="W&B group")
    log.add_argument("--name", default=None, help="W&B run name")
    log.add_argument("--log_every", type=int, default=20, help="steps between W&B logs")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
