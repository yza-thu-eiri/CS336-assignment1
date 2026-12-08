"""Section 5.3: minimal training loop for AI-assisted self-study.

Run as a module: python -m cs336_basics.chapter5.m03_train --help
Requires the student's completed Chapter 3/4 modules.
"""
import argparse
import time

import numpy as np
import torch

from cs336_basics.chapter3.m10_transformer_lm import TransformerLM
from cs336_basics.chapter4.m01_cross_entropy import cross_entropy
from cs336_basics.chapter4.m03_adamw import AdamW
from cs336_basics.chapter4.m04_lr_schedule import get_lr_cosine_schedule
from cs336_basics.chapter4.m05_gradient_clipping import gradient_clipping
from .m01_data_loader import get_batch
from .m02_checkpointing import save_checkpoint, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--val-data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default="cuda:0")

    # Model hyperparameters (Section 7.2.1 starting architecture).
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--rope-theta", type=float, default=10000.0)

    # Optimization / training. Learning rates are supplied by the user.
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--max-lr", type=float, required=True)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--warmup-iters", type=int, default=0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    # Periodic work.
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    args = parser.parse_args()
    if not 0 <= args.warmup_iters < args.steps:
        parser.error("Require 0 <= warmup-iters < steps")
    if min(args.batch_size, args.context_length, args.log_interval,
           args.eval_interval, args.eval_batches, args.checkpoint_interval) <= 0:
        parser.error("Batch size, context length and intervals must be positive")
    return args


@torch.no_grad()
def evaluate(model, dataset, args):
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_batch(dataset, args.batch_size, args.context_length, args.device)
        logits = model(x)
        losses.append(cross_entropy(logits, y).item())
    model.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()

    # 1. Initialization: disk-backed arrays, model and optimizer.
    train_data = np.load(args.train_data, mmap_mode="r")
    val_data = np.load(args.val_data, mmap_mode="r")
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(args.device)
    optimizer = AdamW(
        model.parameters(),
        lr=args.max_lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )
    start_step = 0
    if args.resume is not None:
        start_step = load_checkpoint(args.resume, model, optimizer)
        print(f"Resumed after {start_step} completed steps", flush=True)

    model.train()
    start_time = time.perf_counter()

    # 2. Training: step is the number of completed updates before this iteration.
    for step in range(start_step, args.steps):
        x, y = get_batch(
            train_data, args.batch_size, args.context_length, args.device
        )
        lr = get_lr_cosine_schedule(
            step, args.max_lr, args.min_lr, args.warmup_iters, args.steps
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad()
        logits = model(x)  # (B, T, vocab_size)
        loss = cross_entropy(logits, y)  # scalar; targets (B, T)
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm)
        optimizer.step()

        completed = step + 1

        # 3. Periodic logging, validation and checkpointing.
        if completed % args.log_interval == 0 or completed == args.steps:
            train_loss = loss.item()
            elapsed = time.perf_counter() - start_time
            print(
                f"step={completed} train_loss={train_loss:.6f} "
                f"lr={lr:.6g} elapsed_s={elapsed:.2f}",
                flush=True,
            )
        if completed % args.eval_interval == 0 or completed == args.steps:
            val_loss = evaluate(model, val_data, args)
            elapsed = time.perf_counter() - start_time
            print(f"step={completed} val_loss={val_loss:.6f} elapsed_s={elapsed:.2f}",
                  flush=True)
        if completed % args.checkpoint_interval == 0 or completed == args.steps:
            save_checkpoint(model, optimizer, completed, args.checkpoint)
            print(f"checkpoint={args.checkpoint} step={completed}", flush=True)


if __name__ == "__main__":
    main()
