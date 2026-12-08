"""Section 5.3: minimal training loop for AI-assisted self-study.

Run as a module: python -m cs336_basics.chapter5.m03_train --help
Requires the student's completed Chapter 3/4 modules.
AI-assisted Chapter 7 logging for independent self-study, not formal coursework.
"""
import argparse
import csv
import json
from pathlib import Path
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
    parser.add_argument("--log-dir", default=None, help="New run directory; defaults to checkpoint parent")
    parser.add_argument("--seed", type=int, default=336)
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
    if args.steps > 1 and args.warmup_iters >= args.steps - 1:
        parser.error("Leave at least one cosine decay update after the LR peak")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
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
    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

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

    if not 0 <= start_step < args.steps:
        raise ValueError("Require checkpoint iteration < requested total steps")
    checkpoint_path = Path(args.checkpoint)
    log_dir = Path(args.log_dir) if args.log_dir else checkpoint_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = log_dir / "config.json"
    metrics_path = log_dir / "metrics.csv"
    if config_path.exists() or metrics_path.exists():
        raise FileExistsError(f"Run logs already exist in {log_dir}; choose a fresh --log-dir")

    config = {
        **vars(args),
        "start_step": start_step,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device) if is_cuda else str(device),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "parameter_dtype": str(next(model.parameters()).dtype),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "train_tokens": int(train_data.size),
        "val_tokens": int(val_data.size),
        "train_dtype": str(train_data.dtype),
        "val_dtype": str(val_data.dtype),
        "resume_note": "RNG state and prior elapsed time are not restored",
    }
    with config_path.open("x", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    model.train()
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()
    last_log_time = start_time
    last_log_step = start_step
    fields = [
        "event", "step", "elapsed_s", "train_loss", "val_loss", "lr",
        "tokens_this_run", "tokens_per_sec_wall", "peak_allocated_mib",
        "peak_reserved_mib", "event_duration_s",
    ]

    def record(event, completed, elapsed, **values):
        row = {
            "event": event,
            "step": completed,
            "elapsed_s": elapsed,
            "tokens_this_run": (completed - start_step) * args.batch_size * args.context_length,
            **values,
        }
        if is_cuda:
            row["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            row["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
        writer.writerow(row)
        metrics_file.flush()

    # 2. Training: step is the number of completed updates before this iteration.
    with metrics_path.open("x", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=fields)
        writer.writeheader()
        metrics_file.flush()
        for step in range(start_step, args.steps):
            x, y = get_batch(
                train_data, args.batch_size, args.context_length, args.device
            )
            # Updates are indexed 0..N-1; reach min LR on the final update.
            lr = args.max_lr if args.steps == 1 else get_lr_cosine_schedule(
                step, args.max_lr, args.min_lr, args.warmup_iters, args.steps - 1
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
                if is_cuda:
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                elapsed = now - start_time
                interval_tokens = (completed - last_log_step) * args.batch_size * args.context_length
                speed = interval_tokens / max(now - last_log_time, 1e-12)
                record("train", completed, elapsed, train_loss=train_loss, lr=lr,
                       tokens_per_sec_wall=speed)
                last_log_step, last_log_time = completed, now
                print(
                    f"step={completed} train_loss={train_loss:.6f} "
                    f"lr={lr:.6g} elapsed_s={elapsed:.2f} tokens_per_sec_wall={speed:.1f}",
                    flush=True,
                )
            if completed % args.eval_interval == 0 or completed == args.steps:
                if is_cuda:
                    torch.cuda.synchronize(device)
                event_start = time.perf_counter()
                val_loss = evaluate(model, val_data, args)
                now = time.perf_counter()
                elapsed = now - start_time
                record("eval", completed, elapsed, val_loss=val_loss, lr=lr,
                       event_duration_s=now - event_start)
                print(f"step={completed} val_loss={val_loss:.6f} elapsed_s={elapsed:.2f}",
                      flush=True)
            if completed % args.checkpoint_interval == 0 or completed == args.steps:
                if is_cuda:
                    torch.cuda.synchronize(device)
                event_start = time.perf_counter()
                save_checkpoint(model, optimizer, completed, args.checkpoint)
                now = time.perf_counter()
                record("checkpoint", completed, now - start_time, lr=lr,
                       event_duration_s=now - event_start)
                print(f"checkpoint={args.checkpoint} step={completed}", flush=True)


if __name__ == "__main__":
    main()
