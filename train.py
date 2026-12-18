"""Train EM-SNN on one haze density. Select checkpoints by validation PSNR."""

import argparse
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from pytorch_msssim import SSIM

from data import TrainingPairs, add_data_args, data_path, pairs
from evaluate import evaluate, summarize
from inference import add_spatial_alpha
from model import EMSNN


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    add_spatial_alpha(parser, training=True)
    add_data_args(parser, "train")
    parser.add_argument(
        "--output", type=Path, required=True, help="A new run directory."
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    args.data = data_path(parser, args)
    if args.crop < 16 or args.crop % 4:
        parser.error("--crop must be a multiple of four and at least 16")
    if (
        args.epochs < 1
        or args.batch_size < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or args.workers < 0
    ):
        parser.error(
            "Use positive epochs, batch size and learning rate, and nonnegative workers."
        )
    return args


def learning_rate(step, total, warmup, initial):
    if step < warmup:
        return initial * (step + 1) / warmup
    phase = (step - warmup) / max(1, total - warmup - 1)
    return 1e-7 + (initial - 1e-7) * 0.5 * (1 + math.cos(math.pi * phase))


def main():
    args = arguments()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = TrainingPairs(args.data / "train", args.crop)
    val_dirs = [
        args.data / name for name in ("valid", "val") if (args.data / name).is_dir()
    ]
    if len(val_dirs) != 1:
        raise ValueError(
            f"Provide exactly one validation folder in {args.data}: valid/ or val/."
        )
    validation = pairs(val_dirs[0])
    loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "spatial_alpha.txt").write_text(f"{args.spatial_alpha}\n")
    print(f"{len(train)} training pairs, {len(validation)} validation pairs")
    model = EMSNN(spatial_alpha=args.spatial_alpha).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    ssim = SSIM(data_range=1.0, channel=3).to(args.device)
    total = args.epochs * len(loader)
    warmup = min(3, args.epochs - 1) * len(loader)
    best = -math.inf
    for epoch in range(args.epochs):
        model.train()
        for index, (x, target) in enumerate(loader):
            step = epoch * len(loader) + index
            optimizer.param_groups[0]["lr"] = learning_rate(
                step, total, warmup, args.lr
            )
            optimizer.zero_grad(set_to_none=True)
            target = target.to(args.device)
            image = model(x.to(args.device)).clamp(0, 1)
            loss = F.l1_loss(image, target) + 0.5 * (1 - ssim(image, target))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        psnr, score = summarize(evaluate(model, validation, args.device))
        print(
            f"Epoch {epoch + 1}/{args.epochs} | validation PSNR {psnr:.4f} dB | SSIM {score:.6f}",
            flush=True,
        )
        if psnr > best:
            best = psnr
            torch.save(model.state_dict(), args.output / "best.pth")
        torch.save(model.state_dict(), args.output / "last.pth")


if __name__ == "__main__":
    main()
