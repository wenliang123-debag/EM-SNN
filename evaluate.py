"""Compute full-resolution RGB PSNR and SSIM for saved images or a model checkpoint."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import torch
from pytorch_msssim import SSIM

from data import add_data_args, data_path, pairs, read_pair
from inference import add_device_arg, add_spatial_alpha, load_model, restore


@torch.inference_mode()
def evaluate(model, samples, device):
    if model is not None:
        model.eval()
    metric = SSIM(data_range=1.0, channel=3).to(device)
    rows = []
    for sample in samples:
        x, y = read_pair(sample)
        x = x.to(device)
        prediction = x if model is None else restore(model, x)
        target = y.to(device)
        mse = (prediction - target).square().mean()
        psnr = (-10 * torch.log10(mse)).item()
        ssim = metric(
            prediction.contiguous().unsqueeze(0), target.contiguous().unsqueeze(0)
        ).item()
        rows.append((sample[0].name, psnr, ssim))
    return rows


def summarize(rows):
    return mean(row[1] for row in rows), mean(row[2] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_arg(parser)
    add_spatial_alpha(parser)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path, help="Run your EM-SNN checkpoint.")
    group.add_argument(
        "--predictions",
        type=Path,
        help="Score a directory of restored images against the split targets.",
    )
    add_data_args(parser, "evaluate")
    parser.add_argument("--csv", type=Path, help="Optional per-image scores.")
    args = parser.parse_args()
    if args.predictions and args.spatial_alpha is not None:
        parser.error("--spatial-alpha only applies to --checkpoint.")
    if args.csv and args.csv.exists():
        parser.error("The CSV already exists. Choose a new path.")
    samples = pairs(data_path(parser, args), predictions=args.predictions)
    model = load_model(args) if args.checkpoint else None
    rows = evaluate(model, samples, args.device)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(("image", "psnr_db", "ssim"))
            writer.writerows(rows)
    psnr, ssim = summarize(rows)
    print(f"{len(rows)} images | PSNR {psnr:.4f} dB | SSIM {ssim:.6f}")


if __name__ == "__main__":
    main()
