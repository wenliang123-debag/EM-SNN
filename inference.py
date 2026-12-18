"""Dehaze one RGB image or all images in a directory."""

import argparse
import math
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F

from data import add_data_args, data_path, images, read_image
from model import EMSNN


DEFAULT_SPATIAL_ALPHA = 2**-0.5


def positive_alpha(value):
    alpha = float(value)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Use a positive finite threshold multiplier")
    return alpha


def add_spatial_alpha(parser, *, training=False):
    fallback = (
        "1/sqrt(2)"
        if training
        else "spatial_alpha.txt beside the checkpoint, then 1/sqrt(2)"
    )
    parser.add_argument(
        "--spatial-alpha",
        type=positive_alpha,
        default=DEFAULT_SPATIAL_ALPHA if training else None,
        help=f"Spatial threshold multiplier (default: {fallback}).",
    )


def checkpoint_alpha(checkpoint, override=None):
    """Reuse the training setting when loading a state dict from a run directory."""
    if override is not None:
        return positive_alpha(override)
    path = Path(checkpoint).with_name("spatial_alpha.txt")
    if not path.is_file():
        return DEFAULT_SPATIAL_ALPHA
    try:
        return positive_alpha(path.read_text(encoding="utf-8").strip())
    except ValueError as error:
        raise ValueError(f"Invalid spatial threshold multiplier in {path}") from error


def add_device_arg(parser):
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )


def load_model(args):
    alpha = checkpoint_alpha(args.checkpoint, args.spatial_alpha)
    model = EMSNN(spatial_alpha=alpha)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state), strict=True)
    return model.to(args.device).eval()


@torch.inference_mode()
def restore(model, image):
    """Process one CHW image at native resolution, padding only the bottom and right."""
    h, w = image.shape[-2:]
    pad_h = max(16 - h, (-h) % 4)
    pad_w = max(16 - w, (-w) % 4)
    x = image.unsqueeze(0)
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return model(x)[0, :, :h, :w].clamp(0, 1)


def save_image(image, path):
    pixels = (image.cpu().permute(1, 2, 0) * 255 + 0.5).to(torch.uint8).numpy()
    Image.fromarray(pixels).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_arg(parser)
    add_spatial_alpha(parser)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Path to your EM-SNN checkpoint."
    )
    add_data_args(parser, "inference")
    parser.add_argument(
        "--output", type=Path, required=True, help="Output directory for PNG files."
    )
    args = parser.parse_args()
    files = images(data_path(parser, args))
    names = [f"{p.stem}.png" for p in files]
    if len(set(n.casefold() for n in names)) != len(names):
        parser.error("Some inputs have the same output name. Process them separately.")
    if args.output.resolve() == files[0].parent.resolve():
        parser.error("Choose a separate output directory to protect the inputs.")
    if any((args.output / name).exists() for name in names):
        parser.error("Output images already exist. Choose another directory.")
    model = load_model(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for src, name in zip(files, names):
        result = restore(model, read_image(src).to(args.device))
        save_image(result, args.output / name)
        print(args.output / name)


if __name__ == "__main__":
    main()
