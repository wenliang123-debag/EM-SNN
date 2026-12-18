"""Shared dataset paths, RGB image loading and paired training crops."""

import os
from pathlib import Path
import random
import re
from typing import NamedTuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data"


class Layout(NamedTuple):
    folders: tuple[str, ...]
    density: str
    source: str
    target: str


DATASETS = {
    "SateHaze1K": Layout(("SateHaze1K", "Haze1k"), "Haze1k_{haze}", "input", "target"),
    "RRSHID": Layout(("RRSHID", "RRSSHID"), "{haze}_fog", "hazy", "GT"),
}


def dataset_name(value):
    for name, layout in DATASETS.items():
        if any(value.casefold() == alias.casefold() for alias in layout.folders):
            return name
    return value


def add_data_args(parser, task):
    """Offer the same named datasets and a direct path in all three CLIs."""
    flag, help_text = {
        "train": ("--data", "Directory containing train/ and valid/ or val/."),
        "evaluate": ("--data", "Split directory containing paired image folders."),
        "inference": ("--input", "A single image or a directory of hazy images."),
    }[task]
    parser.set_defaults(data_task=task)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(flag, dest="direct_path", type=Path, help=help_text)
    group.add_argument("--dataset", type=dataset_name, choices=tuple(DATASETS))
    parser.add_argument(
        "--haze",
        type=str.lower,
        choices=("thin", "moderate", "thick"),
        help="Required with --dataset.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Parent of dataset folders. Defaults to EMSNN_DATA_ROOT or the repository's data/.",
    )


def dataset_dir(dataset, haze, root=None):
    """Find exactly one density folder, without recursively searching other splits."""
    if root is None:
        root = os.environ.get("EMSNN_DATA_ROOT") or DEFAULT_DATA_ROOT
    root = Path(root).expanduser()
    layout = DATASETS[dataset]
    candidates = [
        root / folder / density
        for folder in layout.folders
        for density in (layout.density.format(haze=haze), haze)
    ]
    matches = {p.resolve(): p for p in candidates if p.is_dir()}
    if not matches:
        expected = ", ".join(map(str, candidates))
        raise ValueError(
            f"No {dataset} {haze} directory. Check --data-root. Tried: {expected}"
        )
    if len(matches) > 1:
        found = ", ".join(map(str, matches.values()))
        raise ValueError(
            f"Multiple dataset directories: {found}. Use a direct path to select one."
        )
    return next(iter(matches.values()))


def data_path(parser, args):
    task = args.data_task
    if args.direct_path is not None:
        if args.haze is not None or args.data_root is not None:
            parser.error("--haze and --data-root require --dataset.")
        path = args.direct_path.expanduser()
    else:
        if args.haze is None:
            parser.error("--dataset requires --haze thin, moderate or thick.")
        try:
            path = dataset_dir(args.dataset, args.haze, args.data_root)
        except ValueError as error:
            parser.error(str(error))
        if task != "train":
            path = path / "test"
        if task == "inference":
            path = path / DATASETS[args.dataset].source
    if not path.is_dir() and not (task == "inference" and path.is_file()):
        parser.error(f"Missing {task} path: {path}")
    return path


def images(path):
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Image path does not exist: {path}")
    paths = [path] if path.is_file() else sorted(path.iterdir())
    files = [
        p
        for p in paths
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in EXTENSIONS
    ]
    if not files:
        raise ValueError(f"No supported images in {path}")
    return files


def _indexed(folder, suffix):
    result = {}
    for p in images(folder):
        key = re.sub(rf"[-_]{suffix}s?$", "", p.stem, flags=re.IGNORECASE)
        if key in result:
            raise ValueError(f"Duplicate image ID {key} in {folder}")
        result[key] = p
    return result


def pairs(split, predictions=None):
    """Pair a split by scene ID, optionally using restored PNGs as inputs."""
    split = Path(split)
    layouts = [
        (layout.source, layout.target)
        for layout in DATASETS.values()
        if (split / layout.target).is_dir()
        and (predictions is not None or (split / layout.source).is_dir())
    ]
    if len(layouts) != 1:
        raise ValueError(f"Expected one layout in {split}: input/target or hazy/GT")
    source, target = layouts[0]
    inputs = _indexed(
        predictions if predictions is not None else split / source, "input"
    )
    targets = _indexed(split / target, "target")
    missing = inputs.keys() ^ targets.keys()
    if missing:
        raise ValueError(f"Unpaired image IDs in {split}: {sorted(missing)[:5]}")
    return [(p, targets[key]) for key, p in inputs.items()]


def read_image(path):
    with Image.open(path) as img:
        array = np.array(img.convert("RGB"))
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


def read_pair(paths):
    x, y = map(read_image, paths)
    if x.shape != y.shape:
        raise ValueError(f"Image dimensions differ for {paths}")
    return x, y


class TrainingPairs(Dataset):
    def __init__(self, split, size):
        self.samples = pairs(split)
        self.size = size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        pair = torch.stack(read_pair(sample))
        h, w = pair.shape[-2:]
        size = self.size
        if min(h, w) < size:
            raise ValueError(f"Crop of {size} exceeds image size in {sample}")
        i, j = random.randint(0, h - size), random.randint(0, w - size)
        pair = pair[..., i : i + size, j : j + size]
        action = random.randrange(6)
        if action == 0:
            pair = pair.rot90(random.randint(1, 3), (-2, -1))
        elif action in (1, 2):
            pair = pair.flip((-action,))
        return pair[0], pair[1]
