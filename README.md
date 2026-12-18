# EM-SNN

**Efficiently Modulated Spiking Neural Network for Remote Sensing Image Dehazing**

Jie Shao, Jiaqi Ma, Wenwen Min, Beihang Song, Ning Chen, Youfa Liu, and Jun Wan

EM-SNN restores a clear RGB image from a single hazy remote sensing image. The model uses Threshold-Modulated Leaky Integrate-and-Fire (TM-LIF) neurons and a Spike Sobel Modulation (SSM) module.

This is a **code-only release**. It includes the PyTorch model, training and evaluation scripts, and self-contained tests. Obtain the datasets separately and train a model before running inference. Pretrained weights and example images are not included.

## Installation

Run the commands from the repository root in a fresh Python environment. The CPU tests were run with Python 3.12 and PyTorch 2.8.0.

```bash
python -m pip install "torch>=2.1" "numpy>=1.24" "Pillow>=9.5" "pytorch-msssim==1.0.0"
python -m unittest -v
```

The tests create small RGB images and a temporary checkpoint locally. They cover data pairing, spike counts, backpropagation, checkpoint loading, inference and image quality metrics.

## Set the data location once

Put both datasets under the repository's `data/` directory, or point `EMSNN_DATA_ROOT` to their common parent. For example, if your files are in `~/datasets/Haze1k` and `~/datasets/RRSHID`, run this in your shell.

```bash
export EMSNN_DATA_ROOT="$HOME/datasets"
```

To override the location for one command, pass `--data-root /path/to/datasets`. Relative paths supplied by the user start at the working directory. The default `data/` directory is relative to [data.py](data.py).

All three scripts accept `--dataset SateHaze1K` or `--dataset RRSHID` together with `--haze thin`, `--haze moderate` or `--haze thick`. The examples below show the thin haze folders under the common parent.

| Dataset | Example folder | Training and validation | Example test pair |
| --- | --- | --- | --- |
| SateHaze1K | `Haze1k/Haze1k_thin/` | `train/`, `valid/` | `test/input/378-inputs.png` and `test/target/378-targets.png` |
| RRSHID | `RRSHID/thin_fog/` | `train/`, `val/` | `test/hazy/1023.png` and `test/GT/1023.png` |

The loader also accepts `SateHaze1K/` in place of `Haze1k/`, `RRSSHID/` in place of `RRSHID/`, and plain density folders such as `SateHaze1K/thin/`. Each split uses the same input and reference folder names. Provide exactly one validation folder, `val/` or `valid/`. The loader pairs images by scene ID within each split, checks for duplicate or missing IDs and requires matching dimensions. Images are converted to RGB in [0, 1].

**Custom layouts.** If multiple folders match, or if your files are elsewhere, replace the dataset options with a direct path. Direct paths ignore `EMSNN_DATA_ROOT`.

| Script | Direct path example |
| --- | --- |
| `train.py` | `--data data/Haze1k/Haze1k_thin` |
| `inference.py` | `--input data/Haze1k/Haze1k_thin/test/input` or `--input scene.png` |
| `evaluate.py` | `--data data/Haze1k/Haze1k_thin/test` |

## Train

Choose one command per run. Use a fresh output directory each time.

```bash
python train.py --dataset SateHaze1K --haze thin --output runs/sate_thin
python train.py --dataset RRSHID --haze thin --output runs/rrshid_thin
```

[Training](train.py) uses AdamW, a learning rate of 0.001, three warmup epochs and cosine decay. Defaults are 1,000 epochs, batches of 4 and random 256 × 256 crops. Adjust these with `--epochs`, `--batch-size` and `--crop`. The crop size must be a multiple of 4, at least 16 and no larger than either image dimension. The loss is L1 + 0.5 × (1 − SSIM).

The trainer saves `best.pth` by validation PSNR and updates `last.pth` after each epoch. Keep `spatial_alpha.txt` beside these files so inference and evaluation can recover the training setting.

## Restore images

[Inference](inference.py) reads the test inputs for the selected dataset and haze density. With `--input`, it accepts a single image or a directory. It saves one 8-bit RGB PNG per input, preserving the original dimensions. Use a separate output directory with no conflicting filenames.

```bash
python inference.py --checkpoint runs/sate_thin/best.pth \
  --dataset SateHaze1K --haze thin --output results/sate_thin
```

All three scripts default to CUDA when available and CPU otherwise. Use `--device cpu` to select the CPU. Inference and evaluation also accept `--device mps` on supported Apple hardware.

## Evaluate

[Evaluation](evaluate.py) uses the test split for the selected dataset and haze density. Supply either a checkpoint or saved predictions. The first command scores floating-point outputs before PNG conversion. The second scores the saved PNGs, so small differences from quantization are expected. Choose a new path for each optional CSV.

```bash
python evaluate.py --checkpoint runs/sate_thin/best.pth \
  --dataset SateHaze1K --haze thin --csv results/sate_float.csv
python evaluate.py --predictions results/sate_thin \
  --dataset SateHaze1K --haze thin --csv results/sate_png.csv
```

PSNR uses the mean squared error over the full RGB image. SSIM uses `pytorch-msssim` with a data range of 1. Each command averages per-image scores for one split. For a dataset average, give the thin, moderate and thick haze means equal weight.

## Implementation notes

[The default model](model.py) has 4.81 million parameters, one time step, a spike depth of 4 and a leak factor of 0.25. It counts integer threshold crossings from 1 through 4, equivalent to a clipped floor. The paper describes rounding.

The backbone threshold multiplier is 0.6. The spatial branch defaults to 1/√2, following the evaluation implementation. Use `--spatial-alpha 0.6` to train with the alternative setting used in the training source. For inference and evaluation, an explicit flag overrides `spatial_alpha.txt`. Without either, the spatial multiplier defaults to 1/√2.

This training script selects checkpoints on validation data. The historical training script monitored test scores. Exact reproduction of the paper's reported scores has not been verified with this release.
