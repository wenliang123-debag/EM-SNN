<h1 align="center">EM-SNN</h1>

<p align="center">
  <strong>Efficiently Modulated Spiking Neural Network for Remote Sensing Image Dehazing</strong>
</p>

<p align="center">
  Jie Shao · Jiaqi Ma · Wenwen Min · Beihang Song · Ning Chen · Youfa Liu · Jun Wan
</p>

<p align="center">
  <a href="model.py">Model</a> · <a href="train.py">Training</a> · <a href="inference.py">Inference</a> · <a href="evaluate.py">Evaluation</a>
</p>

## Setup

This PyTorch implementation requires paired images for training. Datasets and pretrained weights are not included.

```bash
python -m pip install "torch>=2.1" "numpy>=1.24" "Pillow>=9.5" pytorch-msssim==1.0.0
```

## Datasets

Place either dataset under `data/` or set `EMSNN_DATA_ROOT` to its parent directory.

```text
data/
├── Haze1k/Haze1k_thin/{train,valid,test}/{input,target}/
└── RRSHID/thin_fog/{train,val,test}/{hazy,GT}/
```

Use `thin`, `moderate` or `thick` for each haze level. The [data loader](data.py) also accepts `RRSSHID` and either `val` or `valid`.

## Quick start

Train one model per dataset and haze level. The checkpoint with the highest validation PSNR is saved as `best.pth`.

```bash
# Train
python train.py --dataset SateHaze1K --haze thin --output runs/sate_thin

# Restore test images
python inference.py --checkpoint runs/sate_thin/best.pth \
  --dataset SateHaze1K --haze thin --output results/sate_thin

# Evaluate PSNR and SSIM
python evaluate.py --checkpoint runs/sate_thin/best.pth \
  --dataset SateHaze1K --haze thin
```

For a single image, replace `--dataset SateHaze1K --haze thin` in the inference command with `--input image.png`.

<details>
<summary>Implementation notes</summary>

The model counts integer threshold crossings, which gives a clipped floor. The paper describes rounding. The spatial threshold multiplier defaults to 1/√2. Use `--spatial-alpha 0.6` for the training variant and keep `spatial_alpha.txt` beside the checkpoint.

The original training script monitored test scores. This release uses validation PSNR for checkpoint selection. Exact reproduction of the paper's scores has not been verified.

</details>
