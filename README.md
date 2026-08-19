# ASH-Net

A dual-resolution Mamba-based architecture for multi-label ECG classification, trained with a cosine proxy-anchor metric-learning loss. Supports the PTB-XL and CPSC2018 datasets.

![Architecture overview](overall_arch.png)

## Overview

`ASHNet` (`models/ASHNet.py`) encodes a raw 12-lead ECG signal through a shared convolutional cascade, then splits into a high-resolution branch (Mamba backbone, fine morphology) and a low-resolution branch (full self-attention, global/rhythm context). The two branches are fused with a gated multi-scale block, and all three views (high / low / fused) are trained jointly against a set of learned class proxies using `CosineProxyAnchorLoss` (`loss.py`).

Training is orchestrated with PyTorch Lightning (`train.py`'s `LitECGClassifier`), and automatic post-training evaluation (AUROC, AUPRC, F1, Cohen's kappa, per-class metrics) is handled by `LitECGTestWrapper` in `test.py`.

## Setup

```bash
conda create -n ashnet python=3.10
conda activate ashnet
pip install -r requirements.txt
```

This project depends on [`mamba_ssm`](https://github.com/state-spaces/mamba) (Mamba3) and requires a CUDA-capable GPU — the Mamba selective-scan kernels are Triton-based and cannot run on CPU.

## Data preparation

Download the source datasets and place them as siblings of this repo:

```
../Dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/
../Dataset/cpsc/
```

- [PTB-XL](https://physionet.org/content/ptb-xl/) — PhysioNet, ODC-BY 1.0 license
- [CPSC2018](http://2018.icbeb.org/Challenge.html) — China Physiological Signal Challenge 2018

Then run the preprocessing scripts, which resample signals, extract R-peaks, and write memmap-backed datasets under `./dataset/`:

```bash
python data_preprocess_ptbxl.py
python data_preprocess_cpsc.py
```

## Training

```bash
python train.py --label_type label_diag_superclass --classes 5
```

`--num_runs N` repeats training over N seeds and reports mean ± std (default 10; use `1` for a single run). `--label_type label_cpsc` always runs a fixed 10-fold cross validation instead, regardless of `--num_runs`. Each run automatically evaluates its best checkpoint after training and writes metrics/logs under `./log/`.

To sweep every PTB-XL label task plus CPSC:

```bash
bash run_experiments.sh
```

Key options (see `options.py --help` for the full list):

| Flag | Default | Notes |
|---|---|---|
| `--label_type` | `label_diag_superclass` | `label_all`(71) / `label_diag`(44) / `label_diag_subclass`(23) / `label_diag_superclass`(5) / `label_rhythm`(12) / `label_form`(19) on PTB-XL, or `label_cpsc`(9) |
| `--classes` | `5` | Must match `--label_type`'s class count above |
| `--num_runs` | `10` | Seeded repeats to average; ignored for `label_cpsc` |
| `--loss` | `cosine_proxy_anchor` | Only supported loss |
| `--arch` | `ASHNet` | Only supported architecture |
| `--pretrained` / `--pretrained_model` | off | Resume training from a checkpoint |
| `--test_noise`, `--noise_type`, `--target_snr` | off | Physiological-noise robustness evaluation |

## License

MIT — see [LICENSE](LICENSE). This does not cover the PTB-XL / CPSC2018 datasets themselves, which carry their own licenses (linked above).
