# AHS-Net

**Asymmetric Hierarchical Sequence Network** for the manuscript
*Asymmetric Hierarchical Sequence Modeling with Hyperspherical Proxy Learning for Robust 12-Lead ECG Diagnosis*.

A dual-resolution Mamba-based architecture for multi-label ECG classification, trained with a cosine proxy-anchor metric-learning loss. Supports the PTB-XL and CPSC2018 datasets.

![Architecture overview](overall_arch.png)

Figure 1 from the manuscript. The Python module and class retain the
historical name `ASHNet` for compatibility.

## Overview

`ASHNet` (`models/ASHNet.py`) encodes a raw 12-lead ECG signal through a shared convolutional cascade, then splits into a high-resolution branch (Mamba backbone, fine morphology) and a low-resolution branch (full self-attention, global/rhythm context). The two branches are fused with a gated multi-scale block, and all three views (high / low / fused) are trained jointly against a set of learned class proxies using `CosineProxyAnchorLoss` (`loss.py`).

The default model is the selected **Bi1 baseline**: no inter-lead attention
(ILA), bidirectional Mamba-3 over the full serialized sequence, lead embeddings,
shared separator tokens, and the original context fusion block. The fine branch
uses 8x compression and the coarse attention branch uses 64x compression.
With 100 Hz, 10-second inputs, each fine-branch lead has 125 signal tokens plus
3 shared SEP tokens, yielding 1,536 tokens across 12 leads. The coarse branch
retains its lead and time embeddings.

Training is orchestrated with PyTorch Lightning (`train.py`'s `LitECGClassifier`), and automatic post-training evaluation (AUROC, AUPRC, F1, Cohen's kappa, per-class metrics) is handled by `LitECGTestWrapper` in `test.py`.

## Setup

Run commands from this repository's root. The existing development environment
uses Linux, Python 3.10, PyTorch 2.11.0 with CUDA 13.0, and an NVIDIA RTX 4090.
The direct dependency pins below were imported successfully in that environment;
a clean installation on other CUDA/driver combinations has not been validated.

```bash
conda create -n ashnet python=3.10
conda activate ashnet
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -r requirements-mamba.txt
```

This project depends on [`mamba_ssm`](https://github.com/state-spaces/mamba) (Mamba3) and requires a CUDA-capable GPU — the Mamba selective-scan kernels are Triton-based and cannot run on CPU.

Mamba is pinned to source commit
`31f3d7baba69d0ccad1635ace1e477367899e408` in `requirements-mamba.txt`.
Install it after PyTorch; building its extensions may require a compatible CUDA
toolkit and compiler. A generic older Mamba package may not expose `Mamba3`.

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

For datasets stored elsewhere, pass their paths explicitly:

```bash
python data_preprocess_ptbxl.py --data-root /path/to/ptbxl
python data_preprocess_cpsc.py --data-root /path/to/cpsc
```

PTB-XL defaults to all training records (`--train-ratio 1.0`) and writes
`dataset/PTBXL_fs100/`, matching the training default. The source directory must
contain `ptbxl_database.csv`, `scp_statements.csv`, and the WFDB records.
Use `--output-root` to choose another cache parent directory.

### CPSC: final zero-padding pipeline

CPSC expects 6,877 WFDB `.hea`/`.mat` record pairs and `REFERENCE.csv` with
`Recording`, `First_label`, `Second_label`, and `Third_label` columns. Headers
must contain the SNOMED diagnoses checked by the preprocessing script.

The script implements one fixed preprocessing pipeline:

1. Read the 12 physical ECG leads at 500 Hz in standard lead order.
2. Keep the first 5,000 samples for longer recordings; append zeros on the right
   for recordings shorter than 10 seconds.
3. Downsample with `scipy.signal.resample_poly(..., 1, 5, axis=0)` to
   1,000 samples at 100 Hz. No additional amplitude normalization is applied.
4. Extract R-peaks and write the memmap cache to `dataset/CPSC_fs100_zeropad_v1/`.
5. Verify the resulting signals against the raw recordings before marking the
   cache complete. Existing output caches are never overwritten.

Record order follows `REFERENCE.csv`. Ten multilabel-stratified folds use
`random_state=42`; the record order, labels and folds have been checked against
the final experiment cache for all 6,877 records. No previous cache is required.
Use `--output` to choose another output directory and `--workers` to set the
number of preprocessing workers.

No datasets, preprocessed arrays, trained weights or experiment results are
included. These generated files are excluded by `.gitignore`.

## Training

```bash
# PTB-XL: ten seeds, 20 epochs per seed
python train.py --label_type label_diag_superclass --classes 5

# CPSC: ten folds, 25 epochs per fold, training seed 1234
python train.py --label_type label_cpsc --classes 9
```

`--num_runs N` repeats training over N seeds and reports mean ± std (default 10; use `1` for a single run). `--label_type label_cpsc` always runs a fixed 10-fold cross validation instead, regardless of `--num_runs`. Each run automatically evaluates its best checkpoint after training and writes metrics/logs under `./log/`.

To sweep every PTB-XL label task plus CPSC:

```bash
bash run_experiments.sh
```

PTB-XL uses training folds 1-8, validation fold 9 and test fold 10. CPSC uses
10-fold cross-validation: one test fold, the next cyclic fold for validation,
and the remaining eight for training. Checkpoints are selected by validation
macro AUROC + AUPRC. PA uses positive margin 0.1 and negative margin -0.1;
The three branch losses have equal weights. Training uses batch size 64,
AdamW with learning rate 0.001 and weight decay 0.0001, and MultiStepLR
with milestones 10, 15, 20, 25 and gamma 0.1. PTB-XL defaults to 20 epochs;
CPSC defaults to 25 epochs. An explicit `--nepoch` overrides either default.

Key options (see `python train.py --help` for the full list):

| Flag | Default | Notes |
|---|---|---|
| `--label_type` | `label_diag_superclass` | `label_all`(71) / `label_diag`(44) / `label_diag_subclass`(23) / `label_diag_superclass`(5) / `label_rhythm`(12) / `label_form`(19) on PTB-XL, or `label_cpsc`(9) |
| `--classes` | `5` | Must match `--label_type`'s class count above |
| `--num_runs` | `10` | Seeded repeats to average; ignored for `label_cpsc` |
| `--loss` | `cosine_proxy_anchor` | Also `bce`, `asl`, `cosine_bce` for loss comparisons |
| `--arch` | `ASHNet` | Only supported architecture |
| `--nepoch` | PTB-XL: `20`; CPSC: `25` | Selected experiment budgets |
| `--high_branch_downsample` / `--low_branch_downsample` | `8` / `64` | Fine/coarse branch compression |
| `--if_ila` / `--no-if_ila` | disabled | The selected baseline uses no ILA |
| `--samples` | `1000` | Ten seconds at 100 Hz |
| `--data_path` | `./dataset/PTBXL_fs100` | CPSC selects its own default; an explicit custom cache path is preserved |
| `--pretrained` / `--pretrained_model` | off | Resume training from a checkpoint |
| `--test_noise`, `--noise_type`, `--target_snr` | off | Physiological-noise robustness evaluation |

## Evaluation

`train.py` automatically evaluates the best checkpoint using `test.py`.
The current evaluation wrapper reports threshold-independent AUROC/AUPRC,
fixed-threshold F1, and additional metrics at per-class thresholds optimized
on the test labels. The latter `best-thr` metrics are retrospective diagnostics;
they are not validation-calibrated held-out performance estimates.

The selected baseline has 1,315,923 parameters for the five-class PTB-XL task
and 1,317,459 parameters for the nine-class CPSC task. The publication package
is checked against the frozen Bi1 experiment implementation, including initial
weights, RNG state, strict checkpoint loading and CUDA outputs. The CPSC signal
pipeline is checked against the final zero-padded cache. These checks do not
constitute a fresh end-to-end reproduction of the reported training results.

## Repository contents

- `models/ASHNet.py`: shared convolutional encoder, Mamba/MHSA branches,
  attention pooling, context fusion, and normalized proxy heads.
- `train.py`, `options.py`: training loop and command-line configuration.
- `dataloader.py`, `data_preprocess_*.py`: loading and dataset preparation.
- `loss.py`, `test.py`, `utils.py`: objectives, metrics, and utilities.
- `run_experiments.sh`: six PTB-XL tasks and CPSC cross-validation.
- `requirements*.txt`, `overall_arch.png`, `LICENSE`: setup, figure, and license.

Exploratory experiment runners and third-party comparison models are excluded.

## License

MIT — see [LICENSE](LICENSE). This does not cover the PTB-XL / CPSC2018 datasets themselves, which carry their own licenses (linked above).
