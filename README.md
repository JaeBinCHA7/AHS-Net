# AHS-Net

Asymmetric Hierarchical Sequence Network for multi-label 12-lead ECG classification on PTB-XL and CPSC2018.

![Architecture overview](overall_arch.png)

## Overview

AHS-Net combines hierarchical signal compression with asymmetric sequence modeling to capture both fine-grained ECG morphology and global cardiac rhythm. A Multi-Lead Mamba branch processes high-resolution features, while a self-attention branch models coarse-resolution features. A context fusion block integrates the two representations, and normalized features and class proxies are jointly optimized with an asymmetric Proxy-Anchor loss in cosine similarity space.

## Setup

```bash
conda create -n ashnet python=3.10
conda activate ashnet
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -r requirements-mamba.txt
```

Requires a CUDA-capable GPU and [Mamba-3](https://github.com/state-spaces/mamba). Run the following commands from the repository root.

## Data preparation

Download [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) and [CPSC2018](http://2018.icbeb.org/Challenge.html), then arrange the source data as follows:

```text
../Dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/
../Dataset/cpsc/
```

PTB-XL requires its WFDB records, `ptbxl_database.csv`, and `scp_statements.csv`. CPSC requires WFDB `.hea`/`.mat` records with SNOMED diagnosis headers and `REFERENCE.csv`.

```bash
python data_preprocess_ptbxl.py
python data_preprocess_cpsc.py
```

Processed data are saved under `./dataset/` at 100 Hz. CPSC recordings are cropped or right-zero-padded to 10 seconds before downsampling. Use `--data-root /path/to/data` for a different source location.

## Training

```bash
# PTB-XL superclass classification
python train.py --label_type label_diag_superclass --classes 5

# CPSC2018 classification
python train.py --label_type label_cpsc --classes 9
```

PTB-XL uses folds 1-8 for training, fold 9 for validation, and fold 10 for testing, with 10 seeded runs of 20 epochs by default. Use `--num_runs 1` for a single run. CPSC uses 10-fold cross-validation with a separate validation fold and 25 epochs per fold. Set `--nepoch` to change the training duration.

Each run evaluates the checkpoint selected by validation AUROC + AUPRC and saves results under `./log/`.

| Task | `--label_type` | `--classes` |
|---|---|---:|
| PTB-XL Superclass | `label_diag_superclass` | 5 |
| PTB-XL Subclass | `label_diag_subclass` | 23 |
| PTB-XL Diagnostic | `label_diag` | 44 |
| PTB-XL Rhythm | `label_rhythm` | 12 |
| PTB-XL Form | `label_form` | 19 |
| PTB-XL All | `label_all` | 71 |
| CPSC2018 | `label_cpsc` | 9 |

To run all tasks:

```bash
bash run_experiments.sh
```

See `python train.py --help` for all options.

## License

MIT — see [LICENSE](LICENSE). The datasets are distributed under their respective licenses.
