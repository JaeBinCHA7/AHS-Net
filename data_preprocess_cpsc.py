"""Build the final 12-lead CPSC cache: 10 seconds, right zero padding, 100 Hz."""

import os
import json
import argparse
import hashlib
import time
import concurrent.futures
from pathlib import Path
from typing import Dict, List, Tuple, Union, Iterable

import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
from scipy.signal import resample_poly
from tqdm.auto import tqdm

from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

try:
    import pickle5 as pickle
except ImportError:
    import pickle


CHANNEL_STOI_DEFAULT: Dict[str, int] = {
    "i": 0,
    "ii": 1,
    "iii": 2,
    "avr": 3,
    "avl": 4,
    "avf": 5,
    "v1": 6,
    "v2": 7,
    "v3": 8,
    "v4": 9,
    "v5": 10,
    "v6": 11,
}
PROJECT_ROOT = Path(__file__).resolve().parent


def npys_to_memmap(
    npys: Iterable[Path],
    target_filename: Path,
    max_len: int = 0,
    delete_npys: bool = True,
) -> None:
    memmap = None
    start: List[int] = []
    length: List[int] = []
    filenames: List[Path] = []
    file_idx: List[int] = []
    shape: List[List[int]] = []

    npys = list(npys)

    for idx, npy in tqdm(list(enumerate(npys)), desc=f"Memmap: {target_filename.name}"):
        data = np.load(npy, allow_pickle=True)

        create_new = (memmap is None) or (
            max_len > 0 and (start[-1] + length[-1] > max_len)
        )
        if create_new:
            if max_len > 0:
                filenames.append(
                    target_filename.parent
                    / f"{target_filename.stem}_{len(filenames)}.npy"
                )
            else:
                filenames.append(target_filename)

            if memmap is not None:
                shape.append([start[-1] + length[-1]] + [l for l in data.shape[1:]])
                del memmap

            start.append(0)
            length.append(int(data.shape[0]))
            memmap = np.memmap(
                filenames[-1], dtype=data.dtype, mode="w+", shape=data.shape
            )
        else:
            start.append(start[-1] + length[-1])
            length.append(int(data.shape[0]))
            new_shape = tuple([start[-1] + length[-1]] + [l for l in data.shape[1:]])
            memmap = np.memmap(
                filenames[-1], dtype=data.dtype, mode="r+", shape=new_shape
            )

        file_idx.append(len(filenames) - 1)
        memmap[start[-1] : start[-1] + length[-1]] = data[:]
        memmap.flush()

        if delete_npys:
            try:
                Path(npy).unlink()
            except Exception:
                pass

    if memmap is not None:
        del memmap

    if len(shape) < len(filenames):
        shape.append([start[-1] + length[-1]] + [l for l in data.shape[1:]])

    filenames_rel = [f.name for f in filenames]
    np.savez(
        target_filename.parent / f"{target_filename.stem}_meta.npz",
        start=np.array(start),
        length=np.array(length),
        shape=np.array(shape, dtype=object),
        file_idx=np.array(file_idx),
        dtype=data.dtype,
        filenames=np.array(filenames_rel, dtype=object),
    )


def reformat_as_memmap(
    df: pd.DataFrame,
    target_filename: Path,
    data_folder: Union[None, Path] = None,
    annotation: bool = False,
    max_len: int = 0,
    delete_npys: bool = True,
    col_data: str = "data",
    col_rpeaks: str = "rpeaks",
    col_label: str = "label",
) -> pd.DataFrame:
    npys_data: List[Path] = []
    npys_rpeaks: List[Path] = []
    npys_label: List[Path] = []

    for _, row in df.iterrows():
        npys_data.append(
            (data_folder / row[col_data])
            if data_folder is not None
            else Path(row[col_data])
        )
        if col_rpeaks in row and pd.notnull(row[col_rpeaks]):
            npys_rpeaks.append(
                (data_folder / row[col_rpeaks])
                if data_folder is not None
                else Path(row[col_rpeaks])
            )
        if annotation:
            npys_label.append(
                (data_folder / row[col_label])
                if data_folder is not None
                else Path(row[col_label])
            )

    npys_to_memmap(npys_data, target_filename, max_len=max_len, delete_npys=delete_npys)
    if npys_rpeaks:
        rpeaks_target = target_filename.parent / f"{target_filename.stem}_rpeaks.npy"
        npys_to_memmap(
            npys_rpeaks, rpeaks_target, max_len=max_len, delete_npys=delete_npys
        )
    if annotation:
        label_target = target_filename.parent / f"{target_filename.stem}_label.npy"
        npys_to_memmap(
            npys_label, label_target, max_len=max_len, delete_npys=delete_npys
        )

    df_mapped = df.copy()
    df_mapped["data_original"] = df_mapped[col_data]
    df_mapped[col_data] = np.arange(len(df_mapped))

    if npys_rpeaks:
        df_mapped["rpeaks_original"] = df_mapped[col_rpeaks]
        df_mapped[col_rpeaks] = np.arange(len(df_mapped))

    df_mapped.to_pickle(target_filename.parent / f"df_{target_filename.stem}.pkl")
    return df_mapped


def save_dataset(
    df: pd.DataFrame,
    lbl_itos: Union[Dict, np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
    target_root: Union[str, Path],
    filename_postfix: str = "",
    protocol: int = 4,
) -> None:
    target_root = Path(target_root)
    target_root.mkdir(parents=True, exist_ok=True)
    df.to_pickle(target_root / f"df{filename_postfix}.pkl", protocol=protocol)
    if isinstance(lbl_itos, dict):
        with open(target_root / f"lbl_itos{filename_postfix}.pkl", "wb") as f:
            pickle.dump(lbl_itos, f, protocol=protocol)
    else:
        np.save(target_root / f"lbl_itos{filename_postfix}.npy", lbl_itos)
    np.save(target_root / f"mean{filename_postfix}.npy", mean)
    np.save(target_root / f"std{filename_postfix}.npy", std)


def dataset_get_stats(
    df: pd.DataFrame, col: str = "data", simple: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    if simple:
        return df[f"{col}_mean"].mean(), df[f"{col}_std"].mean()

    def _combine_two(x1, x2):
        mean1, var1, n1 = x1
        mean2, var2, n2 = x2
        mean = mean1 * n1 / (n1 + n2) + mean2 * n2 / (n1 + n2)
        var = (
            var1 * n1 / (n1 + n2)
            + var2 * n2 / (n1 + n2)
            + (n1 * n2) / ((n1 + n2) ** 2) * np.power(mean1 - mean2, 2)
        )
        return mean, var, (n1 + n2)

    means = list(df[f"{col}_mean"])
    vars_ = np.power(list(df[f"{col}_std"]), 2)
    lengths = list(df[f"{col}_length"])
    result = (means[0], vars_[0], lengths[0])
    for i in range(1, len(means)):
        result = _combine_two(result, (means[i], vars_[i], lengths[i]))
    pooled_mean, pooled_var, _ = result
    return pooled_mean, np.sqrt(pooled_var)


def resample_data(
    sigbufs: np.ndarray,
    channel_labels: List[str],
    fs: float,
    target_fs: float,
    channels: int = 12,
    channel_stoi: Union[None, Dict[str, int]] = None,
) -> np.ndarray:
    if fs != 500 or target_fs != 100 or channels != 12:
        raise ValueError("CPSC preprocessing requires 12 leads at 500 Hz and outputs 100 Hz.")
    sigbufs = np.asarray(sigbufs)
    if sigbufs.ndim != 2 or len(sigbufs) == 0 or not np.isfinite(sigbufs).all():
        raise ValueError("Expected a nonempty, finite time-by-lead signal.")
    if channel_stoi is not None and sorted(c.lower() for c in channel_labels) != sorted(channel_stoi):
        raise ValueError("Missing, duplicated or unexpected ECG leads.")
    # Crop or right-zero-pad before anti-aliased downsampling; never stretch time.
    native_length = int(round(10 * fs))
    sigbufs = np.asarray(sigbufs[:native_length], dtype=np.float32)
    if len(sigbufs) < native_length:
        sigbufs = np.pad(sigbufs, ((0, native_length - len(sigbufs)), (0, 0)))
    resampled = resample_poly(sigbufs, 1, 5, axis=0)
    channel_labels = [c.lower() for c in channel_labels]
    timesteps_new = int(round(10 * target_fs))
    if len(resampled) != timesteps_new:
        raise ValueError("Resampling did not produce the expected 10-second length.")

    if channel_stoi is not None:
        data = np.zeros((timesteps_new, channels), dtype=np.float32)
        for i, cl in enumerate(channel_labels):
            if cl in channel_stoi and channel_stoi[cl] < channels:
                data[:, channel_stoi[cl]] = resampled[:, i]
    else:
        if resampled.shape[1] != channels:
            raise ValueError("Unexpected number of input leads.")
        data = resampled.astype(np.float32)
    return data


def process_single_record(args: Tuple) -> Dict:
    (
        ecg_id,
        row,
        data_path,
        target_fs,
        channels,
        channel_stoi,
        target_root_cpsc,
    ) = args

    filename_path = Path(data_path) / ecg_id
    out_name = Path(ecg_id + ".npy")
    out_rpeaks_name = Path(ecg_id + "_rpeaks.npy")

    target_file = target_root_cpsc / out_name
    rpeaks_file = target_root_cpsc / out_rpeaks_name

    record = wfdb.rdrecord(str(filename_path), physical=False)
    if record.fs != 500 or record.n_sig != 12:
        raise ValueError(f"Unexpected native format for {ecg_id}")
    if record.checksum is not None and not np.array_equal(
        np.asarray(record.calc_checksum()) % 65536, np.asarray(record.checksum) % 65536
    ):
        raise ValueError(f"WFDB checksum mismatch: {ecg_id}")
    if not target_file.exists() or not rpeaks_file.exists():
        try:
            sigbufs = record.dac()
            data = resample_data(
                sigbufs=sigbufs,
                channel_stoi=channel_stoi,
                channel_labels=record.sig_name,
                fs=record.fs,
                target_fs=target_fs,
                channels=channels,
            )

            rpeaks_mask = np.zeros_like(data, dtype=np.bool_)
            for c in range(channels):
                try:
                    _, info = nk.ecg_peaks(data[:, c], sampling_rate=target_fs)
                    peaks = info["ECG_R_Peaks"]
                    rpeaks_mask[peaks, c] = True
                except Exception:
                    pass

            np.save(target_file, data)
            np.save(rpeaks_file, rpeaks_mask)
        except Exception as e:
            raise RuntimeError(f"Error processing {ecg_id}") from e
    else:
        data = np.load(target_file)
    if data.shape != (1000, 12) or data.dtype != np.float32 or not np.isfinite(data).all():
        raise ValueError(f"Invalid processed signal: {ecg_id}")

    return {
        "ecg_id": ecg_id,
        "filename": str(out_name),
        "rpeaks_filename": str(out_rpeaks_name),
        "mean": np.mean(data, axis=0),
        "std": np.std(data, axis=0),
        "length": len(data),
        "native_length": record.sig_len,
        "native_fs": record.fs,
    }


def load_cpsc_metadata(data_path: Path):
    ref_csv = Path(data_path) / "REFERENCE.csv"
    df_cpsc = pd.read_csv(ref_csv)

    def extract_labels(row):
        labels = []
        for col in ["First_label", "Second_label", "Third_label"]:
            if col in row and pd.notnull(row[col]):
                labels.append(str(int(row[col])))
        return labels

    df_cpsc["label_cpsc"] = df_cpsc.apply(extract_labels, axis=1)
    df_cpsc["dataset"] = "cpsc2018"
    df_cpsc.set_index("Recording", inplace=True)
    if len(df_cpsc) != 6877 or not df_cpsc.index.is_unique:
        raise ValueError("Expected exactly 6,877 unique CPSC records")

    all_labels = set([x for sublist in df_cpsc["label_cpsc"] for x in sublist])
    lbl_itos_cpsc = {"label_cpsc": np.array(sorted(list(all_labels)))}
    lbl_stoi = {s: i for i, s in enumerate(lbl_itos_cpsc["label_cpsc"])}
    df_cpsc["label_cpsc_filtered_numeric"] = df_cpsc["label_cpsc"].apply(
        lambda x: [lbl_stoi[y] for y in x]
    )

    num_classes = len(lbl_itos_cpsc["label_cpsc"])
    Y = np.zeros((len(df_cpsc), num_classes), dtype=int)
    for i, labels in enumerate(df_cpsc["label_cpsc_filtered_numeric"]):
        Y[i, labels] = 1

    # Keep REFERENCE.csv order and seed 42 to reproduce the selected folds.
    mskf = MultilabelStratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    df_cpsc['strat_fold'] = 0
    for fold, (_, test_idx) in enumerate(mskf.split(X=np.zeros(len(df_cpsc)), y=Y), 1):
        df_cpsc.iloc[test_idx, df_cpsc.columns.get_loc('strat_fold')] = fold

    return df_cpsc, lbl_itos_cpsc


def prepare_data_cpsc(
    data_path: Path,
    target_fs: int = 100,
    channels: int = 12,
    target_folder: Union[None, Path] = None,
    workers: int = 8,
) -> None:
    if target_fs != 100 or channels != 12:
        raise ValueError("CPSC output is fixed to 100 Hz and 12 leads.")
    target_root_cpsc = Path(".") if target_folder is None else Path(target_folder)
    target_root_cpsc.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": "zeropad_v1", "duration_seconds": 10,
        "crop": "first_10_seconds", "padding": "right_zero_at_native_rate",
        "resampling": "scipy.signal.resample_poly", "target_fs": target_fs,
        "channels": channels,
        "raw_source": str(Path(data_path).resolve()),
        "reference_csv_sha256": hashlib.sha256((Path(data_path)/'REFERENCE.csv').read_bytes()).hexdigest(),
        "resampling_options": {"window": ["kaiser", 5.0], "padtype": "constant"},
    }
    raw_files = sorted(Path(data_path).glob('A*.*'))
    inventory = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                 for p in raw_files if p.suffix in ('.hea', '.mat')]
    manifest['raw_inventory_sha256'] = hashlib.sha256(json.dumps(inventory).encode()).hexdigest()

    # A partial build is not a validated training cache.
    manifest_path = target_root_cpsc / "build_config.json"
    source_manifest = Path(data_path)/'download_manifest.json'
    if source_manifest.exists():
        manifest['source_manifest_sha256'] = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Preprocessing cache version mismatch; use a new output directory.")
    elif any(target_root_cpsc.iterdir()):
        raise ValueError("Unversioned preprocessing cache; use a new empty output directory.")

    df_cpsc, lbl_itos_cpsc = load_cpsc_metadata(data_path)
    for suffix in ('.hea', '.mat'):
        if {p.stem for p in raw_files if p.suffix == suffix} != set(df_cpsc.index):
            raise ValueError(f'Raw {suffix} files do not match REFERENCE.csv')
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    snomed = {'1': '426783006', '2': '164889003', '3': '270492004',
              '4': '164909002', '5': '59118001', '6': '284470004',
              '7': '164884008', '8': '429622005', '9': '164931005'}
    for ecg_id, row in df_cpsc.iterrows():
        header = wfdb.rdheader(str(Path(data_path)/ecg_id))
        diagnosis = [c.split(':', 1)[1].strip() for c in header.comments if c.startswith('Dx:')]
        if len(diagnosis) != 1 or set(diagnosis[0].replace(' ', '').split(',')) != {snomed[x] for x in row['label_cpsc']}:
            raise ValueError(f'Original header/reference diagnosis mismatch: {ecg_id}')
    print('Verified all 6,877 record IDs, original diagnoses and reference labels.', flush=True)

    tasks = [
        (
            ecg_id,
            row,
            data_path,
            target_fs,
            channels,
            CHANNEL_STOI_DEFAULT,
            target_root_cpsc,
        )
        for ecg_id, row in df_cpsc.iterrows()
    ]

    results = []
    max_workers = workers

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_record, task): task for task in tasks}
        for future in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(tasks),
            desc="Processing ECGs & R-peaks",
        ):
            res = future.result()
            if res is not None:
                results.append(res)

    results_df = pd.DataFrame(results).set_index("ecg_id")
    df_cpsc["data"] = results_df["filename"]
    df_cpsc["rpeaks"] = results_df["rpeaks_filename"]
    df_cpsc["data_mean"] = results_df["mean"]
    df_cpsc["data_std"] = results_df["std"]
    df_cpsc["data_length"] = results_df["length"]

    if len(results_df) != len(df_cpsc) or df_cpsc['data'].isna().any():
        raise RuntimeError('Incomplete CPSC preprocessing; cache will not be released')
    df_cpsc['native_length'] = results_df['native_length']
    df_cpsc['native_fs'] = results_df['native_fs']

    mean_cpsc, std_cpsc = dataset_get_stats(df_cpsc, simple=False)
    save_dataset(df_cpsc, lbl_itos_cpsc, mean_cpsc, std_cpsc, target_root_cpsc)

    return df_cpsc, lbl_itos_cpsc, mean_cpsc, std_cpsc


def main():
    parser = argparse.ArgumentParser(description='CPSC first-10-second crop/right zero padding: 500 Hz to 100 Hz')
    parser.add_argument('--data-root', type=Path, default=PROJECT_ROOT.parent/'Dataset/cpsc')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT/'dataset/CPSC_fs100_zeropad_v1')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f'Output already exists; will not overwrite: {args.output}')
    import fcntl
    lock = args.output.with_suffix('.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    staging = args.output.with_name(args.output.name + '_building')
    df, labels, mean, std = prepare_data_cpsc(args.data_root, target_folder=staging,
                                           workers=args.workers)
    reformat_as_memmap(df, staging/'memmap.npy', data_folder=staging, delete_npys=False)
    signals = np.memmap(staging/'memmap.npy', mode='r', dtype=np.float32, shape=(6877, 1000, 12))
    if not np.isfinite(signals).all():
        raise ValueError('Nonfinite signal in final memmap')

    from collections import Counter
    counts = Counter()
    for i, (ecg_id, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc='Verify final memmap')):
        raw, header = wfdb.rdsamp(str(args.data_root/ecg_id))
        ordered = raw[:, [header['sig_name'].index(c) for c in ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']]]
        native = np.zeros((5000,12), dtype=np.float32)
        n = min(5000, len(ordered))
        native[:n] = ordered[:n]
        expected = resample_poly(native, 1, 5, axis=0)
        np.testing.assert_array_equal(signals[i], expected)
        counts['padded' if len(raw)<5000 else 'cropped' if len(raw)>5000 else 'unchanged_duration'] += 1
    del signals
    report = dict(records=len(df), shape=[len(df),1000,12], sampling_rate=100,
                  duration_actions=dict(counts), all_finite=True, all_raw_signals_verified=True,
                  all_wfdb_checksums_verified=True,
                  fold_source="MultilabelStratifiedKFold(random_state=42)",
                  fold_counts={str(k):int(v) for k,v in df.strat_fold.value_counts().sort_index().items()},
                  raw_source=str(args.data_root.resolve()),
                  native_duration_seconds={'min':float(df.native_length.min()/500),
                                           'max':float(df.native_length.max()/500)},
                  preprocessing_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  completed_at=time.time())
    (staging/'validation.json').write_text(json.dumps(report, indent=2)+'\n')
    manifest = json.loads((staging/'build_config.json').read_text())
    manifest.update(complete=True, records=len(df), validated=True,
                    source='User-provided CPSC 2018 WFDB records and REFERENCE.csv')
    (staging/'preprocessing.json').write_text(json.dumps(manifest, indent=2)+'\n')
    for path in staging.glob('A*.npy'):
        path.unlink()
    staging.rename(args.output)
    print(json.dumps(report, indent=2), flush=True)
    print(f'Completed verified cache: {args.output}', flush=True)


if __name__ == '__main__':
    main()
