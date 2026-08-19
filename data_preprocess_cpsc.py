import os
import concurrent.futures
from pathlib import Path
from typing import Dict, List, Tuple, Union, Iterable

import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
from skimage import transform
from scipy.ndimage import zoom
from tqdm.auto import tqdm

from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

try:
    import pickle5 as pickle
except ImportError:
    import pickle

# -----------------------------------------------------------------------------
# 1. Constants & Defaults
# -----------------------------------------------------------------------------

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

# -----------------------------------------------------------------------------
# 2. Memmap Utilities (memory optimization)
# -----------------------------------------------------------------------------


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


# -----------------------------------------------------------------------------
# 3. Dataset I/O & Statistics Helpers
# -----------------------------------------------------------------------------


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


# -----------------------------------------------------------------------------
# 4. Signal Processing & Parallel Worker
# -----------------------------------------------------------------------------


def resample_data(
    sigbufs: np.ndarray,
    channel_labels: List[str],
    fs: float,
    target_fs: float,
    channels: int = 12,
    channel_stoi: Union[None, Dict[str, int]] = None,
    skimage_transform: bool = True,
    interpolation_order: int = 3,
) -> np.ndarray:
    channel_labels = [c.lower() for c in channel_labels]
    factor = float(target_fs) / float(fs)
    timesteps_new = int(len(sigbufs) * factor)

    if channel_stoi is not None:
        data = np.zeros((timesteps_new, channels), dtype=np.float32)
        for i, cl in enumerate(channel_labels):
            if cl in channel_stoi and channel_stoi[cl] < channels:
                if skimage_transform:
                    data[:, channel_stoi[cl]] = transform.resize(
                        sigbufs[:, i], (timesteps_new,), order=interpolation_order
                    ).astype(np.float32)
                else:
                    data[:, channel_stoi[cl]] = zoom(
                        sigbufs[:, i],
                        timesteps_new / len(sigbufs),
                        order=interpolation_order,
                    ).astype(np.float32)
    else:
        if skimage_transform:
            data = transform.resize(
                sigbufs, (timesteps_new, channels), order=interpolation_order
            ).astype(np.float32)
        else:
            data = zoom(
                sigbufs, (timesteps_new / len(sigbufs), 1), order=interpolation_order
            ).astype(np.float32)
    return data


def process_single_record(args: Tuple) -> Dict:
    (
        ecg_id,
        row,
        data_path,
        target_fs,
        channels,
        channel_stoi,
        skimage_transform,
        target_root_cpsc,
    ) = args

    filename_path = Path(data_path) / ecg_id
    out_name = Path(ecg_id + ".npy")
    out_rpeaks_name = Path(ecg_id + "_rpeaks.npy")

    target_file = target_root_cpsc / out_name
    rpeaks_file = target_root_cpsc / out_rpeaks_name

    if not target_file.exists() or not rpeaks_file.exists():
        try:
            sigbufs, header = wfdb.rdsamp(str(filename_path))
            data = resample_data(
                sigbufs=sigbufs,
                channel_stoi=channel_stoi,
                channel_labels=header["sig_name"],
                fs=header["fs"],
                target_fs=target_fs,
                channels=channels,
                skimage_transform=skimage_transform,
            )

            # Normalize to a fixed-length signal
            target_length = target_fs * 10

            if len(data) > target_length:
                data = data[:target_length, :]
            elif len(data) < target_length:
                # Zero-order hold interpolation to stretch to the target length
                zoom_factor = target_length / len(data)
                data = zoom(data, (zoom_factor, 1), order=0).astype(np.float32)

                # Safety net: zoom can leave the length off by a sample or two
                # due to float rounding
                if len(data) > target_length:
                    data = data[:target_length, :]
                elif len(data) < target_length:
                    pad_len = target_length - len(data)
                    data = np.pad(data, ((0, pad_len), (0, 0)), mode="edge")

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
            print(f"Error processing {ecg_id}: {e}")
            return None
    else:
        data = np.load(target_file)

    return {
        "ecg_id": ecg_id,
        "filename": str(out_name),
        "rpeaks_filename": str(out_rpeaks_name),
        "mean": np.mean(data, axis=0),
        "std": np.std(data, axis=0),
        "length": len(data),
    }


# -----------------------------------------------------------------------------
# 5. CPSC Dataset Pipeline Controller
# -----------------------------------------------------------------------------


def prepare_data_cpsc(
    data_path: Path,
    target_fs: int = 100,
    channels: int = 12,
    target_folder: Union[None, Path] = None,
) -> None:
    target_root_cpsc = Path(".") if target_folder is None else Path(target_folder)
    target_root_cpsc.mkdir(parents=True, exist_ok=True)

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

    mskf = MultilabelStratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    df_cpsc["strat_fold"] = 0

    for fold, (_, test_idx) in enumerate(mskf.split(X=np.zeros(len(df_cpsc)), y=Y), 1):
        df_cpsc.iloc[test_idx, df_cpsc.columns.get_loc("strat_fold")] = fold

    tasks = [
        (
            ecg_id,
            row,
            data_path,
            target_fs,
            channels,
            CHANNEL_STOI_DEFAULT,
            False,
            target_root_cpsc,
        )
        for ecg_id, row in df_cpsc.iterrows()
    ]

    results = []
    max_workers = os.cpu_count()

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

    df_cpsc = df_cpsc.dropna(subset=["data"])

    mean_cpsc, std_cpsc = dataset_get_stats(df_cpsc, simple=False)
    save_dataset(df_cpsc, lbl_itos_cpsc, mean_cpsc, std_cpsc, target_root_cpsc)

    return df_cpsc, lbl_itos_cpsc, mean_cpsc, std_cpsc


# -----------------------------------------------------------------------------
# 6. Entrypoint
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    target_fs = 100
    data_root = Path("../Dataset/cpsc/")
    target_root = Path("./dataset")
    target_folder = target_root / f"CPSC_fs{target_fs}"
    target_folder.mkdir(parents=True, exist_ok=True)

    df, lbl_itos, mean, std = prepare_data_cpsc(
        data_path=data_root,
        target_fs=target_fs,
        channels=12,
        target_folder=target_folder,
    )

    reformat_as_memmap(
        df,
        target_folder / "memmap.npy",
        data_folder=target_folder,
        delete_npys=True,
        col_rpeaks="rpeaks",
    )
