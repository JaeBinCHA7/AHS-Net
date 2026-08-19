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

try:
    import pickle5 as pickle
except ImportError:
    import pickle

# -----------------------------------------------------------------------------
# 1. Constants & Defaults
# -----------------------------------------------------------------------------

# 12-lead ECG channel index mapping
CHANNEL_STOI_DEFAULT: Dict[str, int] = {
    "i": 0, "ii": 1, "iii": 2,
    "avr": 3, "avl": 4, "avf": 5,
    "v1": 6, "v2": 7, "v3": 8,
    "v4": 9, "v5": 10, "v6": 11
}


# -----------------------------------------------------------------------------
# 2. Memmap Utilities (memory optimization)
# -----------------------------------------------------------------------------

def npys_to_memmap(npys: Iterable[Path],
                   target_filename: Path,
                   max_len: int = 0,
                   delete_npys: bool = True) -> None:
    """Merge multiple .npy files into a single memmap file, streaming from disk to avoid OOM."""
    memmap = None
    start: List[int] = []
    length: List[int] = []
    filenames: List[Path] = []
    file_idx: List[int] = []
    shape: List[List[int]] = []

    npys = list(npys)

    for idx, npy in tqdm(list(enumerate(npys)), desc=f"Memmap: {target_filename.name}"):
        data = np.load(npy, allow_pickle=True)

        create_new = (memmap is None) or (max_len > 0 and (start[-1] + length[-1] > max_len))
        if create_new:
            if max_len > 0:
                filenames.append(target_filename.parent / f"{target_filename.stem}_{len(filenames)}.npy")
            else:
                filenames.append(target_filename)

            if memmap is not None:
                shape.append([start[-1] + length[-1]] + [l for l in data.shape[1:]])
                del memmap

            start.append(0)
            length.append(int(data.shape[0]))
            memmap = np.memmap(filenames[-1], dtype=data.dtype, mode='w+', shape=data.shape)

        else:
            start.append(start[-1] + length[-1])
            length.append(int(data.shape[0]))
            new_shape = tuple([start[-1] + length[-1]] + [l for l in data.shape[1:]])
            memmap = np.memmap(filenames[-1], dtype=data.dtype, mode='r+', shape=new_shape)

        file_idx.append(len(filenames) - 1)
        memmap[start[-1]: start[-1] + length[-1]] = data[:]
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
        filenames=np.array(filenames_rel, dtype=object)
    )


def reformat_as_memmap(df: pd.DataFrame,
                       target_filename: Path,
                       data_folder: Union[None, Path] = None,
                       annotation: bool = False,
                       max_len: int = 0,
                       delete_npys: bool = True,
                       col_data: str = "data",
                       col_rpeaks: str = "rpeaks",
                       col_label: str = "label") -> pd.DataFrame:
    """Convert per-row npy file paths in df to memmap storage and return an index-mapped DataFrame."""
    npys_data: List[Path] = []
    npys_rpeaks: List[Path] = []
    npys_label: List[Path] = []

    for _, row in df.iterrows():
        npys_data.append((data_folder / row[col_data]) if data_folder is not None else Path(row[col_data]))
        if col_rpeaks in row and pd.notnull(row[col_rpeaks]):
            npys_rpeaks.append((data_folder / row[col_rpeaks]) if data_folder is not None else Path(row[col_rpeaks]))
        if annotation:
            npys_label.append((data_folder / row[col_label]) if data_folder is not None else Path(row[col_label]))

    npys_to_memmap(npys_data, target_filename, max_len=max_len, delete_npys=delete_npys)

    if npys_rpeaks:
        rpeaks_target = target_filename.parent / f"{target_filename.stem}_rpeaks.npy"
        npys_to_memmap(npys_rpeaks, rpeaks_target, max_len=max_len, delete_npys=delete_npys)

    if annotation:
        label_target = target_filename.parent / f"{target_filename.stem}_label.npy"
        npys_to_memmap(npys_label, label_target, max_len=max_len, delete_npys=delete_npys)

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

def save_dataset(df: pd.DataFrame,
                 lbl_itos: Union[Dict, np.ndarray],
                 mean: np.ndarray,
                 std: np.ndarray,
                 target_root: Union[str, Path],
                 filename_postfix: str = "",
                 protocol: int = 4) -> None:
    """Save the processed DataFrame, label mapping, and mean/std stats to disk."""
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


def load_dataset(target_root: Union[str, Path],
                 filename_postfix: str = "",
                 df_mapped: bool = True) -> Tuple[pd.DataFrame, Union[Dict, np.ndarray], np.ndarray, np.ndarray]:
    """Load a saved dataset's DataFrame, label mapping, and mean/std stats."""
    target_root = Path(target_root)
    df_path = target_root / (f"df_memmap{filename_postfix}.pkl" if df_mapped else f"df{filename_postfix}.pkl")
    
    with open(df_path, "rb") as f:
        df = pickle.load(f)
        
    lbl_pkl = target_root / f"lbl_itos{filename_postfix}.pkl"
    if lbl_pkl.exists():
        with open(lbl_pkl, "rb") as f:
            lbl_itos = pickle.load(f)
    else:
        lbl_itos = np.load(target_root / f"lbl_itos{filename_postfix}.npy", allow_pickle=True)
        
    mean = np.load(target_root / f"mean{filename_postfix}.npy")
    std = np.load(target_root / f"std{filename_postfix}.npy")
    
    return df, lbl_itos, mean, std


def dataset_get_stats(df: pd.DataFrame,
                      col: str = "data",
                      simple: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dataset mean/std; simple=False uses pooled variance for an exact combined statistic."""
    if simple:
        return df[f"{col}_mean"].mean(), df[f"{col}_std"].mean()

    def _combine_two(x1, x2):
        mean1, var1, n1 = x1
        mean2, var2, n2 = x2
        mean = mean1 * n1 / (n1 + n2) + mean2 * n2 / (n1 + n2)
        var = (var1 * n1 / (n1 + n2)
               + var2 * n2 / (n1 + n2)
               + (n1 * n2) / ((n1 + n2) ** 2) * np.power(mean1 - mean2, 2))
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

def resample_data(sigbufs: np.ndarray,
                  channel_labels: List[str],
                  fs: float,
                  target_fs: float,
                  channels: int = 8,
                  channel_stoi: Union[None, Dict[str, int]] = None,
                  skimage_transform: bool = True,
                  interpolation_order: int = 3) -> np.ndarray:
    """Resample a raw ECG signal to target_fs."""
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
                        sigbufs[:, i], timesteps_new / len(sigbufs), order=interpolation_order
                    ).astype(np.float32)
    else:
        if skimage_transform:
            data = transform.resize(sigbufs, (timesteps_new, channels), order=interpolation_order).astype(np.float32)
        else:
            data = zoom(sigbufs, (timesteps_new / len(sigbufs), 1), order=interpolation_order).astype(np.float32)

    return data


def process_single_record(args: Tuple) -> Dict:
    """Process one record for multiprocessing: load via wfdb, resample, extract R-peaks with neurokit2, and save as .npy."""
    ecg_id, row, data_path, target_fs, channels, channel_stoi, skimage_transform, target_root_ptb_xl = args
    
    filename_path = Path(data_path / row["filename_lr"]) if target_fs <= 100 else Path(data_path / row["filename_hr"])
    out_name = Path(filename_path.stem + ".npy")
    out_rpeaks_name = Path(filename_path.stem + "_rpeaks.npy")
    
    target_file = target_root_ptb_xl / out_name
    rpeaks_file = target_root_ptb_xl / out_rpeaks_name

    if not target_file.exists() or not rpeaks_file.exists():
        sigbufs, header = wfdb.rdsamp(str(filename_path))
        data = resample_data(
            sigbufs=sigbufs,
            channel_stoi=channel_stoi,
            channel_labels=header["sig_name"],
            fs=header["fs"],
            target_fs=target_fs,
            channels=channels,
            skimage_transform=skimage_transform
        )
        
        rpeaks_mask = np.zeros_like(data, dtype=np.bool_)

        for c in range(channels):
            try:
                _, info = nk.ecg_peaks(data[:, c], sampling_rate=target_fs)
                peaks = info["ECG_R_Peaks"]
                rpeaks_mask[peaks, c] = True
            except Exception:
                pass  # Skip channels where R-peak extraction fails due to noise

        np.save(target_file, data)
        np.save(rpeaks_file, rpeaks_mask)
    else:
        data = np.load(target_file)

    return {
        "ecg_id": ecg_id,
        "filename": str(out_name),
        "rpeaks_filename": str(out_rpeaks_name),
        "mean": np.mean(data, axis=0),
        "std": np.std(data, axis=0),
        "length": len(data)
    }


# -----------------------------------------------------------------------------
# 5. Dataset Parsing & Pipeline Controller
# -----------------------------------------------------------------------------

def filter_ptb_xl(df: pd.DataFrame,
                  min_cnt: int = 0,
                  categories: List[str] = None) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Filter and numerically encode PTB-XL labels."""
    if categories is None:
        categories = [
            "label_all", "label_diag", "label_form", "label_rhythm",
            "label_diag_subclass", "label_diag_superclass"
        ]

    def _select_labels(labels: Iterable[List[str]], min_cnt_: int = 0) -> List[str]:
        lbl, cnt = np.unique([item for sublist in list(labels) for item in sublist], return_counts=True)
        return list(lbl[np.where(cnt >= min_cnt_)[0]])

    df_ptb_xl = df.copy()
    lbl_itos_ptb_xl: Dict[str, np.ndarray] = {}

    for selection in categories:
        label_selected = _select_labels(df_ptb_xl[selection], min_cnt_=min_cnt)
        filt_col = f"{selection}_filtered"
        df_ptb_xl[filt_col] = df_ptb_xl[selection].apply(lambda x: [y for y in x if y in label_selected])
        lbl_itos_ptb_xl[selection] = np.array(list(set([x for sublist in df_ptb_xl[filt_col] for x in sublist])))
        
        lbl_stoi = {s: i for i, s in enumerate(lbl_itos_ptb_xl[selection])}
        df_ptb_xl[f"{selection}_filtered_numeric"] = df_ptb_xl[filt_col].apply(lambda x: [lbl_stoi[y] for y in x])

    return df_ptb_xl, lbl_itos_ptb_xl


def prepare_data_ptb_xl(data_path: Path,
                        min_cnt: int = 0,
                        target_fs: int = 100,
                        channels: int = 8,
                        channel_stoi: Dict[str, int] = CHANNEL_STOI_DEFAULT,
                        target_folder: Union[None, Path] = None,
                        skimage_transform: bool = True,
                        recreate_data: bool = True,
                        train_ratio: float = 1.0
                        ) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Run the full PTB-XL preprocessing pipeline: parse metadata, preprocess in parallel, compute stats, and save."""
    target_root_ptb_xl = Path(".") if target_folder is None else Path(target_folder)
    target_root_ptb_xl.mkdir(parents=True, exist_ok=True)

    if recreate_data:
        ptb_xl_csv = Path(data_path) / "ptbxl_database.csv"
        df_ptb_xl = pd.read_csv(ptb_xl_csv, index_col="ecg_id")
        df_ptb_xl.scp_codes = df_ptb_xl.scp_codes.apply(lambda x: eval(str(x).replace("nan", "np.nan")))

        ptb_xl_label_df = pd.read_csv(Path(data_path) / "scp_statements.csv").set_index("Unnamed: 0")
        ptb_xl_label_diag = ptb_xl_label_df[ptb_xl_label_df.diagnostic > 0]
        ptb_xl_label_form = ptb_xl_label_df[ptb_xl_label_df.form > 0]
        ptb_xl_label_rhythm = ptb_xl_label_df[ptb_xl_label_df.rhythm > 0]

        diag_class_mapping = {}
        diag_subclass_mapping = {}
        for sid, row in ptb_xl_label_diag.iterrows():
            if isinstance(row["diagnostic_class"], str):
                diag_class_mapping[sid] = row["diagnostic_class"]
            if isinstance(row["diagnostic_subclass"], str):
                diag_subclass_mapping[sid] = row["diagnostic_subclass"]

        # Labeling mapping
        df_ptb_xl["label_all"] = df_ptb_xl.scp_codes.apply(lambda x: [y for y in x.keys()])
        df_ptb_xl["label_diag"] = df_ptb_xl.scp_codes.apply(lambda x: [y for y in x.keys() if y in ptb_xl_label_diag.index])
        df_ptb_xl["label_form"] = df_ptb_xl.scp_codes.apply(lambda x: [y for y in x.keys() if y in ptb_xl_label_form.index])
        df_ptb_xl["label_rhythm"] = df_ptb_xl.scp_codes.apply(lambda x: [y for y in x.keys() if y in ptb_xl_label_rhythm.index])

        df_ptb_xl["label_diag_subclass"] = df_ptb_xl.label_diag.apply(lambda x: [diag_subclass_mapping[y] for y in x if y in diag_subclass_mapping])
        df_ptb_xl["label_diag_superclass"] = df_ptb_xl.label_diag.apply(lambda x: [diag_class_mapping[y] for y in x if y in diag_class_mapping])
        df_ptb_xl["dataset"] = "ptb_xl"

        df_ptb_xl, lbl_itos_ptb_xl = filter_ptb_xl(df_ptb_xl, min_cnt=min_cnt)

        # Subsample the train split to train_ratio, preserving class balance
        if train_ratio < 1.0:
            from sklearn.model_selection import train_test_split
            train_mask = df_ptb_xl.strat_fold <= 8
            train_df = df_ptb_xl[train_mask].copy()
            other_df = df_ptb_xl[~train_mask].copy()

            # Multi-label data, so stratify on the first subclass label as a proxy
            train_df['strat_label'] = train_df['label_diag_subclass'].apply(lambda x: x[0] if len(x) > 0 else 'NONE')

            # train_test_split's stratify needs >= 2 samples per class; merge rare classes into 'NONE'
            strat_counts = train_df['strat_label'].value_counts()
            rare_classes = strat_counts[strat_counts < 2].index
            train_df.loc[train_df['strat_label'].isin(rare_classes), 'strat_label'] = 'NONE'

            train_sampled, _ = train_test_split(train_df, train_size=train_ratio, stratify=train_df['strat_label'], random_state=42)
            df_ptb_xl = pd.concat([train_sampled.drop(columns=['strat_label']), other_df]).sort_index()

        tasks = [
            (ecg_id, row, data_path, target_fs, channels, channel_stoi, skimage_transform, target_root_ptb_xl)
            for ecg_id, row in df_ptb_xl.iterrows()
        ]

        results = []
        max_workers = os.cpu_count()

        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_single_record, task): task for task in tasks}
            
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(tasks), desc="Processing ECGs & R-peaks"):
                results.append(future.result())

        results_df = pd.DataFrame(results).set_index("ecg_id")
        df_ptb_xl["data"] = results_df["filename"]
        df_ptb_xl["rpeaks"] = results_df["rpeaks_filename"]
        df_ptb_xl["data_mean"] = results_df["mean"]
        df_ptb_xl["data_std"] = results_df["std"]
        df_ptb_xl["data_length"] = results_df["length"]

        mean_ptb_xl, std_ptb_xl = dataset_get_stats(df_ptb_xl)
        save_dataset(df_ptb_xl, lbl_itos_ptb_xl, mean_ptb_xl, std_ptb_xl, target_root_ptb_xl)

    else:
        df_ptb_xl, lbl_itos_ptb_xl, mean_ptb_xl, std_ptb_xl = load_dataset(target_root_ptb_xl, df_mapped=False)

    return df_ptb_xl, lbl_itos_ptb_xl, mean_ptb_xl, std_ptb_xl


# -----------------------------------------------------------------------------
# 6. Entrypoint
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    target_fs = 100
    train_ratio = 0.75  # keep 75% of the train split

    data_root = Path('../Dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/')
    target_root = Path("./dataset")

    folder_name = f"PTBXL_fs{target_fs}_{train_ratio}" if train_ratio < 1.0 else f"PTBXL_fs{target_fs}"
    target_folder = target_root / folder_name
    target_folder.mkdir(parents=True, exist_ok=True)

    # Stage 1: parse metadata and resample signals (parallel)
    df, lbl_itos, mean, std = prepare_data_ptb_xl(
        data_path=data_root,
        target_fs=target_fs,
        channels=12,
        channel_stoi=CHANNEL_STOI_DEFAULT,
        target_folder=target_folder,
        train_ratio=train_ratio
    )

    # Stage 2: merge signal and R-peaks arrays into a single memmap file for efficient I/O
    reformat_as_memmap(
        df,
        target_folder / "memmap.npy",
        data_folder=target_folder,
        delete_npys=True,
        col_rpeaks="rpeaks"
    )