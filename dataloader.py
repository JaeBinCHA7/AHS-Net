import os
import logging
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from scipy.signal import butter, lfilter

try:
    import pickle5 as pickle
except ImportError:
    import pickle

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
def create_logger(name: str) -> logging.Logger:
    """Create a colored console logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler()

    BEIGE, VIOLET, OKBLUE, ANTHRAZIT, ENDC = [
        '\033[32m', '\033[35m', '\033[94m', '\033[90m', '\033[0m'
    ]
    fmt = (BEIGE + '%(asctime)s ' + VIOLET + '%(name)s:' +
           OKBLUE + '%(lineno)s ' + ANTHRAZIT + '%(levelname)s: ' +
           ENDC + ' %(message)s')
    ch.setFormatter(logging.Formatter(fmt))
    logger.addHandler(ch)
    logger.propagate = False
    return logger

logger = create_logger(__name__)

# -----------------------------------------------------------------------------
# Dataset artifacts loader
# -----------------------------------------------------------------------------
def load_dataset(target_root: str, filename_postfix: str = "", df_mapped: bool = True):
    """Load dataset artifacts (df, lbl_itos, mean, std)."""
    target_root_path = Path(target_root)

    if df_mapped:
        with open(target_root_path / ("df_memmap" + filename_postfix + ".pkl"), "rb") as f:
            df = pickle.load(f)
    else:
        with open(target_root_path / ("df" + filename_postfix + ".pkl"), "rb") as f:
            df = pickle.load(f)

    lbl_pkl = target_root_path / ("lbl_itos" + filename_postfix + ".pkl")
    if lbl_pkl.exists():
        with open(lbl_pkl, "rb") as infile:
            lbl_itos = pickle.load(infile)
    else:
        lbl_itos = np.load(target_root_path / ("lbl_itos" + filename_postfix + ".npy"), allow_pickle=True)

    mean = np.load(target_root_path / ("mean" + filename_postfix + ".npy"))
    std = np.load(target_root_path / ("std" + filename_postfix + ".npy"))
    return df, lbl_itos, mean, std


def multihot_encode(x: List[int], num_classes: int) -> np.ndarray:
    """Multi-hot encode a list/array of class indices of length C."""
    res = np.zeros(num_classes, dtype=np.float32)
    if len(x) > 0:
        res[x] = 1
    return res

# -----------------------------------------------------------------------------
# Noise Injection Module for Robustness Testing
# -----------------------------------------------------------------------------
class ECGNoiseInjector:
    def __init__(self, fs=100):
        self.fs = fs

    def generate_bw(self, seq_len, num_leads):
        t = np.arange(seq_len) / self.fs
        # Independent phase per lead
        phi1 = np.random.uniform(0, 2*np.pi, size=(num_leads, 1))
        phi2 = np.random.uniform(0, 2*np.pi, size=(num_leads, 1))
        
        n_bw = 0.7 * np.sin(2 * np.pi * 0.15 * t + phi1) + 0.3 * np.sin(2 * np.pi * 0.35 * t + phi2)
        return n_bw.T.astype(np.float32)

    def generate_emg(self, seq_len, num_leads):
        noise = np.random.normal(0, 1, size=(seq_len, num_leads))
        nyq = 0.5 * self.fs
        normal_cutoff = 45 / nyq
        b, a = butter(5, normal_cutoff, btype='low', analog=False)
        n_emg = lfilter(b, a, noise, axis=0)
        return n_emg.astype(np.float32)

    def generate_pli(self, seq_len, num_leads, freq):
        t = np.arange(seq_len) / self.fs
        theta = np.random.uniform(0, 2*np.pi, size=(num_leads, 1))
        n_pli = np.sin(2 * np.pi * freq * t + theta)
        return n_pli.T.astype(np.float32)

    def inject_noise(self, signal, noise_type, target_snr):
        seq_len, num_leads = signal.shape
        if noise_type == 'bw':
            N = self.generate_bw(seq_len, num_leads)
        elif noise_type == 'emg':
            N = self.generate_emg(seq_len, num_leads)
        elif noise_type == 'pli_50':
            N = self.generate_pli(seq_len, num_leads, 50.0)
        elif noise_type == 'pli_40':
            N = self.generate_pli(seq_len, num_leads, 40.0)
        elif noise_type == 'hybrid':
            n_bw = self.generate_bw(seq_len, num_leads)
            n_emg = self.generate_emg(seq_len, num_leads)
            n_pli = self.generate_pli(seq_len, num_leads, 50.0)
            
            n_bw = n_bw / (np.std(n_bw) + 1e-8)
            n_emg = n_emg / (np.std(n_emg) + 1e-8)
            n_pli = n_pli / (np.std(n_pli) + 1e-8)
            N = (n_bw + n_emg + n_pli) / 3.0
        else:
            return signal

        power_s = np.mean(signal ** 2)
        power_n = np.mean(N ** 2)
        
        if power_n == 0:
            return signal
            
        k = np.sqrt(power_s / (power_n * (10 ** (target_snr / 10.0))))
        noisy_signal = signal + k * N
        return noisy_signal.astype(np.float32)

# -----------------------------------------------------------------------------
# Timeseries dataset
# -----------------------------------------------------------------------------
class TimeseriesDatasetCrops(Dataset):
    """
    Returns:
      1. full_data: 5000 samples, 12 channels
      2. beat_data: 200 samples, 12 channels (Average of all R-peak centered crops)
      3. label: Multi-hot encoded label
    """

    def __init__(self,
                 df,
                 full_seq_length: int = 5000,
                 output_size: int = 200,  # 1-beat length
                 memmap_filename: Optional[str] = None,
                 rpeaks_memmap_filename: Optional[str] = None,
                 rpeak_channel_idx: int = 1,  # Default Lead II index
                 npy_data=None,
                 data_folder: Optional[str] = None,
                 num_classes: int = 2,
                 col_lbl: Optional[str] = "label",
                 opt=None,
                 is_test: bool = False):
        
        assert not ((memmap_filename is not None) and (npy_data is not None))
        assert (memmap_filename is None and npy_data is None) or df.data.dtype == np.int64

        self.full_seq_length = full_seq_length
        self.output_size = output_size
        self.data_folder = Path(data_folder) if data_folder is not None else None
        self.col_lbl = col_lbl
        self.c = num_classes
        self.rpeak_channel_idx = rpeak_channel_idx
        
        # Noise Setup
        self.opt = opt
        self.is_test = is_test
        self.test_noise = getattr(opt, 'test_noise', False) if opt is not None else False
        if self.test_noise and self.is_test:
            self.noise_injector = ECGNoiseInjector(fs=getattr(opt, 'fs', 100))
            self.noise_type = getattr(opt, 'noise_type', 'bw')
            self.target_snr = getattr(opt, 'target_snr', 20.0)
            print(f"| [Dataset] Noise Injection Enabled: {self.noise_type} @ {self.target_snr} dB")

        self.timeseries_df_data = np.array(df["data"])
        if self.timeseries_df_data.dtype not in [np.int16, np.int32, np.int64]:
            self.timeseries_df_data = np.array(df["data"].astype(str)).astype(np.string_)

        if col_lbl is None:
            self.timeseries_df_label = [[] for _ in range(len(df))]
        else:
            self.timeseries_df_label = df[col_lbl].tolist()

        self.mode = "files"
        self._memmap_cache = {}
        self._rp_cache = {}

        if memmap_filename is not None:
            self.mode = "memmap"
            
            # --- 1. Signal Memmap Meta Load ---
            memmap_filename = Path(memmap_filename)
            self.memmap_meta_filename = memmap_filename.parent / (memmap_filename.stem + "_meta.npz")
            memmap_meta = np.load(self.memmap_meta_filename, allow_pickle=True)
            
            self.memmap_start = memmap_meta["start"]
            self.memmap_shape = memmap_meta["shape"]
            self.memmap_length = memmap_meta["length"]
            self.memmap_file_idx = memmap_meta["file_idx"]
            self.memmap_dtype = np.dtype(str(memmap_meta["dtype"]))
            self.memmap_filenames = np.array(memmap_meta["filenames"]).astype(str)

            # --- 2. R-peaks Memmap Meta Load ---
            if rpeaks_memmap_filename is not None:
                rpeaks_memmap_filename = Path(rpeaks_memmap_filename)
                self.rp_memmap_meta_filename = rpeaks_memmap_filename.parent / (rpeaks_memmap_filename.stem + "_meta.npz")
                rp_meta = np.load(self.rp_memmap_meta_filename, allow_pickle=True)
                
                self.rp_start = rp_meta["start"]
                self.rp_shape = rp_meta["shape"]
                self.rp_length = rp_meta["length"]
                self.rp_file_idx = rp_meta["file_idx"]
                self.rp_dtype = np.dtype(str(rp_meta["dtype"]))
                self.rp_filenames = np.array(rp_meta["filenames"]).astype(str)
                self.has_rpeaks = True
            else:
                self.has_rpeaks = False

        elif npy_data is not None:
            self.mode = "npy"
            self.has_rpeaks = False
            if isinstance(npy_data, (np.ndarray, list)):
                self.npy_data = np.array(npy_data)
            else:
                self.npy_data = np.load(npy_data, allow_pickle=True)

        # 1 record = 1 item (full signal + averaged beat)
        self.df_idx_mapping = np.arange(len(df))

    def __len__(self) -> int:
        return len(self.df_idx_mapping)

    def __getitem__(self, idx: int):
        df_idx = self.df_idx_mapping[idx]

        # 1. Load raw signal (full_data)
        if self.mode == "files":
            data_filename = str(self.timeseries_df_data[df_idx])
            if self.data_folder is not None:
                data_filename = str(self.data_folder / data_filename)
            full_data = np.load(data_filename, allow_pickle=True)[:self.full_seq_length].astype(np.float32)
            rpeaks_full = np.zeros_like(full_data)
            data_length = len(full_data)

        elif self.mode == "memmap":
            memmap_idx = self.timeseries_df_data[df_idx]
            file_idx = self.memmap_file_idx[memmap_idx]
            idx_offset = self.memmap_start[memmap_idx]
            data_length = min(self.memmap_length[memmap_idx], self.full_seq_length)
            
            # Signal
            mem_filename = str(self.memmap_filenames[file_idx])
            if file_idx not in self._memmap_cache:
                self._memmap_cache[file_idx] = np.memmap(
                    self.memmap_meta_filename.parent / mem_filename,
                    dtype=self.memmap_dtype, mode='r',
                    shape=tuple(self.memmap_shape[file_idx])
                )
            mem_file = self._memmap_cache[file_idx]
            full_data = np.array(mem_file[idx_offset : idx_offset + data_length], copy=True, dtype=np.float32)

            # R-peaks
            if self.has_rpeaks:
                rp_file_idx = self.rp_file_idx[memmap_idx]
                rp_filename = str(self.rp_filenames[rp_file_idx])
                if rp_file_idx not in self._rp_cache:
                    self._rp_cache[rp_file_idx] = np.memmap(
                        self.rp_memmap_meta_filename.parent / rp_filename,
                        dtype=self.rp_dtype, mode='r',
                        shape=tuple(self.rp_shape[rp_file_idx])
                    )
                rp_mem_file = self._rp_cache[rp_file_idx]
                rp_offset = self.rp_start[memmap_idx]
                rpeaks_full = rp_mem_file[rp_offset : rp_offset + data_length]
            else:
                rpeaks_full = np.zeros_like(full_data)

        else:
            ID = self.timeseries_df_data[df_idx]
            full_data = np.array(self.npy_data[ID][:self.full_seq_length], copy=True, dtype=np.float32)
            rpeaks_full = np.zeros_like(full_data)
            data_length = len(full_data)

        # 1.5 Noise injection (robustness test)
        if self.test_noise and self.is_test:
            full_data = self.noise_injector.inject_noise(
                full_data, noise_type=self.noise_type, target_snr=self.target_snr
            )

        # 2. Average a beat crop across all R-peaks (beat_data)
        if self.has_rpeaks:
            # Locate peaks on the configured lead (Lead II)
            lead_peaks = np.where(rpeaks_full[:, self.rpeak_channel_idx] == True)[0]

            if len(lead_peaks) > 0:
                all_beats = []
                half_size = self.output_size // 2

                for peak_idx in lead_peaks:
                    start_crop = peak_idx - half_size
                    end_crop = start_crop + self.output_size

                    # Clamp to bounds by shifting the window to keep a fixed length
                    if start_crop < 0:
                        start_crop = 0
                        end_crop = self.output_size
                    elif end_crop > data_length:
                        end_crop = data_length
                        start_crop = data_length - self.output_size

                    beat_crop = full_data[start_crop:end_crop, :]
                    all_beats.append(beat_crop)

                # Stack to [Num_Peaks, Time, Channels] and average -> [output_size, 12]
                beat_data = np.mean(np.stack(all_beats, axis=0), axis=0)

            else:
                # Fallback: center crop when no R-peaks were detected
                start_crop = max(0, (data_length - self.output_size) // 2)
                end_crop = start_crop + self.output_size
                beat_data = full_data[start_crop:end_crop, :]

        else:
            # No R-peak info available - center crop
            start_crop = max(0, (data_length - self.output_size) // 2)
            end_crop = start_crop + self.output_size
            beat_data = full_data[start_crop:end_crop, :]

        # 3. Multi-hot encode label
        raw_label = self.timeseries_df_label[df_idx]
        label = multihot_encode(raw_label, self.c) if self.col_lbl else np.zeros(self.c, dtype=np.float32)

        # Output: [5000, 12], [output_size, 12], [Classes]
        return full_data, beat_data, label


# -----------------------------------------------------------------------------
# Unified Lightning DataModule
# -----------------------------------------------------------------------------
class ECGDataModule(pl.LightningDataModule):
    """
    Integrated DataModule for downstream classification tasks.
    """

    def __init__(self, opt, num_workers: int = 8, seed: int = 42):
        super().__init__()
        self.data_path = opt.data_path
        self.batch_size = opt.batch_size
        self.num_workers = num_workers
        self.fs = opt.fs
        self.label_type = opt.label_type

        self.full_seq_length = getattr(opt, 'samples', 5000)
        self.beat_length = 200

        self.valid_fold = getattr(opt, 'valid_fold', 9)
        self.test_fold = getattr(opt, 'test_fold', 10)
        self.total_folds = 10
        self.filter_unlabeled = True
        self.seed = seed
        self.opt = opt 

    def setup(self, stage: Optional[str] = None):
        logger.info(f"Setting up dataset from {self.data_path}")

        df_mapped, lbl_itos, mean, std = load_dataset(self.data_path)
        
        self.lbl_itos = np.array(lbl_itos[self.label_type])
        self.num_classes = len(self.lbl_itos)
        self.global_mean = mean
        self.global_std = std

        numeric_col = self.label_type + "_filtered_numeric"
        df_mapped["label"] = df_mapped[numeric_col]

        if self.filter_unlabeled:
            df_mapped = df_mapped[df_mapped.label.apply(lambda x: len(x) > 0)]

        all_folds = list(range(1, self.total_folds + 1))
        if self.valid_fold in all_folds: all_folds.remove(self.valid_fold)
        if self.test_fold in all_folds: all_folds.remove(self.test_fold)
        train_folds = all_folds

        df_train = df_mapped[df_mapped.strat_fold.isin(train_folds)]
        df_valid = df_mapped[df_mapped.strat_fold == self.valid_fold]
        df_test = df_mapped[df_mapped.strat_fold == self.test_fold]

        memmap_filepath = os.path.join(self.data_path, "memmap.npy")
        rpeaks_filepath = os.path.join(self.data_path, "memmap_rpeaks.npy")

        self.train_dataset = TimeseriesDatasetCrops(
            df_train, full_seq_length=self.full_seq_length, output_size=self.beat_length,
            data_folder=self.data_path, memmap_filename=memmap_filepath,
            rpeaks_memmap_filename=rpeaks_filepath, rpeak_channel_idx=1,
            num_classes=self.num_classes, col_lbl="label",
            opt=self.opt, is_test=False
        )
        self.valid_dataset = TimeseriesDatasetCrops(
            df_valid, full_seq_length=self.full_seq_length, output_size=self.beat_length,
            data_folder=self.data_path, memmap_filename=memmap_filepath,
            rpeaks_memmap_filename=rpeaks_filepath, rpeak_channel_idx=1,
            num_classes=self.num_classes, col_lbl="label",
            opt=self.opt, is_test=True
        )
        self.test_dataset = TimeseriesDatasetCrops(
            df_test, full_seq_length=self.full_seq_length, output_size=self.beat_length,
            data_folder=self.data_path, memmap_filename=memmap_filepath,
            rpeaks_memmap_filename=rpeaks_filepath, rpeak_channel_idx=1,
            num_classes=self.num_classes, col_lbl="label",
            opt=self.opt, is_test=True
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=True, drop_last=True,
            persistent_workers=True if self.num_workers > 0 else False
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.valid_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset, batch_size=1, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )