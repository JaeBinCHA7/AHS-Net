import os
import sys
import glob
import argparse
import random
import csv
import shutil
import copy
from datetime import datetime
import numpy as np
import torch
from colorama import Fore, Style, init
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    TQDMProgressBar,
)
from torchmetrics.classification import MultilabelAUROC, MultilabelAveragePrecision

import options
import utils
from dataloader import ECGDataModule
from models.ASHNet import ASHNet
from loss import CosineProxyAnchorLoss
from test import LitECGTestWrapper

# Initialize colorama for colored console output
init(autoreset=True)
# Needed to safely load checkpoints containing argparse.Namespace under PyTorch 2.6+
torch.serialization.add_safe_globals([argparse.Namespace])
# Optimize for Tensor Cores
torch.set_float32_matmul_precision("medium")

class LitECGClassifier(pl.LightningModule):
    def __init__(self, opt):
        super().__init__()
        self.save_hyperparameters("opt")
        self.opt = opt

        self.model = ASHNet(opt)

        # Loss Function
        branch_weights = tuple(getattr(opt, "branch_weights", [1.0, 1.0, 1.0]))
        self.loss_fn = CosineProxyAnchorLoss(opt, branch_weights=branch_weights)

        # Metrics
        self.train_auroc = MultilabelAUROC(num_labels=self.opt.classes)
        self.train_auprc = MultilabelAveragePrecision(num_labels=self.opt.classes)
        self.val_auroc = MultilabelAUROC(num_labels=self.opt.classes)
        self.val_auprc = MultilabelAveragePrecision(num_labels=self.opt.classes)

    def forward(self, x):
        return self.model(x)

    def _process_batch(self, batch):
        """Run the model and normalize its output into (outputs, branch_logits, raw_features, norm_proxies)."""
        inputs, beat, targets = batch
        inputs = inputs.float().permute(0, 2, 1)
        beat = beat.float().permute(0, 2, 1)
        targets_int = targets.int()

        model_output = self(inputs)

        branch_logits, raw_features, norm_proxies = None, None, None

        if isinstance(model_output, tuple):
            if len(model_output) == 4:
                outputs, branch_logits, raw_features, norm_proxies = model_output
            elif len(model_output) == 3:
                outputs, raw_features, norm_proxies = model_output
            else:
                outputs = model_output[0]
        else:
            outputs = model_output

        # Squeeze logic to ensure (Batch, Classes)
        if outputs.dim() > 2:
            outputs = torch.squeeze(outputs)

        return {
            "outputs": outputs,
            "targets": targets,
            "targets_int": targets_int,
            "branch_logits": branch_logits,
            "raw_features": raw_features,
            "norm_proxies": norm_proxies,
        }

    def training_step(self, batch, batch_idx):
        res = self._process_batch(batch)
        outputs, targets, targets_int = (
            res["outputs"],
            res["targets"],
            res["targets_int"],
        )

        loss, loss_dict = self.loss_fn(
            res["branch_logits"], res["raw_features"], res["norm_proxies"], targets
        )
        self.log_dict(
            {f"train_{k}": v for k, v in loss_dict.items()},
            on_step=False,
            on_epoch=True,
            logger=True,
        )
        self.log(
            "train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )

        # Metrics update
        preds = torch.sigmoid(outputs)
        self.train_auroc.update(preds, targets_int)
        self.train_auprc.update(preds, targets_int)
        self.log("train_auroc", self.train_auroc, on_step=False, on_epoch=True)
        self.log("train_auprc", self.train_auprc, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        res = self._process_batch(batch)
        outputs, targets, targets_int = (
            res["outputs"],
            res["targets"],
            res["targets_int"],
        )

        loss, loss_dict = self.loss_fn(
            res["branch_logits"], res["raw_features"], res["norm_proxies"], targets
        )
        self.log_dict(
            {f"val_{k}": v for k, v in loss_dict.items()},
            on_step=False,
            on_epoch=True,
            logger=True,
        )
        self.log(
            "val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True
        )

        # Metrics update
        preds = torch.sigmoid(outputs)
        self.val_auroc.update(preds, targets_int)
        self.val_auprc.update(preds, targets_int)

    def on_validation_epoch_end(self):
        auroc = self.val_auroc.compute()
        auprc = self.val_auprc.compute()

        self.log("val_auroc", auroc, prog_bar=True)
        self.log("val_auprc", auprc, prog_bar=True)
        self.log("combo", auprc + auroc, prog_bar=True)

        self.val_auroc.reset()
        self.val_auprc.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.opt.lr_initial, weight_decay=1e-4
        )

        if self.opt.scheduler == "multistep":
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[10, 15, 20, 25], gamma=self.opt.gamma
            )
        elif self.opt.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.opt.nepoch, eta_min=1e-6
            )
        elif self.opt.scheduler == "cosine_restarts":
            t0 = max(10, self.opt.nepoch // 4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=t0, T_mult=2, eta_min=1e-6
            )
        else:
            raise NotImplementedError(
                f"Scheduler {self.opt.scheduler} not implemented."
            )

        return [optimizer], [scheduler]


LABEL_TYPE_TASK_NAMES = {
    "label_diag_superclass": "Superclass",
    "label_diag_subclass": "Subclass",
    "label_rhythm": "Rhythm",
    "label_form": "Form",
    "label_all": "All",
    "label_diag": "Diag",
    "label_cpsc": "CPSC",
}


def build_log_dir(opt, seed, fold=None) -> str:
    """
    Build a descriptive log directory path including run-time hyper-params and seed.
    """
    dir_name = os.path.dirname(os.path.abspath(__file__))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if fold is not None:
        log_dir = os.path.join(
            dir_name,
            "log",
            f"{opt.label_type}_{timestamp}_{opt.arch}_fold{fold}_seed{seed}",
        )
    else:
        log_dir = os.path.join(
            dir_name, "log", f"{opt.label_type}_{timestamp}_{opt.arch}_seed{seed}"
        )
    return log_dir


def save_options(opt, model_dir: str) -> None:
    """Dump parsed options to options.txt for reproducibility."""
    os.makedirs(model_dir, exist_ok=True)
    file_path = os.path.join(model_dir, "options.txt")
    with open(file_path, "w") as f:
        for key, value in vars(opt).items():
            f.write(f"{key}: {value}\n")


def set_seeds(seed: int) -> None:
    """Set random seeds and cuDNN flags."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.enable = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class CustomProgressBar(TQDMProgressBar):
    def get_metrics(self, trainer, pl_module):
        items = super().get_metrics(trainer, pl_module)
        # Format progress bar metrics to 4 decimal places
        for k, v in trainer.progress_bar_metrics.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            if isinstance(v, (float, np.float32, np.float64)):
                items[k] = f"{v:.4f}"
            else:
                items[k] = v
        return items


def run_single_experiment(opt, seed: int, test_fold=None, valid_fold=None):
    """Run the training and testing pipeline for a single seed (and optionally a specific fold)."""
    opt_copy = copy.deepcopy(opt)

    if test_fold is not None and valid_fold is not None:
        opt_copy.test_fold = test_fold
        opt_copy.valid_fold = valid_fold

    set_seeds(seed)

    # Log / model directories
    log_dir = build_log_dir(opt_copy, seed, test_fold)
    utils.mkdir(log_dir)
    model_dir = os.path.join(log_dir, "models")
    utils.mkdir(model_dir)
    save_options(opt_copy, model_dir)

    # Data & Model
    data_module = ECGDataModule(opt_copy)
    model = LitECGClassifier(opt_copy)

    total_params = utils.cal_total_params(model)
    print(
        Fore.YELLOW
        + "total params (gen)  : %d (%.2f M, %.2f MBytes)"
        % (total_params, total_params / 1_000_000.0, total_params * 4.0 / 1_000_000.0)
    )
    total_flops = utils.cal_flops(model, opt_copy)
    if total_flops is not None:
        print(
            Fore.YELLOW
            + "total FLOPs (gen)   : %d (%.2f GFLOPs) [batch=1; Mamba scan core not counted, see cal_flops]"
            % (total_flops, total_flops / 1e9)
        )

    # Loggers & Callbacks
    tensorboard_logger = TensorBoardLogger(
        save_dir=log_dir, name="lightning_logs", version=0
    )
    loggers = [tensorboard_logger]

    checkpoint_callback = ModelCheckpoint(
        monitor="combo",
        mode="max",
        dirpath=model_dir,
        filename="best-model-{epoch}-{combo:.4f}",
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    progress_bar = CustomProgressBar()
    callbacks = [checkpoint_callback, lr_monitor, progress_bar]

    trainer = pl.Trainer(
        max_epochs=opt_copy.nepoch,
        accelerator="gpu" if "cuda" in opt_copy.device else "cpu",
        devices=1,
        logger=loggers,
        callbacks=callbacks,
        log_every_n_steps=10,
    )

    ckpt_path = opt_copy.pretrained_model if getattr(opt_copy, "pretrained", False) else None

    print(Fore.MAGENTA + f"Train start for seed {seed}...")
    trainer.fit(model, datamodule=data_module, ckpt_path=ckpt_path)
    print(Fore.RED + f"Training finished for seed {seed}.")

    # Testing
    best_ckpt_path = checkpoint_callback.best_model_path
    summary_metrics = {}
    per_class_metrics = []

    if best_ckpt_path:
        print(
            Fore.CYAN
            + Style.BRIGHT
            + "\nStart Automatic Testing with the best checkpoint..."
        )
        print(Fore.GREEN + f"Best model loaded from: {best_ckpt_path}")

        opt_copy.pretrained_model = best_ckpt_path
        best_model = LitECGClassifier.load_from_checkpoint(
            best_ckpt_path, opt=opt_copy, map_location="cpu"
        )
        total_params_test = utils.cal_total_params(best_model)
        total_flops_test = utils.cal_flops(best_model, opt_copy)

        test_wrapper = LitECGTestWrapper(
            base_model=best_model,
            opt=opt_copy,
            total_params=total_params_test,
            total_flops=total_flops_test,
            output_dir=log_dir,
        )

        trainer.test(model=test_wrapper, datamodule=data_module)
        print(Fore.RED + "Testing finished.")

        # Read the summary csv generated by LitECGTestWrapper
        save_tag = "eval_best_model"
        csv_summary_file = os.path.join(log_dir, f"{save_tag}_test_summary.csv")
        if os.path.exists(csv_summary_file):
            with open(csv_summary_file, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for row in reader:
                    if len(row) == 2:
                        summary_metrics[row[0]] = float(row[1])

        csv_per_class_file = os.path.join(log_dir, f"{save_tag}_per_class_metrics.csv")
        if os.path.exists(csv_per_class_file):
            with open(csv_per_class_file, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for row in reader:
                    if len(row) > 1:
                        class_idx = int(row[0])
                        metrics_for_class = {}
                        for i, col_name in enumerate(header[1:]):
                            metrics_for_class[col_name] = float(row[i + 1])
                        per_class_metrics.append(metrics_for_class)
    else:
        print(Fore.RED + "No best checkpoint found. Skipping test phase.")

    return summary_metrics, per_class_metrics, best_ckpt_path


def main():
    opt = (
        options.Options()
        .init(argparse.ArgumentParser(description="ECG Classification"))
        .parse_args()
    )
    print(opt)

    all_summary_metrics = []
    all_per_class_metrics = []
    all_run_details = []

    if getattr(opt, "label_type", "") == "label_cpsc":
        # CPSC always runs standard 10-fold CV, regardless of --num_runs
        print(Fore.GREEN + "CPSC dataset selected. Running 10-fold Cross Validation.")
        folds = list(range(1, 11))
        expected_trials = len(folds)
        seed = 1234  # Seed is fixed for CV

        for test_fold in folds:
            valid_fold = test_fold
            print(
                Fore.YELLOW
                + f"\n========================================================"
            )
            print(
                Fore.YELLOW
                + f"   Running 10-fold CV: Fold {test_fold}/10 (Valid: {valid_fold}) with Seed: {seed}"
            )
            print(
                Fore.YELLOW
                + f"========================================================"
            )

            m_sum, m_pc, ckpt_path = run_single_experiment(
                opt, seed, test_fold=test_fold, valid_fold=valid_fold
            )
            if m_sum:
                all_summary_metrics.append(m_sum)
                all_per_class_metrics.append(m_pc)
                run_detail = {
                    "Seed_or_Fold": f"Fold {test_fold}",
                    "Checkpoint Path": ckpt_path,
                }
                run_detail.update(m_sum)
                all_run_details.append(run_detail)
            else:
                print(Fore.RED + f"Fold {test_fold} failed to produce valid metrics.")

    else:
        seeds = list(range(opt.num_runs))
        expected_trials = len(seeds)
        for i, seed in enumerate(seeds):
            print(
                Fore.YELLOW
                + f"\n========================================================"
            )
            print(
                Fore.YELLOW
                + f"   Running Training {i + 1}/{len(seeds)} with Seed: {seed}"
            )
            print(
                Fore.YELLOW
                + f"========================================================"
            )
            m_sum, m_pc, ckpt_path = run_single_experiment(opt, seed)
            if m_sum:
                all_summary_metrics.append(m_sum)
                all_per_class_metrics.append(m_pc)
                run_detail = {
                    "Seed_or_Fold": f"Seed {seed}",
                    "Checkpoint Path": ckpt_path,
                }
                run_detail.update(m_sum)
                all_run_details.append(run_detail)
            else:
                print(
                    Fore.RED + f"Run with seed {seed} failed to produce valid metrics."
                )

    if not all_summary_metrics:
        print(Fore.RED + "No metrics collected from any runs. Exiting.")
        return

    # num_runs == 1 (non-CPSC single run): results already live in the run's
    # own log_dir from run_single_experiment, so skip the averaging step.
    if expected_trials == 1:
        print(Fore.CYAN + "Single run finished. Results saved under the run's own log directory.")
        return

    # ---------------------------------------------------------
    # 1. Compute mean/std of summary metrics
    # ---------------------------------------------------------
    final_summary_results = {}
    final_summary_raw = {}
    metric_keys = all_summary_metrics[0].keys()
    for key in metric_keys:
        values = [m[key] for m in all_summary_metrics if key in m]
        if values:
            mean = np.mean(values)
            std = np.std(values)
            final_summary_results[key] = f"{mean:.4f} +- {std:.4f}"
            final_summary_raw[key] = (mean, std)

    # ---------------------------------------------------------
    # 2. Compute mean/std of per-class metrics
    # ---------------------------------------------------------
    final_per_class_results = []
    if all_per_class_metrics and len(all_per_class_metrics[0]) > 0:
        num_classes = len(all_per_class_metrics[0])
        metric_keys_pc = all_per_class_metrics[0][0].keys()

        for c in range(num_classes):
            c_res = {"Class": str(c)}
            for key in metric_keys_pc:
                # Extract class c's value from each run
                values = []
                for run_pc in all_per_class_metrics:
                    if len(run_pc) > c and key in run_pc[c]:
                        values.append(run_pc[c][key])
                if values:
                    mean = np.mean(values)
                    std = np.std(values)
                    c_res[key] = f"{mean:.4f} +- {std:.4f}"
            final_per_class_results.append(c_res)

    # ---------------------------------------------------------
    # Print results
    # ---------------------------------------------------------
    num_runs_done = len(all_summary_metrics)
    print(Fore.YELLOW + "#" * 68)
    print(
        Fore.CYAN
        + Style.BRIGHT
        + f"# Final Test score ({num_runs_done} Run{'s' if num_runs_done != 1 else ''} Averaged)"
    )
    for key, val in final_summary_results.items():
        print(Fore.GREEN + f"{key:25s} : {val}")
    print(Fore.YELLOW + "#" * 68)

    # ---------------------------------------------------------
    # Save final results to CSV & back up all source code
    # ---------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_log_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "log",
        f"{opt.label_type}_{timestamp}_{opt.arch}_multi_run",
    )
    os.makedirs(final_log_dir, exist_ok=True)

    # ---------------------------------------------------------
    # Append this run's summary to a single running CSV, so progress is
    # visible even before repeated run_experiments.sh calls finish. Partial
    # runs (some seeds/folds failed) are skipped since their average would
    # be misleading - only a full expected_trials completion gets a row.
    # ---------------------------------------------------------
    if len(all_summary_metrics) < expected_trials:
        print(
            Fore.YELLOW
            + f"Only {len(all_summary_metrics)}/{expected_trials} trials succeeded - "
            "skipping experiment_results.csv (partial average would be misleading)."
        )
    else:
        task = LABEL_TYPE_TASK_NAMES.get(opt.label_type, opt.label_type)
        description = "python " + " ".join(sys.argv)
        params_mean, _ = final_summary_raw.get("Total params", (None, None))
        flops_mean, _ = final_summary_raw.get("Total FLOPs (batch=1)", (None, None))
        auroc_mean, auroc_std = final_summary_raw.get("AUROC (macro)", (None, None))
        auprc_mean, auprc_std = final_summary_raw.get("AUPRC (macro)", (None, None))
        macro_acc_mean, _ = final_summary_raw.get("Macro acc", (None, None))

        global_csv_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "log", "experiment_results.csv"
        )
        global_csv_header = [
            "Task", "Model", "Description", "FLOPs", "Params",
            "AUROC", "AUPRC", "Macro Accuracy", "AUROC SD", "AUPRC SD",
            "Trial", "Experiments",
        ]
        write_header = not os.path.exists(global_csv_file)
        with open(global_csv_file, "a", newline="", encoding="utf-8") as f:
            if write_header:
                # Excel picks its column delimiter from the OS locale's "list
                # separator" when a .csv is double-clicked open, not from the
                # file itself - on locales where that isn't a comma, every
                # row renders as one unsplit cell even though the file is
                # valid comma-separated data. This "sep=," directive line is
                # an Excel-specific convention: Excel recognizes and skips
                # it rather than treating it as a data row, and then parses
                # the rest of the file with that delimiter regardless of
                # locale. Only ever written once, at the top of a fresh file.
                f.write("sep=,\r\n")
            writer = csv.writer(f)
            if write_header:
                writer.writerow(global_csv_header)
            writer.writerow([
                task,
                opt.arch,
                description,
                f"{flops_mean:.0f}" if flops_mean is not None else "",
                f"{params_mean:.0f}" if params_mean is not None else "",
                f"{auroc_mean:.4f}" if auroc_mean is not None else "",
                f"{auprc_mean:.4f}" if auprc_mean is not None else "",
                f"{macro_acc_mean:.4f}" if macro_acc_mean is not None else "",
                f"{auroc_std:.4f}" if auroc_std is not None else "",
                f"{auprc_std:.4f}" if auprc_std is not None else "",
                len(all_summary_metrics),
                final_log_dir,
            ])
        print(Fore.GREEN + f"Appended experiment summary row to {global_csv_file}")

    # Back up all .py source used in this experiment
    code_backup_dir = os.path.join(final_log_dir, "source_code")
    os.makedirs(code_backup_dir, exist_ok=True)
    code_dir = os.path.dirname(os.path.abspath(__file__))

    # Freeze the glob scan to a list so files added at runtime can't cause an infinite loop
    all_py_files = list(glob.glob(os.path.join(code_dir, "**", "*.py"), recursive=True))

    for f in all_py_files:
        # Skip the log dir being created and external venv folders
        if f"{os.path.sep}log{os.path.sep}" in f or f"{os.path.sep}env" in f or ".venv" in f:
            continue

        rel_path = os.path.relpath(f, code_dir)
        dest_path = os.path.join(code_backup_dir, rel_path)
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        shutil.copy2(f, dest_path)

    print(Fore.GREEN + f"All model scripts (.py) have been backed up to {code_backup_dir}")

    # Summary CSV
    final_csv_file = os.path.join(final_log_dir, "multi_run_summary.csv")
    with open(final_csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Mean +- Std"])
        for key, val in final_summary_results.items():
            writer.writerow([key, val])

    # Per-Class CSV
    if final_per_class_results:
        final_pc_file = os.path.join(final_log_dir, "multi_run_per_class_metrics.csv")
        with open(final_pc_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            header = ["Class"] + list(metric_keys_pc)
            writer.writerow(header)
            for c_res in final_per_class_results:
                row = [c_res.get(k, "") for k in header]
                writer.writerow(row)

    # All Experiments CSV
    if all_run_details:
        all_exp_file = os.path.join(final_log_dir, "multi_run_all_experiments.csv")
        with open(all_exp_file, "w", newline="", encoding="utf-8") as f:
            header = ["Seed_or_Fold", "Checkpoint Path"] + list(metric_keys)
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            for row in all_run_details:
                writer.writerow(row)

    print(Fore.CYAN + f"Final results saved to {final_log_dir}")


if __name__ == "__main__":
    main()
