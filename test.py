"""
Test-time evaluation for ECG classification (PyTorch Lightning Style).
- LitECGTestWrapper computes and reports metrics with scikit-learn only.
- Imported by train.py for automatic post-training evaluation.
"""

import os
import csv
import numpy as np
import torch
import pytorch_lightning as pl
from colorama import Fore, Style, init
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_fscore_support,
    confusion_matrix,
    cohen_kappa_score,
    hamming_loss,
    accuracy_score,
    precision_recall_curve,
)

# ----------------------------
# UI
# ----------------------------
init(autoreset=True)
DECOR = Fore.YELLOW + "#" * 68


# ----------------------------
# Helpers (metrics)
# ----------------------------
def best_thresholds_by_f1(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """
    Per-class threshold that maximizes F1 using PR curve points.
    - Safe F1 calculation (masking to avoid 0/0)
    - Falls back to 0.5 when a class lacks positives/negatives or thresholds are empty
    """
    C = y_true.shape[1]
    thr = np.full(C, 0.5, dtype=np.float32)  # default 0.5

    for c in range(C):
        # need both positive and negative samples
        if len(np.unique(y_true[:, c])) < 2:
            continue

        precision, recall, thresholds = precision_recall_curve(
            y_true[:, c], y_prob[:, c]
        )

        if thresholds.size == 0:
            continue

        # align lengths: last point has no threshold
        p = precision[:-1]
        r = recall[:-1]

        denom = p + r
        mask = denom > 0

        f1 = np.zeros_like(denom, dtype=np.float64)
        if np.any(mask):
            f1[mask] = (2.0 * p[mask] * r[mask]) / denom[mask]
            thr[c] = thresholds[int(np.nanargmax(f1))]
        else:
            thr[c] = thresholds[int(np.argmax(p + r))]

    return thr


def binarize_with_thresholds(y_prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Apply per-class thresholds to probability matrix."""
    return (y_prob >= thresholds.reshape(1, -1)).astype(np.int32)


def per_class_specificity(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> np.ndarray:
    """
    Specificity = TN / (TN + FP) per class.
    """
    C = y_true_bin.shape[1]
    spec = np.zeros(C, dtype=np.float64)
    for c in range(C):
        cm = confusion_matrix(y_true_bin[:, c], y_pred_bin[:, c], labels=[0, 1])
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            spec[c] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        else:
            spec[c] = 0.0
    return spec


def mean_cohen_kappa(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> float:
    """
    Average Cohen's kappa across classes.
    """
    kappas = []
    C = y_true_bin.shape[1]
    for c in range(C):
        if (
            len(np.unique(y_true_bin[:, c])) < 2
            and len(np.unique(y_pred_bin[:, c])) < 2
        ):
            continue
        kappas.append(cohen_kappa_score(y_true_bin[:, c], y_pred_bin[:, c]))
    return float(np.mean(kappas)) if len(kappas) > 0 else 0.0


def fmt_arr(arr, digits=4):
    """Helper for formatting numpy arrays as strings."""
    return np.array2string(np.round(arr.astype(np.float64), digits), separator=", ")


# ----------------------------
# Lightning Wrapper for Testing
# ----------------------------
class LitECGTestWrapper(pl.LightningModule):
    """PyTorch Lightning wrapper for test evaluation metrics and report output."""

    def __init__(self, base_model, opt, total_params, total_flops=None, output_dir=None):
        super().__init__()
        self.base_model = base_model
        self.opt = opt
        self.total_params = total_params
        self.total_flops = total_flops  # Omitted from the report when None
        self.output_dir = output_dir  # Exact log dir passed in from the training script

        self.test_step_outputs = []

    def test_step(self, batch, batch_idx):
        inputs, beat, targets = batch
        inputs = inputs.permute(0, 2, 1)
        beat = beat.permute(0, 2, 1)

        output = self.base_model(inputs)
        if isinstance(output, tuple):
            logits = output[0]
        else:
            logits = output
        probs = torch.sigmoid(logits)

        self.test_step_outputs.append(
            {
                "probs": probs.detach().cpu().numpy(),
                "targets": targets.detach().cpu().numpy(),
            }
        )

    def on_test_epoch_end(self):
        y_prob = np.concatenate([x["probs"] for x in self.test_step_outputs], axis=0)
        y_true = np.concatenate([x["targets"] for x in self.test_step_outputs], axis=0)
        self.test_step_outputs.clear()

        # ----------------------------
        # Metrics (threshold-free)
        # ----------------------------
        try:
            auroc_macro = roc_auc_score(y_true=y_true, y_score=y_prob, average="macro")
            auroc_per_class = roc_auc_score(y_true=y_true, y_score=y_prob, average=None)
        except ValueError:
            auroc_macro = float("nan")
            auroc_per_class = np.full(y_true.shape[1], np.nan, dtype=np.float64)

        auprc_macro = average_precision_score(
            y_true=y_true, y_score=y_prob, average="macro"
        )
        auprc_per_class = average_precision_score(
            y_true=y_true, y_score=y_prob, average=None
        )

        # ----------------------------
        # Thresholding
        # ----------------------------
        thr_best = best_thresholds_by_f1(y_true, y_prob)
        thr_fixed = np.full(y_true.shape[1], 0.5, dtype=np.float32)

        y_pred_best = binarize_with_thresholds(y_prob, thr_best)
        y_pred_05 = binarize_with_thresholds(y_prob, thr_fixed)

        prec_best_pc, rec_best_pc, f1_best_pc, _ = precision_recall_fscore_support(
            y_true, y_pred_best, average=None, zero_division=0
        )
        prec_best = float(np.mean(prec_best_pc))
        rec_best = float(np.mean(rec_best_pc))
        f1_best = float(np.mean(f1_best_pc))

        spec_best_pc = per_class_specificity(y_true, y_pred_best)
        spec_best = float(np.mean(spec_best_pc))

        _, _, f1_05_pc, _ = precision_recall_fscore_support(
            y_true, y_pred_05, average=None, zero_division=0
        )
        f1_05 = float(np.mean(f1_05_pc))

        kappa = mean_cohen_kappa(y_true, y_pred_best)
        hamm = hamming_loss(y_true, y_pred_best)
        subset_acc = accuracy_score(y_true, y_pred_best)

        acc_per_class = (y_true == y_pred_best).mean(axis=0)
        macro_acc = float(acc_per_class.mean())

        # ----------------------------
        # Report (print + save)
        # ----------------------------
        target_snr = getattr(self.opt, 'target_snr', None)
        snr_suffix = f"_snr{target_snr}" if (getattr(self.opt, 'test_noise', False) and target_snr is not None) else ""

        # Skip writing files for a standalone noise eval that has no output_dir
        should_save_files = not (getattr(self.opt, 'test_noise', False) and self.output_dir is None)

        # Use the passed-in output_dir if given, else fall back to standalone-run logic
        if self.output_dir is not None:
            log_dir = self.output_dir + snr_suffix
            save_tag = "eval_best_model" + snr_suffix
        else:
            norm_path = os.path.normpath(self.opt.pretrained_model)
            # Extract the grandparent folder name as the tag
            base_tag = os.path.basename(os.path.dirname(os.path.dirname(norm_path)))
            if not base_tag or base_tag == "log":
                base_tag = "test_results"
            save_tag = base_tag + snr_suffix
            log_dir = os.path.join("./log", save_tag)

        if should_save_files:
            os.makedirs(log_dir, exist_ok=True)
            log_file = os.path.join(log_dir, f"{save_tag}_test_summary.txt")
            csv_summary_file = os.path.join(log_dir, f"{save_tag}_test_summary.csv")
            csv_per_class_file = os.path.join(log_dir, f"{save_tag}_per_class_metrics.csv")

        print(DECOR)
        print(Fore.CYAN + Style.BRIGHT + "# Test score (Consolidated)")
        print(Fore.MAGENTA + f"Model : {self.opt.pretrained_model}")
        if getattr(self.opt, 'test_noise', False):
            print(Fore.MAGENTA + f"Noise : {getattr(self.opt, 'noise_type', 'none')} @ {target_snr} dB")
        if should_save_files:
            print(Fore.MAGENTA + f"Saved to : {log_dir}")
        else:
            print(Fore.MAGENTA + "Saved to : None (Skipped file write for noise test)")
        print(
            Fore.GREEN
            + "total params   : %d (%.2f M, %.2f MBytes)"
            % (
                self.total_params,
                self.total_params / 1e6,
                self.total_params * 4.0 / 1e6,
            )
        )
        if self.total_flops is not None:
            print(
                Fore.GREEN
                + "total FLOPs    : %d (%.2f GFLOPs) [batch=1; Mamba scan core not counted, see cal_flops]"
                % (self.total_flops, self.total_flops / 1e9)
            )
        print(
            Fore.BLUE + "Best Thresholds: " + Fore.YELLOW + str(np.round(thr_best, 4))
        )
        print(Fore.RED + f"AUROC (macro) : {auroc_macro:.4f}")
        print(Fore.RED + f"AUPRC (macro) : {auprc_macro:.4f}")
        print(
            Fore.RED
            + f"F1 (best-thr) : {f1_best:.4f} | Precision: {prec_best:.4f} | Recall: {rec_best:.4f} | Specificity: {spec_best:.4f}"
        )
        print(Fore.RED + f"F1 (@0.5)     : {f1_05:.4f}")
        print(Fore.RED + f"Cohen's kappa : {kappa:.4f}")
        print(Fore.RED + f"Hamming loss  : {hamm:.4f}")
        print(Fore.RED + f"Subset acc    : {subset_acc:.4f}")
        print(Fore.RED + f"Macro acc     : {macro_acc:.4f}")
        print(Fore.CYAN + "# Per-class AUROC : " + fmt_arr(auroc_per_class))
        print(Fore.CYAN + "# Per-class AUPRC : " + fmt_arr(auprc_per_class))
        print(Fore.CYAN + "# Per-class F1(best-thr)     : " + fmt_arr(f1_best_pc))
        print(Fore.CYAN + "# Per-class Spec(best-thr)   : " + fmt_arr(spec_best_pc))
        print(Fore.CYAN + "# Per-class Accuracy(best-thr): " + fmt_arr(acc_per_class))
        print(DECOR)

        if should_save_files:
            with open(log_file, "w", encoding="utf-8") as f:
                f.write("#" * 68 + "\n")
                f.write("# Test score (Consolidated)\n")
                f.write(f"{str(self.opt.pretrained_model)}\n")
                f.write(
                    "total params   : %d (%.2f M, %.2f MBytes)\n"
                    % (
                        self.total_params,
                        self.total_params / 1e6,
                        self.total_params * 4.0 / 1e6,
                    )
                )
                if self.total_flops is not None:
                    f.write(
                        "total FLOPs    : %d (%.2f GFLOPs) [batch=1; Mamba scan core not counted, see cal_flops]\n"
                        % (self.total_flops, self.total_flops / 1e9)
                    )
                f.write("\n")
                f.write(
                    f"Best Thresholds: {np.array2string(np.round(thr_best, 6), separator=', ')}\n"
                )
                f.write(f"AUROC (macro) : {auroc_macro:.6f}\n")
                f.write(f"AUPRC (macro) : {auprc_macro:.6f}\n")
                f.write(f"F1 (best-thr) : {f1_best:.6f}\n")
                f.write(f"Precision (best-thr) : {prec_best:.6f}\n")
                f.write(f"Recall (best-thr)    : {rec_best:.6f}\n")
                f.write(f"Specificity (best-thr): {spec_best:.6f}\n")
                f.write(f"F1 (@0.5)     : {f1_05:.6f}\n")
                f.write(f"Cohen_kappa   : {kappa:.6f}\n")
                f.write(f"Hamming_loss  : {hamm:.6f}\n")
                f.write(f"Subset_acc    : {subset_acc:.6f}\n")
                f.write(f"Macro_acc     : {macro_acc:.6f}\n\n")

                f.write("# Per-class AUROC:\n")
                f.write(f"{fmt_arr(auroc_per_class, 6)}\n")
                f.write("# Per-class AUPRC:\n")
                f.write(f"{fmt_arr(auprc_per_class, 6)}\n")
                f.write("# Per-class F1 (best-thr):\n")
                f.write(f"{fmt_arr(f1_best_pc, 6)}\n")
                f.write("# Per-class Specificity (best-thr):\n")
                f.write(f"{fmt_arr(spec_best_pc, 6)}\n")
                f.write("# Per-class Accuracy (best-thr):\n")
                f.write(f"{fmt_arr(acc_per_class, 6)}\n")
                f.write("#" * 68 + "\n")
                f.write("System has been finished.\n")

        # Save summary metrics to CSV
        summary_metrics = {
            "Total params": self.total_params,
        }
        if self.total_flops is not None:
            summary_metrics["Total FLOPs (batch=1)"] = self.total_flops
        summary_metrics.update({
            "AUROC (macro)": auroc_macro,
            "AUPRC (macro)": auprc_macro,
            "F1 (best-thr)": f1_best,
            "Precision (best-thr)": prec_best,
            "Recall (best-thr)": rec_best,
            "Specificity (best-thr)": spec_best,
            "F1 (@0.5)": f1_05,
            "Cohen's kappa": kappa,
            "Hamming loss": hamm,
            "Subset acc": subset_acc,
            "Macro acc": macro_acc,
        })
        self.final_metrics = summary_metrics

        if should_save_files:
            with open(csv_summary_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Metric", "Value"])
                for key, value in summary_metrics.items():
                    writer.writerow([key, f"{value:.6f}"])

            # Save per-class metrics to CSV
            C = y_true.shape[1]
            per_class_header = [
                "Class",
                "AUROC",
                "AUPRC",
                "F1 (best-thr)",
                "Precision (best-thr)",
                "Recall (best-thr)",
                "Specificity (best-thr)",
                "Accuracy (best-thr)",
                "Best Threshold",
            ]
            with open(csv_per_class_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(per_class_header)
                for c in range(C):
                    row = [
                        c,
                        f"{auroc_per_class[c]:.6f}",
                        f"{auprc_per_class[c]:.6f}",
                        f"{f1_best_pc[c]:.6f}",
                        f"{prec_best_pc[c]:.6f}",
                        f"{rec_best_pc[c]:.6f}",
                        f"{spec_best_pc[c]:.6f}",
                        f"{acc_per_class[c]:.6f}",
                        f"{thr_best[c]:.6f}",
                    ]
                    writer.writerow(row)
