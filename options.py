"""
Docstring for Options:
This class centralizes the argument parser for ECG classification.
It defines hyperparameters and settings used for data processing,
model architecture, and training configurations.
"""

import argparse


class Options:
    def __init__(self):
        pass

    def init(self, parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        # ----------------------------
        # Global / training control
        # ----------------------------
        parser.add_argument(
            "--batch_size",
            type=int,
            default=64,
            help="Mini-batch size.",
        )
        parser.add_argument(
            "--nepoch",
            type=int,
            default=20,
            help="Total number of training epochs.",
        )
        parser.add_argument(
            "--lr_initial",
            type=float,
            default=1e-3,
            help="Initial learning rate.",
        )
        parser.add_argument(
            "--scheduler",
            type=str,
            default="multistep",
            choices=["multistep", "cosine", "cosine_restarts"],
            help="Learning rate scheduler.",
        )
        parser.add_argument(
            "--gamma",
            type=float,
            default=0.1,
            help="LR scheduler decay factor (used by MultiStepLR).",
        )
        parser.add_argument(
            "--num_runs",
            type=int,
            default=10,
            help="Number of training runs to average performance over (seeds "
            "0..num_runs-1). 1 = single run. Ignored for --label_type "
            "label_cpsc, which always runs a fixed 10-fold cross validation.",
        )

        # ----------------------------
        # Logging / device
        # ----------------------------
        parser.add_argument(
            "--device",
            type=str,
            default="cuda",
            help='Compute device ("cuda" or "cpu").',
        )

        # ----------------------------
        # Model / architecture
        # ----------------------------
        parser.add_argument(
            "--arch",
            type=str,
            default="ASHNet",
            choices=["ASHNet"],
            help="Model architecture name.",
        )
        parser.add_argument(
            "--loss",
            type=str,
            default="cosine_proxy_anchor",
            choices=["cosine_proxy_anchor"],
            help="Loss function type. cosine_proxy_anchor assumes proxy and "
            "feature are both already L2-normalized and applies a "
            "symmetric margin (--proxy_delta) scaled by --proxy_a.",
        )
        parser.add_argument(
            "--branch_weights",
            type=float,
            nargs="+",
            default=[1.0, 1.0, 1.0],
            help="Per-branch weights for --loss cosine_proxy_anchor. Length "
            "must match the number of branches the selected --arch returns "
            "(3 for ASHNet [default arch]: High/Low/Fused); a mismatched "
            "length falls back to uniform weight 1.0 per branch.",
        )
        parser.add_argument(
            "--classes",
            type=int,
            default=5,
            help="Number of output classes (e.g., 71=all, 5=superclass, 23=subclass, 12=rhythm, 19=form).",
        )
        parser.add_argument(
            "--head", type=int, default=16, help="Number of attention heads."
        )
        parser.add_argument(
            "--d_model",
            type=int,
            default=128,
            help="Transformer embedding dimension.",
        )
        parser.add_argument(
            "--d_ff", type=int, default=8, help="Transformer feed-forward dimension."
        )
        parser.add_argument(
            "--num_layers", type=int, default=1, help="Number of transformer layers."
        )
        parser.add_argument("--lead", type=int, default=12, help="Number of ECG leads.")
        parser.add_argument("--drop_out", type=float, default=0.2, help="Dropout rate.")

        # ----------------------------
        # ASHNet encoder branch taps
        # (ASHNet's high/low branches both tap the same shared conv
        # encoder cascade at a configurable total-downsample depth; other
        # archs ignore these.)
        # ----------------------------
        parser.add_argument(
            "--high_branch_downsample",
            type=int,
            default=8,
            choices=[4, 8, 16],
            help="Total downsampling factor from the raw signal to the "
            "high-resolution branch's tap point (4x = after the 1st VGG "
            "block/current default, 8x = 2nd block, 16x = 3rd block).",
        )
        parser.add_argument(
            "--low_branch_downsample",
            type=int,
            default=64,
            choices=[16, 32, 64, 128],
            help="Total downsampling factor from the raw signal to the "
            "low-resolution branch's tap point (64x = after the 5th/last "
            "VGG block/current default, 32x = 4th block, 16x = 3rd block).",
        )

        # ----------------------------
        # PureMambaBackbone Arguments
        # ----------------------------
        parser.add_argument(
            "--if_lead_embed",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Apply lead embedding.",
        )
        parser.add_argument(
            "--if_lead_shuffle",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Apply lead shuffle.",
        )
        parser.add_argument(
            "--if_bidirectional",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Use bidirectional Mamba.",
        )
        parser.add_argument(
            "--if_pad_chunk",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Apply pad chunking.",
        )

        # ----------------------------
        # Proxy-related (metric learning)
        # ----------------------------
        parser.add_argument(
            "--proxy_a",
            type=float,
            default=16,
            help="Cosine similarity scale (alpha) for CosineProxyAnchorLoss.",
        )
        parser.add_argument(
            "--proxy_delta",
            type=float,
            default=0.1,
            help="Symmetric positive/negative margin (delta) for "
            "CosineProxyAnchorLoss.",
        )

        # ----------------------------
        # Resume training
        # ----------------------------
        parser.add_argument(
            "--pretrained",
            type=bool,
            default=False,
            help="Set True to resume training from --pretrained_model.",
        )
        parser.add_argument(
            "--pretrained_model",
            type=str,
            default="",
            help="Checkpoint path to resume training from (used when --pretrained is set).",
        )
        # ----------------------------
        # Dataset / preprocessing
        # ----------------------------
        parser.add_argument(
            "--fs",
            type=int,
            default=100,
            help="Sampling frequency of ECG.",
        )
        parser.add_argument(
            "--label_type",
            type=str,
            default="label_diag_superclass",
            help="Label type (e.g., label_all, label_diag_superclass, "
            "label_diag_subclass, label_rhythm, label_form for PTB-XL, or 'cpsc' for CPSC 2018).",
        )

        parser.add_argument(
            "--valid_fold",
            type=int,
            default=9,
            help="Validation fold index.",
        )
        parser.add_argument(
            "--test_fold",
            type=int,
            default=10,
            help="Test fold index.",
        )

        parser.add_argument(
            "--data_length", type=int, default=10, help="ECG segment length in seconds."
        )
        parser.add_argument(
            "--samples",
            type=int,
            default=5000,
            help="Number of samples to use from ECG data.",
        )
        parser.add_argument(
            "--data_path",
            type=str,
            default="./dataset/PTBXL_fs100",
            help="Dataset root directory for training/validation.",
        )

        # ----------------------------
        # Robustness Testing (Noise)
        # ----------------------------
        parser.add_argument(
            "--test_noise",
            type=bool,
            default=False,
            help="Apply physiological noise for robustness test during validation/testing.",
        )
        parser.add_argument(
            "--noise_type",
            type=str,
            default="hybrid",
            choices=["bw", "emg", "pli_50", "pli_40", "hybrid"],
            help="Type of noise to inject.",
        )
        parser.add_argument(
            "--target_snr",
            type=float,
            default=20.0,
            help="Target SNR in dB for noise injection.",
        )

        original_parse_args = parser.parse_args

        def custom_parse_args(*args, **kwargs):
            opt = original_parse_args(*args, **kwargs)
            if getattr(opt, "label_type", "") == "label_cpsc":
                opt.data_path = f"./dataset/CPSC_fs{getattr(opt, 'fs', 100)}"
            return opt

        parser.parse_args = custom_parse_args
        return parser
