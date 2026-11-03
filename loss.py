import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
import warnings


class BranchClassificationLoss(nn.Module):
    def __init__(self, opt, branch_weights=(1.0, 1.0, 1.0)):
        super().__init__()
        self.kind = opt.loss
        self.branch_weights = branch_weights
        self.gamma_pos = getattr(opt, "asl_gamma_pos", 1.0)
        self.gamma_neg = getattr(opt, "asl_gamma_neg", 4.0)
        self.clip = getattr(opt, "asl_clip", 0.05)

    def forward(self, branch_logits, norm_features, norm_proxies, target, **kwargs):
        y = target.float()
        terms = []
        for logits in branch_logits:
            if self.kind != "asl":
                terms.append(F.binary_cross_entropy_with_logits(logits.float(), y))
                continue
            positive = logits.float().sigmoid()
            negative = (1 - positive + self.clip).clamp(max=1)
            log_likelihood = y * positive.clamp_min(1e-8).log()
            log_likelihood += (1 - y) * negative.clamp_min(1e-8).log()
            with torch.no_grad():
                probability = positive * y + negative * (1 - y)
                gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
                weight = (1 - probability).pow(gamma)
            terms.append(-(weight * log_likelihood).mean())
        weights = self.branch_weights if len(self.branch_weights) == len(terms) else (1.0,) * len(terms)
        loss = sum(w * term for w, term in zip(weights, terms)) / sum(weights)
        return loss, {"loss_total": loss.detach()}


class CosineProxyAnchorLoss(nn.Module):
    def __init__(
        self,
        opt,
        branch_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
        alpha: float = 16.0,
        delta_p: float = 0.1,
        delta_n: float = -0.1,
    ):
        super().__init__()
        self.branch_weights = branch_weights
        self.alpha = getattr(opt, "proxy_a", alpha)
        self.delta_p = getattr(opt, "proxy_delta_p", delta_p)
        self.delta_n = getattr(opt, "proxy_delta_n", delta_n)

        legacy_delta = getattr(opt, "proxy_delta", None)
        if legacy_delta is not None:
            warnings.warn(
                "proxy_delta selects the legacy symmetric loss and overrides both "
                "margins; use proxy_delta_p and proxy_delta_n for new experiments.",
                UserWarning,
            )
            self.delta_p = self.delta_n = legacy_delta

    def forward(
        self,
        branch_logits: Tuple[torch.Tensor, ...],
        norm_features: Tuple[torch.Tensor, ...],
        norm_proxies: Tuple[torch.Tensor, ...],
        target: torch.Tensor,
        **kwargs,
    ):
        target_f = target.float()

        num_branches = len(norm_features)
        weights = (
            self.branch_weights
            if len(self.branch_weights) == num_branches
            else (1.0,) * num_branches
        )
        sum_w = sum(weights)

        pa_losses = []
        pos_mask = target_f
        neg_mask = 1.0 - target_f

        for i in range(num_branches):
            P_norm = norm_proxies[i]
            F_norm = norm_features[i]

            sim = torch.matmul(F_norm, P_norm.T)

            z_pos = -self.alpha * (sim - self.delta_p)
            z_pos = z_pos.masked_fill(pos_mask == 0, float("-inf"))

            # Positive PA terms average over present classes; negatives use all classes.
            valid_class_mask = pos_mask.sum(dim=0) > 0
            if valid_class_mask.any():
                loss_pos = F.softplus(
                    torch.logsumexp(z_pos[:, valid_class_mask], dim=0)
                ).mean()
            else:
                loss_pos = sim.sum() * 0.0

            z_neg = self.alpha * (sim + self.delta_n)
            z_neg = z_neg.masked_fill(neg_mask == 0, float("-inf"))

            valid_neg_mask = neg_mask.sum(dim=0) > 0
            if valid_neg_mask.any():
                loss_neg = F.softplus(
                    torch.logsumexp(z_neg[:, valid_neg_mask], dim=0)
                ).sum() / sim.shape[1]
            else:
                loss_neg = sim.sum() * 0.0

            loss_pa = loss_pos + loss_neg
            pa_losses.append(loss_pa)

        loss_pa_total = sum(
            w * l for w, l in zip(weights, pa_losses)
        ) / sum_w

        return loss_pa_total, {
            "loss_total": loss_pa_total.detach(),
            "alpha": self.alpha,
            "delta_p": self.delta_p,
            "delta_n": self.delta_n,
        }
