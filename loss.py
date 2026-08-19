import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F


class CosineProxyAnchorLoss(nn.Module):
    """
    Branch-wise Proxy-Anchor Loss (Cosine) for an arbitrary number of branches.

    Assumes proxy and features are already L2-normalized. The branch count
    is read from len(norm_features) at forward time. branch_weights is only
    used when its length matches that count; otherwise every branch gets
    weight 1.0 (which is also the __init__ default, so mismatched lengths
    behave the same as omitting branch_weights entirely).
    """

    def __init__(
        self,
        opt,
        branch_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
        alpha: float = 16.0,
        delta: float = 0.1,
    ):
        super().__init__()
        self.branch_weights = branch_weights
        self.alpha = getattr(opt, "proxy_a", alpha)
        self.delta = getattr(opt, "proxy_delta", delta)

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

            # Cosine similarity (both sides already L2-normalized)
            sim = torch.matmul(F_norm, P_norm.T)

            # (A) Positive pull
            z_pos = -self.alpha * (sim - self.delta)
            z_pos = z_pos.masked_fill(pos_mask == 0, float("-inf"))

            lse_pos = torch.logsumexp(z_pos, dim=0)
            lse_pos = lse_pos.masked_fill(lse_pos == float("-inf"), 0.0)
            pos_term = F.softplus(lse_pos)

            valid_class_mask = (pos_mask.sum(dim=0) > 0).float()
            valid_class_count = valid_class_mask.sum()

            if valid_class_count > 0:
                loss_pos = (pos_term * valid_class_mask).sum() / valid_class_count
            else:
                loss_pos = torch.tensor(0.0, device=sim.device)

            # (B) Negative push
            z_neg = self.alpha * (sim + self.delta)
            z_neg = z_neg.masked_fill(neg_mask == 0, float("-inf"))

            lse_neg = torch.logsumexp(z_neg, dim=0)
            lse_neg = lse_neg.masked_fill(lse_neg == float("-inf"), 0.0)
            neg_term = F.softplus(lse_neg)

            loss_neg = neg_term.mean()

            loss_pa = loss_pos + loss_neg
            pa_losses.append(loss_pa)

        loss_pa_total = sum(
            w * l for w, l in zip(weights, pa_losses)
        ) / sum_w

        return loss_pa_total, {
            "loss_total": loss_pa_total.detach(),
            "alpha": self.alpha,
            "delta": self.delta,
        }
