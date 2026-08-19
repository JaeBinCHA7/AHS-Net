import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional
from einops import rearrange
from timm.models.layers import DropPath, trunc_normal_
from mamba_ssm import Mamba3


# ------------------------------------------------------------
# VGG-style stage: conv-conv-conv-maxpool, no dilation. Channel growth
# happens on the stage's first conv, matching VGG's own convention.
#
# Dense convs only (no depthwise-separable/residual/SE) - an earlier
# rewrite using those measurably hurt AUROC/AUPRC, likely because this
# encoder is too shallow (1-3 blocks/branch) to make up for a
# depthwise-separable block's weaker per-layer features.
# ------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_channel: int, out_channel: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channel, out_channel, kernel, padding=kernel // 2, stride=stride
        )
        self.bn = nn.BatchNorm1d(out_channel)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(self.bn(self.conv(x)))


class ConvDownsampleBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int = 3,
        pool_size: int = 4,
    ):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, out_channels, kernel)
        self.conv2 = ConvBlock(out_channels, out_channels, kernel)
        self.conv3 = ConvBlock(out_channels, out_channels, kernel)
        self.pooling = nn.MaxPool1d(pool_size) if pool_size > 1 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return self.pooling(x)


# ------------------------------------------------------------
# Lead-wise Attention & Pooling
# ------------------------------------------------------------
class LeadAttention(nn.Module):
    def __init__(self, in_channels, hidden_dim=64, num_leads=12):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_leads = num_leads

        self.query = nn.Linear(in_channels, hidden_dim)
        self.key = nn.Linear(in_channels, hidden_dim)
        self.value = nn.Linear(in_channels, in_channels)

        # Pre-norm before QKV: softmax attention is scale-sensitive, and the
        # VGG-style encoder pools straight into this module without a
        # BatchNorm to normalize the input first. Pure pre-norm (no
        # post-norm after the residual) matches
        # PureMambaBlock/AttentionSequenceMixer and keeps output magnitude
        # meaningful for the downstream proxy-anchor loss.
        self.norm_in = nn.LayerNorm(in_channels)
        self.proj = nn.Linear(in_channels, in_channels)

    def forward(self, x: Tensor):
        B, L, C, T = x.shape
        x_res = x

        z = x.permute(0, 3, 1, 2)
        z = self.norm_in(z)
        q = self.query(z)
        k = self.key(z)
        v = self.value(z)

        logits = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(q.size(-1))
        logits = logits - logits.max(dim=-1, keepdim=True).values
        attn = F.softmax(logits, dim=-1)

        out = torch.matmul(attn, v)
        out = self.proj(out)

        out = out.permute(0, 2, 3, 1)
        out = out + x_res

        return out, attn


class AttentionPooling1d(nn.Module):
    def __init__(self, in_channels: int, L: int = 128, use_gated: bool = True):
        super().__init__()
        self.use_gated = use_gated

        self.V = nn.Conv1d(in_channels, L, kernel_size=1)

        if self.use_gated:
            self.U = nn.Conv1d(in_channels, L, kernel_size=1)

        self.w = nn.Conv1d(L, 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        v_out = torch.tanh(self.V(x))

        if self.use_gated:
            u_out = torch.sigmoid(self.U(x))
            attn_inter = v_out * u_out
        else:
            attn_inter = v_out

        attn_scores = self.w(attn_inter)
        attn_weights = F.softmax(attn_scores, dim=-1)

        return torch.sum(x * attn_weights, dim=-1)


# ------------------------------------------------------------
# Pure Mamba Blocks & Backbone
# ------------------------------------------------------------
class PureMambaBlock(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=64,
        if_bidirectional=False,
        drop_path=0.0,
        headdim=64,
        is_mimo=True,
        mimo_rank=4,
        dtype=torch.float32,
        chunk_size=8,
        if_pad_chunk=True,
    ):
        super().__init__()
        self.if_bidirectional = if_bidirectional
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm = nn.LayerNorm(d_model)
        self.mamba_f = Mamba3(
            d_model=d_model,
            d_state=d_state,
            headdim=headdim,
            is_mimo=is_mimo,
            mimo_rank=mimo_rank,
            chunk_size=chunk_size,
            is_outproj_norm=False,
            dtype=dtype,
        )
        if self.if_bidirectional:
            self.mamba_b = Mamba3(
                d_model=d_model,
                d_state=d_state,
                headdim=headdim,
                is_mimo=is_mimo,
                mimo_rank=mimo_rank,
                chunk_size=chunk_size,
                is_outproj_norm=False,
                dtype=dtype,
            )

    def forward(self, x):
        residual = x
        x_norm = self.norm(x)

        orig_dtype = x_norm.dtype
        x_norm_cast = x_norm.to(self.mamba_f.in_proj.weight.dtype)

        x_mamba, mh_feat = self.mamba_f(x_norm_cast)

        if self.if_bidirectional:
            x_mamba_b, _ = self.mamba_b(x_norm_cast.flip([1]))
            x_mamba = x_mamba + x_mamba_b.flip([1])

        return residual + self.drop_path(x_mamba.to(orig_dtype)), mh_feat


class PureMambaBackbone(nn.Module):
    def __init__(
        self,
        d_model,
        depth,
        num_leads=12,
        time_steps=125,
        if_lead_embed=False,
        if_time_embed=False,
        if_lead_shuffle=False,
        if_bidirectional=False,
        d_state=64,
        drop_rate=0.0,
        drop_path_rate=0.1,
        headdim=64,
        is_mimo=True,
        mimo_rank=4,
        dtype=torch.float32,
        chunk_size=8,
        if_pad_chunk=True,
    ):
        super().__init__()
        self.num_leads = num_leads
        self.time_steps = time_steps
        self.if_lead_embed = if_lead_embed
        self.if_time_embed = if_time_embed
        self.if_lead_shuffle = if_lead_shuffle
        self.chunk_size = chunk_size
        self.if_pad_chunk = if_pad_chunk

        if self.if_time_embed:
            self.time_pos_embed = nn.Parameter(torch.zeros(1, 1, time_steps, d_model))
            trunc_normal_(self.time_pos_embed, std=0.02)
        if self.if_lead_embed:
            self.lead_pos_embed = nn.Parameter(torch.zeros(1, num_leads, 1, d_model))
            trunc_normal_(self.lead_pos_embed, std=0.02)

        # Learnable separator token marking boundaries between leads
        self.sep_token = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        trunc_normal_(self.sep_token, std=0.02)

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.layers = nn.ModuleList(
            [
                PureMambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    if_bidirectional=if_bidirectional,
                    drop_path=dpr[i],
                    headdim=headdim,
                    is_mimo=is_mimo,
                    mimo_rank=mimo_rank,
                    dtype=dtype,
                    chunk_size=chunk_size,
                )
                for i in range(depth)
            ]
        )
        self.norm_f = nn.LayerNorm(d_model)

    def forward(self, x):
        B, L, T, C = x.shape

        if self.if_time_embed:
            x = x + self.time_pos_embed
        if self.if_lead_embed:
            x = x + self.lead_pos_embed

        shuffle_applied = self.if_lead_shuffle and self.training
        if shuffle_applied:
            idx = torch.randperm(L, device=x.device)
            x = x[:, idx, :, :]

        if self.if_pad_chunk:
            # Pad each lead's own time axis to a multiple of chunk_size, so
            # chunks never straddle a lead boundary
            pad_len = (self.chunk_size - (T % self.chunk_size)) % self.chunk_size
            if pad_len > 0:
                sep_block = self.sep_token.expand(B, L, pad_len, C)
                x = torch.cat([x, sep_block], dim=2)

            x = rearrange(self.pos_drop(x), "b l t c -> b (l t) c")
        else:
            # Flatten first, then pad only to the flattened length (L*T) -
            # simpler but the zero padding can straddle a lead boundary
            x = rearrange(self.pos_drop(x), "b l t c -> b (l t) c")
            total_len = L * T
            pad_len = (
                self.chunk_size - (total_len % self.chunk_size)
            ) % self.chunk_size
            if pad_len > 0:
                x = F.pad(x.transpose(1, 2), (0, pad_len)).transpose(1, 2)

        final_mh_feat = None
        for layer in self.layers:
            x, final_mh_feat = layer(x)

        if self.if_pad_chunk:
            x = rearrange(self.norm_f(x), "b (l t) c -> b l t c", l=L)
            if pad_len > 0:
                x = x[:, :, :-pad_len, :]
        else:
            if pad_len > 0:
                x = x[:, :-pad_len, :]
            x = rearrange(self.norm_f(x), "b (l t) c -> b l t c", l=L, t=T)

        if shuffle_applied:
            x = x[:, torch.argsort(idx), :, :]
        return x, final_mh_feat


# ------------------------------------------------------------
# Attention Sequence Mixer (Mamba stand-in for the low-resolution branch)
#
# Replaces an earlier per-lead conv mixer that had no cross-lead mixing
# beyond what LeadAttention does at a single timestep: that helped Rhythm
# (a whole-heart property, redundant across leads) but hurt Superclass
# diagnoses, which depend on comparing specific leads over time.
#
# Flattens leads+time into one sequence and mixes with full self-attention
# - cheap at the low branch's ~180 tokens, unlike the high branch's ~3000.
# Needs its own lead/time positional embeddings since attention (unlike
# Mamba's recurrence or conv's sliding window) has no inherent sense of
# position.
# ------------------------------------------------------------
class AttentionSequenceMixer(nn.Module):
    def __init__(self, d_model: int, num_leads: int, time_steps: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.lead_pos_embed = nn.Parameter(torch.zeros(1, num_leads, 1, d_model))
        self.time_pos_embed = nn.Parameter(torch.zeros(1, 1, time_steps, d_model))
        trunc_normal_(self.lead_pos_embed, std=0.02)
        trunc_normal_(self.time_pos_embed, std=0.02)

        self.norm = nn.LayerNorm(d_model)
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.proj = nn.Linear(d_model, d_model)

        # Exit-point norm (mirrors PureMambaBackbone's norm_f) bounds this
        # branch's output magnitude for the downstream proxy-anchor loss;
        # LeadAttention stays pure pre-norm since it isn't the branch exit.
        self.norm_f = nn.LayerNorm(d_model)

    def forward(self, x: Tensor):
        L = x.shape[1]

        x = x + self.lead_pos_embed + self.time_pos_embed
        residual = x

        x_norm = self.norm(x)
        seq = rearrange(x_norm, "b l t c -> b (l t) c")

        q = rearrange(self.query(seq), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.key(seq), "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.value(seq), "b n (h d) -> b h n d", h=self.num_heads)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits - logits.max(dim=-1, keepdim=True).values
        attn = F.softmax(logits, dim=-1)

        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.proj(out)
        out = rearrange(out, "b (l t) c -> b l t c", l=L)

        return self.norm_f(residual + out), None


# ------------------------------------------------------------
# Multi-Scale Gated Fusion Block (2-branch: High + Low)
# ------------------------------------------------------------
class MultiScaleGatedFusionBlock(nn.Module):
    def __init__(self, in_channels=128, out_channels=128):
        super().__init__()
        self.squeeze = nn.Conv1d(
            in_channels * 2, in_channels, kernel_size=1, bias=False
        )
        self.bn_squeeze = nn.BatchNorm1d(in_channels)

        self.fusion_conv = nn.Conv1d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn_fusion = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=False)

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(out_channels, out_channels // 4, kernel_size=1, bias=False),
            self.relu,
            nn.Conv1d(out_channels // 4, out_channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, seq_high: Tensor, seq_low: Tensor) -> Tensor:
        B, C, L, T_high = seq_high.shape
        _, _, _, T_low = seq_low.shape

        sh = seq_high.reshape(B * L, C, T_high)
        sl = seq_low.reshape(B * L, C, T_low)

        target_length = T_low

        high_down = F.adaptive_max_pool1d(sh, target_length)

        fused_concat = torch.cat([high_down, sl], dim=1)

        x = self.relu(self.bn_squeeze(self.squeeze(fused_concat)))
        x = self.relu(self.bn_fusion(self.fusion_conv(x)))

        g = self.gate(x)
        x = x * g

        return x.reshape(B, -1, L, target_length)


# ------------------------------------------------------------
# Full Model (ASHNet)
#
# forward() L2-normalizes both feature and proxy before the dot product,
# producing pure cosine-similarity logits. norm_features is returned
# directly (already normalized) since loss.py's CosineProxyAnchorLoss
# assumes both proxy and feature are already L2-normalized.
# ------------------------------------------------------------
class ASHNet(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.n_layer = getattr(opt, "num_layers", 1)
        self.n_class = getattr(opt, "classes", 5)
        self.real_lead = getattr(opt, "lead", 12)
        self.drop_out = getattr(opt, "drop_out", 0.0)
        self.if_lead_embed = getattr(opt, "if_lead_embed", True)
        self.if_time_embed = getattr(opt, "if_time_embed", False)
        self.if_lead_shuffle = getattr(opt, "if_lead_shuffle", False)
        self.if_bidirectional = getattr(opt, "if_bidirectional", True)
        self.if_pad_chunk = getattr(opt, "if_pad_chunk", True)
        self.chunk_size = 8
        self.d_state = getattr(opt, "d_state", 64)
        self.headdim = getattr(opt, "headdim", 64)
        self.is_mimo = getattr(opt, "is_mimo", True)
        self.mimo_rank = getattr(opt, "mimo_rank", 4)
        self.mamba_dtype = torch.bfloat16

        # Encoder cascade: conv_start halves the time axis (2x), and each
        # stage after it halves again, so stage i reaches downsample
        # 2**(i+2). Both branches tap this SAME shared cascade at their own
        # configurable depth (high/low_branch_downsample) rather than fixed
        # positions, so only as many stages get built as the deeper tap
        # needs. Defaults (4x/64x): high branch stays local/short-RF (fine
        # morphology), low branch gets a wide RF (global/rhythm context).
        #
        # conv_start is a plain strided ConvBlock, not a full
        # ConvDownsampleBlock: it runs on the raw signal at the model's
        # longest sequence length, so - like a lightweight stem conv (e.g.
        # ResNet) - it stays a single conv.
        self.conv_start = ConvBlock(1, 32, kernel=3, stride=2)

        high_ds = getattr(opt, "high_branch_downsample", 4)
        low_ds = getattr(opt, "low_branch_downsample", 64)
        self.high_stage_idx = int(math.log2(high_ds)) - 2
        self.low_stage_idx = int(math.log2(low_ds)) - 2
        n_stages = max(self.high_stage_idx, self.low_stage_idx) + 1

        stages = []
        stage_in_channels = 32
        for _ in range(n_stages):
            stages.append(ConvDownsampleBlock(stage_in_channels, 128, pool_size=2))
            stage_in_channels = 128
        self.stages = nn.ModuleList(stages)

        input_t_dim = getattr(opt, "fs", 100) * getattr(opt, "data_length", 10)
        stage_t = [input_t_dim // 2]  # after conv_start
        for _ in range(n_stages):
            stage_t.append(stage_t[-1] // 2)
        t1 = stage_t[self.high_stage_idx + 1]  # high branch tap
        t2 = stage_t[self.low_stage_idx + 1]  # low branch tap

        self.mamba_branch_high = PureMambaBackbone(
            d_model=128,
            depth=self.n_layer,
            num_leads=self.real_lead,
            time_steps=t1,
            if_lead_embed=self.if_lead_embed,
            if_time_embed=self.if_time_embed,
            if_lead_shuffle=self.if_lead_shuffle,
            if_bidirectional=self.if_bidirectional,
            d_state=self.d_state,
            drop_rate=self.drop_out,
            headdim=min(self.headdim, 128),
            is_mimo=self.is_mimo,
            mimo_rank=self.mimo_rank,
            dtype=self.mamba_dtype,
            chunk_size=self.chunk_size,
            if_pad_chunk=self.if_pad_chunk,
        )
        # Low branch uses AttentionSequenceMixer (Global Lead Attention)
        # instead of Mamba - at 64x downsampling each lead is only ~15
        # tokens (~180 total across 12 leads), too short for Mamba's
        # efficiency advantage to matter, but full attention still needs
        # cross-lead mixing restored (see AttentionSequenceMixer docstring).
        self.low_branch_mixer = AttentionSequenceMixer(
            d_model=128, num_leads=self.real_lead, time_steps=t2
        )

        self.lead_attn_high = LeadAttention(in_channels=128, num_leads=self.real_lead)
        # No lead_attn_low: AttentionSequenceMixer's full (lead, time)
        # attention already subsumes same-timestep cross-lead mixing (any
        # token can attend directly to any other, unlike Mamba's high
        # branch, where cross-lead influence only flows indirectly through
        # the recurrent state) - a separate lead-only attention pass ahead
        # of it would be redundant.

        self.attn_pool_high = AttentionPooling1d(in_channels=128)
        self.attn_pool_low = AttentionPooling1d(in_channels=128)
        self.attn_pool_fused = AttentionPooling1d(in_channels=128)

        self.multi_scale_fusion = MultiScaleGatedFusionBlock(
            in_channels=128, out_channels=128
        )

        self.feat_dim = 128

        self.proxies = nn.Parameter(torch.randn(3, self.n_class, self.feat_dim) * 0.02)

    def _get_sequence_features(self, x, backbone, lead_attn):
        x = rearrange(x, "(b l) c t -> b l c t", l=self.real_lead)

        if lead_attn is not None:
            x, _ = lead_attn(x)

        x = rearrange(x, "b l c t -> b l t c")
        x_mamba, _ = backbone(x)
        x_seq = rearrange(x_mamba, "b l t c -> b c l t")
        return x_seq

    def _pool_features(self, x_seq, attn_pooler):
        B, C, L, T = x_seq.shape
        x_seq_flat = x_seq.reshape(B, C, L * T)
        return attn_pooler(x_seq_flat)

    def forward(self, x: Tensor):
        B, L, T = x.shape
        x = x.reshape(B * L, 1, T)

        h = self.conv_start(x)
        stage_outputs = []
        for stage in self.stages:
            h = stage(h)
            stage_outputs.append(h)
        x1 = stage_outputs[self.high_stage_idx]
        x_low = stage_outputs[self.low_stage_idx]

        seq_high = self._get_sequence_features(
            x1, self.mamba_branch_high, self.lead_attn_high
        )
        seq_low = self._get_sequence_features(
            x_low, self.low_branch_mixer, None
        )

        feat_high = self._pool_features(seq_high, self.attn_pool_high)
        feat_low = self._pool_features(seq_low, self.attn_pool_low)

        seq_fused = self.multi_scale_fusion(seq_high, seq_low)
        feat_fused = self._pool_features(seq_fused, self.attn_pool_fused)

        target_dtype, target_device = feat_high.dtype, feat_high.device
        feat_high_f32 = feat_high.to(torch.float32)
        feat_low_f32 = feat_low.to(torch.float32)
        feat_fused_f32 = feat_fused.to(torch.float32)

        # Cosine similarity: both feature and proxy are L2-normalized
        feat_high_norm = F.normalize(feat_high_f32, p=2, dim=-1, eps=1e-8)
        feat_low_norm = F.normalize(feat_low_f32, p=2, dim=-1, eps=1e-8)
        feat_fused_norm = F.normalize(feat_fused_f32, p=2, dim=-1, eps=1e-8)

        P_high_norm = F.normalize(
            self.proxies[0].to(target_device, dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-8,
        )
        P_low_norm = F.normalize(
            self.proxies[1].to(target_device, dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-8,
        )
        P_fused_norm = F.normalize(
            self.proxies[2].to(target_device, dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-8,
        )

        sim_high = F.linear(feat_high_norm, P_high_norm)
        sim_low = F.linear(feat_low_norm, P_low_norm)
        sim_fused = F.linear(feat_fused_norm, P_fused_norm)

        mean_logits = (sim_high + sim_low + sim_fused) / 3.0

        # CosineProxyAnchorLoss (loss.py) assumes this feature slot is
        # already L2-normalized, so norm_features is returned directly.
        norm_features = (feat_high_norm, feat_low_norm, feat_fused_norm)
        norm_proxies = (P_high_norm, P_low_norm, P_fused_norm)
        all_logits = (sim_high, sim_low, sim_fused)

        return mean_logits.to(target_dtype), all_logits, norm_features, norm_proxies
