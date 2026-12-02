"""Siamese Swin Transformer with Cross-Attention for post-disaster building damage assessment.

Architecture overview:
  1. Shared pretrained Swin Transformer backbone (via timm) extracts spatial token maps
     for both pre-disaster and post-disaster crops.
  2. Bidirectional Multi-Head Cross-Attention lets post-disaster tokens query pre-disaster
     tokens (and vice versa) to capture structural changes even under slight misalignment.
  3. Fusion of [f_pre, f_post, |f_post - f_pre|, f_cross].
  4. Main 4-class damage classification head + auxiliary 3-logit ordinal head (y>0, y>1, y>2).
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionBlock(nn.Module):
    """Pre-Norm Multi-Head Cross-Attention block with residual FFN."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, drop: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=drop, batch_first=True
        )
        self.drop_path = nn.Dropout(drop)
        self.norm_ffn = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(
        self, q: torch.Tensor, kv: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        attn_out, attn_w = self.attn(
            qn, kvn, kvn, need_weights=return_attn, average_attn_weights=True
        )
        x = q + self.drop_path(attn_out)
        x = x + self.ffn(self.norm_ffn(x))
        return x, attn_w


class SiameseSwinCrossAttention(nn.Module):
    """Siamese Swin Transformer with spatial Cross-Attention and optional ordinal auxiliary head."""

    def __init__(
        self,
        arch: str = "swin_tiny_patch4_window7_224",
        img_size: int = 224,
        pretrained: bool = True,
        attn_dim: int = 256,
        num_heads: int = 8,
        drop: float = 0.2,
        use_ordinal: bool = True,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.arch = arch
        self.img_size = img_size
        self.use_ordinal = use_ordinal
        self.bidirectional = bidirectional

        self.bb = timm.create_model(
            arch, pretrained=pretrained, num_classes=0, img_size=img_size
        )
        self.feat_dim = self.bb.num_features
        self.attn_dim = attn_dim

        self.proj = nn.Sequential(
            nn.Linear(self.feat_dim, attn_dim),
            nn.LayerNorm(attn_dim),
        )
        self.cross_post_to_pre = CrossAttentionBlock(
            dim=attn_dim, num_heads=num_heads, drop=min(drop, 0.2)
        )
        if bidirectional:
            self.cross_pre_to_post = CrossAttentionBlock(
                dim=attn_dim, num_heads=num_heads, drop=min(drop, 0.2)
            )
            cross_out_dim = 2 * attn_dim
        else:
            self.cross_pre_to_post = None
            cross_out_dim = attn_dim

        # Fusion of [f_pre, f_post, |f_post - f_pre|, f_cross]
        fused_dim = 3 * self.feat_dim + cross_out_dim
        self.shared_fusion = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(drop),
            nn.Linear(fused_dim, 512),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.cls_head = nn.Linear(512, 4)
        self.ord_head = nn.Linear(512, 3) if use_ordinal else None

    def _extract_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract spatial tokens of shape (B, N, C) and spatial grid (H, W)."""
        feats = self.bb.forward_features(x)
        if feats.ndim == 4:
            # timm Swin outputs NHWC: (B, H, W, C); handle NCHW safely if ever encountered
            if feats.shape[-1] == self.feat_dim:
                b, h, w, c = feats.shape
                tokens = feats.reshape(b, h * w, c)
            else:
                b, c, h, w = feats.shape
                tokens = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
            return tokens, (h, w)
        if feats.ndim == 3:
            b, n, c = feats.shape
            side = int(round(n ** 0.5))
            return feats, (side, side)
        raise ValueError(f"Unexpected Swin feature shape: {tuple(feats.shape)}")

    def forward(
        self, pre: torch.Tensor, post: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, dict]:
        bsz = pre.shape[0]
        tokens, hw = self._extract_tokens(torch.cat([pre, post], dim=0))
        tok_pre, tok_post = tokens[:bsz], tokens[bsz:]

        # Global pooled features from pre and post branches
        f_pre = tok_pre.mean(dim=1)
        f_post = tok_post.mean(dim=1)
        f_diff = torch.abs(f_post - f_pre)

        # Cross-attention over spatial tokens
        p_pre = self.proj(tok_pre)
        p_post = self.proj(tok_post)
        c_post, attn_p2p = self.cross_post_to_pre(p_post, p_pre, return_attn=return_attn)
        if self.bidirectional and self.cross_pre_to_post is not None:
            c_pre, attn_pre2post = self.cross_pre_to_post(p_pre, p_post, return_attn=return_attn)
            f_cross = torch.cat([c_post.mean(dim=1), c_pre.mean(dim=1)], dim=1)
        else:
            attn_pre2post = None
            f_cross = c_post.mean(dim=1)

        fused = torch.cat([f_pre, f_post, f_diff, f_cross], dim=1)
        h = self.shared_fusion(fused)
        cls_logits = self.cls_head(h)
        ord_logits = self.ord_head(h) if self.ord_head is not None else None

        if return_attn:
            aux = {
                "grid_hw": hw,
                "attn_post_to_pre": attn_p2p,
                "attn_pre_to_post": attn_pre2post,
            }
            return cls_logits, ord_logits, aux
        return cls_logits, ord_logits


def swin_probs_from(
    cls_logits: torch.Tensor, ord_logits: torch.Tensor | None = None
) -> torch.Tensor:
    """Convert classification + optional ordinal logits into calibrated class probabilities."""
    p_cls = cls_logits.float().softmax(dim=1)
    if ord_logits is None:
        return p_cls
    g = ord_logits.float().sigmoid()  # P(y > k) for k in {0, 1, 2}
    g = torch.cummin(g, dim=1).values  # Enforce monotonic decreasing thresholds
    p_ord = torch.stack(
        [1.0 - g[:, 0], g[:, 0] - g[:, 1], g[:, 1] - g[:, 2], g[:, 2]], dim=1
    ).clamp_(1e-6, 1.0)
    p_ord = p_ord / p_ord.sum(dim=1, keepdim=True)
    return 0.5 * (p_cls + p_ord)


def swin_loss_fn(
    cls_logits: torch.Tensor,
    ord_logits: torch.Tensor | None,
    targets: torch.Tensor,
    smoothing: float = 0.1,
    lam_ord: float = 0.5,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Cross-Entropy loss + optional auxiliary ordinal BCE loss."""
    ce = F.cross_entropy(
        cls_logits.float(), targets, weight=class_weights, label_smoothing=smoothing
    )
    if ord_logits is None or lam_ord <= 0.0:
        return ce
    thresholds = torch.arange(3, device=targets.device)[None, :]
    ord_targets = (targets[:, None] > thresholds).float()
    bce = F.binary_cross_entropy_with_logits(ord_logits.float(), ord_targets)
    return ce + lam_ord * bce
