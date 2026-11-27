# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Omni-fMRI: atlas-free fMRI foundation model on whole 4-D volumes [1]_.

Port of the encoder from https://github.com/OneMore1/Omni-fMRI (the MAE
decoder is not needed downstream), with these adaptations:

* **neuralset input** -- the model takes the ``(B, X, Y, Z, T)`` volumes of
  ``FmriExtractor(projection=None)`` and fits them to the pretrained grid the
  way the authors' ``preprocessing.py`` and ``extract_feat.py --pad-short``
  do: symmetric crop/pad to ``img_size`` cubed, first ``n_frames`` TRs kept
  (zero-padded when shorter), then one z-score over non-zero voxels.
* **Padded attention** -- the dynamic patching gives every sample a different
  number of tokens.  The original packs them for ``flash_attn_varlen_func``;
  here they stay padded with a key-padding mask, which gives the same output
  with plain ``scaled_dot_product_attention``.
* **Fixed-size output** -- because the token count varies, the encoder-only
  output (``n_outputs=None``, head handled by a ``DownstreamWrapper``) is the
  pooled ``(B, embed_dim)`` representation (CLS token by default, as in the
  authors' fine-tuning), not the token sequence.
* **Pretrained loading** -- ``from_pretrained_name`` is a Hugging Face repo
  (``"OneMore1/Omni-fMRI"``) or a local checkpoint path; the encoder weights
  are renamed to this module's layout and loaded strictly.

References
----------
.. [1] Wang, Mo, et al. "Omni-fMRI: A Universal Atlas-Free fMRI Foundation
   Model." ICML 2026, arXiv:2601.23090.
"""

import logging
import typing as tp
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import StochasticDepth

from .base import BaseBrainModelConfig

logger = logging.getLogger(__name__)

Grid = tuple[int, int, int]

#: Checkpoint encoder key prefix -> this module's prefix.  The original encoder
#: holds the patch merger in ``mixed_patch``, which also re-registers the shared
#: ``patch_embed`` / ``cls_token`` / ``pos_embed`` (dropped as duplicates).
_CHECKPOINT_RENAMES: dict[str, str | None] = {
    "mixed_patch.patch_attn.": "patch_attn.",
    "mixed_patch.zero_conv.": "zero_conv.",
    "mixed_patch.": None,
    "patch_tokenizer.": None,  # unused mean/std buffers
}


class OmniFmri(BaseBrainModelConfig):
    """Config for the Omni-fMRI encoder.

    Defaults are the released checkpoint's architecture; change them only to
    train from scratch.

    Parameters
    ----------
    img_size : int
        Side of the cubic spatial grid the volumes are cropped/padded to.
    n_frames : int
        Number of TRs the model sees (input channels of the patch embedding).
        Longer windows keep their first ``n_frames`` TRs; shorter ones are
        zero-padded.
    patch_size : int
        Side of the smallest (base) patch.  Coarser scales double it.
    num_scales : int
        Number of patch scales of the dynamic tokenizer.
    thresholds : list of float
        Per coarse scale, the local-std threshold below which a region is
        embedded as one coarse patch instead of fine ones.
    background_threshold : float
        Patches whose maximal absolute value is below this are dropped.
    embed_dim, depth, num_heads, mlp_ratio, qkv_bias, qk_norm :
        Transformer encoder size.
    gate_attention : {"none", "headwise", "elementwise"}
        Sigmoid gating of the attention output.
    drop_path_rate : float
        Maximal stochastic-depth rate (linearly increasing over blocks).
    normalize : bool
        Z-score each sample over its non-zero voxels, as in the authors'
        preprocessing.  Disable only for inputs normalized that way already.
    pooling : {"cls", "mean"}
        Pooled representation: final CLS token, or mean of the patch tokens.
    from_pretrained_name : str or None
        Hugging Face repo id or local checkpoint path to load the encoder from.
    pretrained_filename : str
        Checkpoint file inside the Hugging Face repo.
    """

    img_size: int = 96
    n_frames: int = 40
    patch_size: int = 4
    num_scales: int = 2
    thresholds: list[float] = [0.23]
    background_threshold: float = 1e-2
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    qk_norm: bool = True
    gate_attention: tp.Literal["none", "headwise", "elementwise"] = "elementwise"
    drop_path_rate: float = 0.1
    normalize: bool = True
    pooling: tp.Literal["cls", "mean"] = "cls"
    from_pretrained_name: str | None = None
    pretrained_filename: str = "checkpoint.pth"

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if len(self.thresholds) != self.num_scales - 1:
            raise ValueError(
                f"thresholds needs one value per coarse scale ({self.num_scales - 1}), "
                f"got {self.thresholds}"
            )
        coarsest = self.patch_size * 2 ** (self.num_scales - 1)
        if self.img_size % coarsest:
            raise ValueError(
                f"img_size={self.img_size} must be divisible by the coarsest "
                f"patch size {coarsest}"
            )

    def build(self, n_temporal_samples: int, n_outputs: int | None = None) -> nn.Module:
        if n_temporal_samples != self.n_frames:
            logger.warning(
                "Omni-fMRI sees %d TRs; windows of %d TRs will be %s.",
                self.n_frames,
                n_temporal_samples,
                "zero-padded" if n_temporal_samples < self.n_frames else "cropped",
            )
        model = OmniFmriModel(self, n_outputs=n_outputs)
        if self.from_pretrained_name is not None:
            model.load_pretrained(self._checkpoint_path())
        return model

    def _checkpoint_path(self) -> Path:
        assert self.from_pretrained_name is not None
        local = Path(self.from_pretrained_name).expanduser()
        if local.is_file():
            return local
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.from_pretrained_name, self.pretrained_filename))


class _Attention(nn.Module):
    """Multi-head self-attention with QK-norm and optional output gating.

    The gate is packed into ``qkv`` between the query and the key, as in the
    checkpoint: columns are ``[q, gate, k, v]``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool,
        qk_norm: bool,
        gate_attention: str,
        norm_layer: tp.Callable[[int], nn.Module],
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.gate_dim = {"none": 0, "headwise": num_heads, "elementwise": dim}[
            gate_attention
        ]
        self.qkv = nn.Linear(dim, 3 * dim + self.gate_dim, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q, gate, k, v = self.qkv(x).split([C, self.gate_dim, C, C], dim=-1)
        q, k, v = (t.reshape(B, N, self.num_heads, self.head_dim) for t in (q, k, v))
        q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask
        ).transpose(1, 2)
        if self.gate_dim:
            out = out * torch.sigmoid(gate.reshape(B, N, self.num_heads, -1))
        return self.proj(out.reshape(B, N, C))


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(
        self,
        config: OmniFmri,
        drop_path: float,
        norm_layer: tp.Callable[[int], nn.Module],
    ) -> None:
        super().__init__()
        dim = config.embed_dim
        self.norm1 = norm_layer(dim)
        self.attn = _Attention(
            dim,
            config.num_heads,
            config.qkv_bias,
            config.qk_norm,
            config.gate_attention,
            norm_layer,
        )
        self.norm2 = norm_layer(dim)
        self.mlp = _Mlp(dim, int(dim * config.mlp_ratio))
        self.drop_path = StochasticDepth(drop_path, "row")

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), attn_mask))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class _PatchEmbed(nn.Module):
    """Linear embedding of ``(n, n_frames, p, p, p)`` patches to ``(n, dim)``."""

    def __init__(self, n_frames: int, patch_size: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv3d(n_frames, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.proj(patches).flatten(1)


def _fit_axis(x: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    """Crop or zero-pad *x* along *dim* to *size*, centred (extra voxel last)."""
    diff = size - x.shape[dim]
    if diff < 0:
        return x.narrow(dim, -diff // 2, size)
    if diff > 0:
        pad = [0, 0] * (x.ndim - 1 - dim) + [diff // 2, diff - diff // 2]
        return F.pad(x, pad)
    return x


def _patchify(x: torch.Tensor, size: int) -> torch.Tensor:
    """``(B, C, D, H, W)`` -> ``(B, D/s, H/s, W/s, C, s, s, s)`` patch grid."""
    B, C, D, H, W = x.shape
    x = x.reshape(B, C, D // size, size, H // size, size, W // size, size)
    return x.permute(0, 2, 4, 6, 1, 3, 5, 7)


class OmniFmriModel(nn.Module):
    """Omni-fMRI encoder: dynamic multi-scale 3-D patching + ViT.

    ``forward`` maps ``(B, X, Y, Z, T)`` volumes to ``(B, embed_dim)`` pooled
    features, or to ``(B, n_outputs)`` when built with a linear head.
    ``forward_tokens`` exposes the final-layer tokens for feature extraction.
    """

    def __init__(self, config: OmniFmri, n_outputs: int | None = None) -> None:
        super().__init__()
        self.config = config
        dim, p = config.embed_dim, config.patch_size
        grid = config.img_size // p
        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.patch_embed = _PatchEmbed(config.n_frames, p, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + grid**3, dim))
        # Merges the 2x2x2 fine embeddings inside a coarse patch (once per level).
        self.patch_attn = nn.Conv3d(dim, dim, kernel_size=2, stride=2)
        self.zero_conv = nn.Linear(dim, dim)
        rates = torch.linspace(0, config.drop_path_rate, config.depth).tolist()
        self.blocks = nn.ModuleList(_Block(config, r, norm_layer) for r in rates)
        self.norm = norm_layer(dim)
        self.head = nn.Linear(dim, n_outputs) if n_outputs is not None else None
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        # Coarse patches start as their downsampled embedding (ControlNet-style).
        nn.init.zeros_(self.zero_conv.weight)
        nn.init.zeros_(self.zero_conv.bias)

    def load_pretrained(self, path: str | Path) -> None:
        """Load the encoder of an original Omni-fMRI checkpoint."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        encoder: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            key = key.removeprefix("module.")
            if not key.startswith("encoder."):
                continue
            key = key.removeprefix("encoder.")
            for old, new in _CHECKPOINT_RENAMES.items():
                if key.startswith(old):
                    key = None if new is None else new + key.removeprefix(old)  # type: ignore[assignment]
                    break
            if key is not None:
                encoder[key] = value
        if self.head is not None:
            encoder |= {f"head.{k}": v for k, v in self.head.state_dict().items()}
        self.load_state_dict(encoder, strict=True)
        logger.info("Loaded Omni-fMRI encoder weights from %s", path)

    def _to_model_input(self, fmri: torch.Tensor) -> torch.Tensor:
        """``(B, X, Y, Z, T)`` -> ``(B, n_frames, S, S, S)`` normalized volumes."""
        if fmri.ndim != 5:
            raise ValueError(
                "Omni-fMRI needs volumetric fMRI (B, X, Y, Z, T), e.g. from "
                f"FmriExtractor(projection=None); got shape {tuple(fmri.shape)}"
            )
        x = fmri.float().permute(0, 4, 1, 2, 3)
        for dim in (2, 3, 4):
            x = _fit_axis(x, dim, self.config.img_size)
        x = x[:, : self.config.n_frames]
        x = _fit_axis(x, 1, self.config.n_frames) if x.shape[1] < self.config.n_frames else x
        if not self.config.normalize:
            return x
        nonzero = x != 0
        count = nonzero.sum(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1)
        mean = x.sum(dim=(1, 2, 3, 4), keepdim=True) / count
        var = ((x - mean) ** 2 * nonzero).sum(dim=(1, 2, 3, 4), keepdim=True) / count
        return torch.where(nonzero, (x - mean) / (var.sqrt() + 1e-8), 0.0)

    def _select_patches(self, x: torch.Tensor) -> list[torch.Tensor]:
        """One ``(B, grid_s, grid_s, grid_s)`` boolean mask per scale.

        A coarse patch is kept where the local std (averaged over frames) is
        below its threshold; fine patches cover the rest.  Background patches
        are dropped at every scale.
        """
        cfg = self.config
        sizes = [cfg.patch_size * 2**s for s in range(cfg.num_scales)]
        foreground = [
            F.max_pool3d(x.abs(), s).amax(dim=1) > cfg.background_threshold for s in sizes
        ]
        masks = [foreground[0]]
        for size, fg, threshold in zip(sizes[1:], foreground[1:], cfg.thresholds):
            var = F.avg_pool3d(x**2, size) - F.avg_pool3d(x, size) ** 2
            std = (var.clamp(min=0).mean(dim=1) + 1e-6).sqrt()
            masks.append((std < threshold) & fg)
        # Each voxel goes to its coarsest selected patch.
        for s in range(cfg.num_scales - 1, 0, -1):
            for t in range(s):
                f = 2 ** (s - t)
                up = masks[s].repeat_interleave(f, 1).repeat_interleave(f, 2)
                masks[t] = masks[t] & ~up.repeat_interleave(f, 3)
        return masks

    def _embed(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed the selected patches.

        Returns ``tokens (B, 1 + N, dim)`` with CLS at index 0 and the patches
        of each sample packed after it, and ``valid (B, 1 + N)`` marking real
        tokens (the rest is padding up to the longest sample).
        """
        cfg = self.config
        B, dim, p = x.shape[0], cfg.embed_dim, cfg.patch_size
        grid = cfg.img_size // p
        pos_grid = self.pos_embed[:, 1:].reshape(1, grid, grid, grid, dim)
        per_sample: list[list[torch.Tensor]] = [[] for _ in range(B)]
        for s, mask in enumerate(self._select_patches(x)):
            batch_idx = mask.nonzero()[:, 0]
            if not len(batch_idx):
                continue
            scaled = x if s == 0 else F.interpolate(x, scale_factor=0.5**s, mode="trilinear")
            embed = self.patch_embed(_patchify(scaled, p)[mask])
            pos = pos_grid
            if s:
                pos = F.interpolate(
                    pos_grid.permute(0, 4, 1, 2, 3), size=mask.shape[1:], mode="trilinear"
                ).permute(0, 2, 3, 4, 1)
            embed = embed + pos.expand(B, -1, -1, -1, -1)[mask]
            if s:
                # Fine embeddings of the 2^s x 2^s x 2^s sub-patches, merged.
                f = 2**s
                full = _patchify(x, p * f)[mask]  # (n, C, p*f, p*f, p*f)
                sub = _patchify(full, p).reshape(-1, cfg.n_frames, p, p, p)
                fine = self.patch_embed(sub).reshape(-1, f, f, f, dim).permute(0, 4, 1, 2, 3)
                for _ in range(s):
                    fine = self.patch_attn(fine)
                embed = embed + self.zero_conv(fine.flatten(1))
            counts = torch.bincount(batch_idx, minlength=B).tolist()
            for b, chunk in enumerate(embed.split(counts)):
                per_sample[b].append(chunk)
        cls = (self.cls_token + self.pos_embed[:, :1]).reshape(1, dim)
        sequences = [torch.cat([cls, *chunks]) for chunks in per_sample]
        lengths = torch.tensor([len(seq) for seq in sequences], device=x.device)
        tokens = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        valid = torch.arange(tokens.shape[1], device=x.device) < lengths[:, None]
        return tokens, valid

    def forward_tokens(self, fmri: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Final-layer tokens ``(B, 1 + N, dim)`` (CLS first) and validity mask."""
        tokens, valid = self._embed(self._to_model_input(fmri))
        attn_mask = valid[:, None, None, :]
        for block in self.blocks:
            tokens = block(tokens, attn_mask)
        return self.norm(tokens), valid

    def forward(self, fmri: torch.Tensor) -> torch.Tensor:
        tokens, valid = self.forward_tokens(fmri)
        if self.config.pooling == "cls":
            pooled = tokens[:, 0]
        else:
            patches = valid[:, 1:, None]
            pooled = (tokens[:, 1:] * patches).sum(1) / patches.sum(1).clamp(min=1)
        return pooled if self.head is None else self.head(pooled)
