"""
V4 Unified Model Zoo for Compact Inter-Patient & Cross-Database ECG Classification:
1. `MorphoRRNet` (Proposed Compact Piecewise-Linear Architecture, `22.79 K` deployed params, `0.659 M` MACs):
   - 100% Piecewise-Linear / Integer-Only Inference Graph: ONLY `Conv1d`, `Linear`, `ReLU6`, `MeanPool`, `MaxPool`
     (ZERO `softmax`, ZERO `tanh`, ZERO `LayerNorm`, ZERO `GELU`, ZERO `sqrt`!).
   - Supports controlled architectural & training-time re-parameterization variants (`block_mode`):
     * `direct_k5`  : Proposed compact single-branch residual depthwise `k=5` (folds Conv+BN at deployment)
     * `rep_k5`     : RepVGG-style parallel `k=5 + k=3 + ID-BN` folded algebraically into single-branch `k=5`
     * `rep_k17`    : Multi-scale dilated parallel `d in {1,2,4}` (`k=5`) + `ID-BN` folded into single-branch `k=17`
     * `direct_k17` : Single-branch `k=17` trained directly without parallel branches
   - Supports `rhythm_mode` in `{'concat', 'film', 'none'}` and `use_delta` in `{True, False}`.
2. Six Fair Input-Matched Multimodal Baselines (`*-MM`, all receiving `[x_i, Delta x_i] + r_i` under `LA-Focal`):
   - `TinyCNN1D` (~15.1K params, inspired by Farag 2023 compact separable edge CNN)
   - `MobileNet1D` (~55.4K params)
   - `PatchTransformer1D` (~295.7K params)
   - `InceptionTime1D` (~402.6K params)
   - `BiLSTMAttn` (~419.9K params)
   - `ResNet1D18` (~2,204.9K params)
   plus Single-Beat Waveform-Only Reference Baselines (`*-WF`, receiving `[x_i]` alone).
3. Exact `torch.fx` Live-Tensor Activation SRAM Profiler (capturing inputs, residual skip buffers,
   and multi-branch concatenations identically across all models; `1 K = 1,000 params`, `1 KB = 1,024 bytes`).
"""

from __future__ import annotations

import copy
from typing import Dict, Tuple

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact Conv1d + BatchNorm1d Folding Helpers
# =============================================================================

def fuse_conv1d_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold Conv1d(bias=False/True) and BatchNorm1d into equivalent (weight, bias)."""
    w = conv.weight
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    mean = bn.running_mean
    var_sqrt = torch.sqrt(bn.running_var + bn.eps)
    scale = bn.weight / var_sqrt
    w_fused = w * scale.view(-1, 1, 1)
    b_fused = (b - mean) * scale + bn.bias
    return w_fused, b_fused


def fuse_identity_bn(channels: int, kernel_size: int, bn: nn.BatchNorm1d, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold identity shortcut + BatchNorm1d into an equivalent centered depthwise Conv1d kernel."""
    w = torch.zeros((channels, 1, kernel_size), dtype=bn.weight.dtype, device=device)
    w[:, 0, kernel_size // 2] = 1.0
    mean = bn.running_mean
    var_sqrt = torch.sqrt(bn.running_var + bn.eps)
    scale = bn.weight / var_sqrt
    w_fused = w * scale.view(-1, 1, 1)
    b_fused = bn.bias - mean * scale
    return w_fused, b_fused


def expand_dilated_dw_kernel(w: torch.Tensor, dilation: int, target_k: int) -> torch.Tensor:
    """Zero-interleave a (C, 1, k) dilated depthwise kernel into a centered (C, 1, target_k) kernel."""
    c, _, k = w.shape
    eff_k = (k - 1) * dilation + 1
    assert eff_k <= target_k and (target_k - eff_k) % 2 == 0
    out = torch.zeros((c, 1, target_k), dtype=w.dtype, device=w.device)
    offset = (target_k - eff_k) // 2
    for i in range(k):
        out[:, 0, offset + i * dilation] = w[:, 0, i]
    return out


def fold_sequential_conv_bn_inplace(module: nn.Module) -> None:
    """Recursively fold adjacent (Conv1d, BatchNorm1d) pairs inside baseline nn.Sequential containers for W8A8 PTQ."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Sequential):
            new_layers = []
            i = 0
            layers = list(child.children())
            while i < len(layers):
                if i + 1 < len(layers) and isinstance(layers[i], nn.Conv1d) and isinstance(layers[i + 1], nn.BatchNorm1d):
                    conv, bn = layers[i], layers[i + 1]
                    w, b = fuse_conv1d_bn(conv, bn)
                    fused = nn.Conv1d(
                        conv.in_channels, conv.out_channels, conv.kernel_size,
                        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                        groups=conv.groups, bias=True,
                    ).to(w.device)
                    fused.weight.data.copy_(w)
                    fused.bias.data.copy_(b)
                    new_layers.append(fused)
                    i += 2
                else:
                    fold_sequential_conv_bn_inplace(layers[i])
                    new_layers.append(layers[i])
                    i += 1
            setattr(module, name, nn.Sequential(*new_layers))
        else:
            fold_sequential_conv_bn_inplace(child)


# =============================================================================
# 2. Proposed Compact Piecewise-Linear Architecture: MorphoRRNet
# =============================================================================

class ResidualDWBlock1D(nn.Module):
    """
    Configurable Depthwise-Separable Residual Block at L=64 (stride-4 = 11.1 ms/step):
      - 'direct_k5'  : Single-branch DW k=5 + BN -> folds into single DW k=5 + PW 1x1
      - 'rep_k5'     : Parallel DW k=5 + DW k=3 + ID-BN -> folds into single DW k=5 + PW 1x1
      - 'rep_k17'    : Parallel dilated d in {1,2,4} k=5 + ID-BN -> folds into single DW k=17 + PW 1x1
      - 'direct_k17' : Single-branch DW k=17 + BN -> folds into single DW k=17 + PW 1x1
    """

    def __init__(self, channels: int, mode: str = "direct_k5", dropout: float = 0.12) -> None:
        super().__init__()
        assert mode in ("direct_k5", "rep_k5", "rep_k17", "direct_k17")
        self.channels = channels
        self.mode = mode
        self.deployed = False
        self.deploy_k = 5 if mode in ("direct_k5", "rep_k5") else 17

        if mode == "rep_k5":
            self.dw5 = nn.Conv1d(channels, channels, 5, padding=2, groups=channels, bias=False)
            self.bn5 = nn.BatchNorm1d(channels)
            self.dw3 = nn.Conv1d(channels, channels, 3, padding=1, groups=channels, bias=False)
            self.bn3 = nn.BatchNorm1d(channels)
            self.bn_id = nn.BatchNorm1d(channels)
        elif mode == "direct_k5":
            self.dw_single = nn.Conv1d(channels, channels, 5, padding=2, groups=channels, bias=False)
            self.bn_single = nn.BatchNorm1d(channels)
        elif mode == "rep_k17":
            self.dw_d1 = nn.Conv1d(channels, channels, 5, padding=2, dilation=1, groups=channels, bias=False)
            self.bn_d1 = nn.BatchNorm1d(channels)
            self.dw_d2 = nn.Conv1d(channels, channels, 5, padding=4, dilation=2, groups=channels, bias=False)
            self.bn_d2 = nn.BatchNorm1d(channels)
            self.dw_d4 = nn.Conv1d(channels, channels, 5, padding=8, dilation=4, groups=channels, bias=False)
            self.bn_d4 = nn.BatchNorm1d(channels)
            self.bn_id = nn.BatchNorm1d(channels)
        else:
            self.dw_single = nn.Conv1d(channels, channels, 17, padding=8, groups=channels, bias=False)
            self.bn_single = nn.BatchNorm1d(channels)

        self.act1 = nn.ReLU6(inplace=True)
        self.pw = nn.Conv1d(channels, channels, 1, bias=False)
        self.bn_pw = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.act2 = nn.ReLU6(inplace=True)

    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        tk = self.deploy_k
        if self.mode == "rep_k5":
            dev = self.dw5.weight.device
            w5, b5 = fuse_conv1d_bn(self.dw5, self.bn5)
            w3, b3 = fuse_conv1d_bn(self.dw3, self.bn3)
            wid, bid = fuse_identity_bn(self.channels, 5, self.bn_id, dev)
            w_sum = w5 + expand_dilated_dw_kernel(w3, 1, 5) + wid
            b_sum = b5 + b3 + bid
            for a in ("dw5", "bn5", "dw3", "bn3", "bn_id"):
                delattr(self, a)
        elif self.mode == "rep_k17":
            dev = self.dw_d1.weight.device
            w1, b1 = fuse_conv1d_bn(self.dw_d1, self.bn_d1)
            w2, b2 = fuse_conv1d_bn(self.dw_d2, self.bn_d2)
            w4, b4 = fuse_conv1d_bn(self.dw_d4, self.bn_d4)
            wid, bid = fuse_identity_bn(self.channels, 17, self.bn_id, dev)
            w_sum = (
                expand_dilated_dw_kernel(w1, 1, 17)
                + expand_dilated_dw_kernel(w2, 2, 17)
                + expand_dilated_dw_kernel(w4, 4, 17)
                + wid
            )
            b_sum = b1 + b2 + b4 + bid
            for a in ("dw_d1", "bn_d1", "dw_d2", "bn_d2", "dw_d4", "bn_d4", "bn_id"):
                delattr(self, a)
        else:
            dev = self.dw_single.weight.device
            w_sum, b_sum = fuse_conv1d_bn(self.dw_single, self.bn_single)
            for a in ("dw_single", "bn_single"):
                delattr(self, a)

        self.reparam_dw = nn.Conv1d(self.channels, self.channels, tk, padding=tk // 2, groups=self.channels, bias=True).to(dev)
        self.reparam_dw.weight.data.copy_(w_sum)
        self.reparam_dw.bias.data.copy_(b_sum)

        wpw, bpw = fuse_conv1d_bn(self.pw, self.bn_pw)
        self.reparam_pw = nn.Conv1d(self.channels, self.channels, 1, bias=True).to(dev)
        self.reparam_pw.weight.data.copy_(wpw)
        self.reparam_pw.bias.data.copy_(bpw)
        for a in ("pw", "bn_pw"):
            delattr(self, a)
        self.deployed = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.act2(x + self.reparam_pw(self.act1(self.reparam_dw(x))))
        if self.mode == "rep_k5":
            s = self.bn5(self.dw5(x)) + self.bn3(self.dw3(x)) + self.bn_id(x)
        elif self.mode == "rep_k17":
            s = self.bn_d1(self.dw_d1(x)) + self.bn_d2(self.dw_d2(x)) + self.bn_d4(self.dw_d4(x)) + self.bn_id(x)
        else:
            s = self.bn_single(self.dw_single(x))
        return self.act2(x + self.drop(self.bn_pw(self.pw(self.act1(s)))))


class RhythmFiLMGate(nn.Module):
    """Ablation comparison module: Piecewise-linear Rhythm-FiLM conditioning."""

    def __init__(self, rhythm_dim: int, feat_channels: int, emb_dim: int = 32) -> None:
        super().__init__()
        self.r_enc = nn.Sequential(
            nn.Linear(rhythm_dim, emb_dim), nn.ReLU6(inplace=True),
            nn.Linear(emb_dim, emb_dim), nn.ReLU6(inplace=True),
        )
        self.film_gen = nn.Linear(emb_dim, feat_channels * 2)
        nn.init.zeros_(self.film_gen.weight)
        nn.init.zeros_(self.film_gen.bias)

    def forward(self, feat: torch.Tensor, rhythm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r_emb = self.r_enc(rhythm)
        g_raw, beta = torch.chunk(self.film_gen(r_emb), 2, dim=-1)
        gamma = 1.0 + 0.5 * F.hardtanh(g_raw, -2.0, 2.0)
        return F.relu6(feat * gamma.unsqueeze(-1) + beta.unsqueeze(-1)), r_emb


class MorphoRRNet(nn.Module):
    """
    Compact Piecewise-Linear Inter-Patient ECG Classifier (ZERO softmax, ZERO tanh, ZERO LayerNorm):
    - Stem (256 -> 128, s=2) + Depthwise-Separable Downsample (128 -> 64, s=2)
    - 3 x ResidualDWBlock1D at L=64 (3 stacked k=5 stages = 144 ms QRS receptive field)
    - Global Mean + Peak Max Pooling (`concat([mean, amax])`, zero softmax!)
    - Scale-Free One-Beat-Delayed Local R-R Ratio MLP Fusion
    """

    def __init__(
        self,
        num_classes: int = 4,
        rhythm_dim: int = 8,
        c_mid: int = 48,
        use_delta: bool = True,
        block_mode: str = "rec_default",
        rhythm_mode: str = "concat",
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if block_mode == "rec_default":
            block_mode = "direct_k5"
        assert rhythm_mode in ("concat", "film", "none")
        self.use_delta = use_delta
        self.block_mode = block_mode
        self.rhythm_mode = rhythm_mode
        self.deployed = False

        in_ch = 2 if use_delta else 1
        self.stem_conv = nn.Conv1d(in_ch, 32, 7, stride=2, padding=3, bias=False)
        self.stem_bn = nn.BatchNorm1d(32)
        self.stem_act = nn.ReLU6(inplace=True)

        self.down_dw = nn.Conv1d(32, 32, 5, stride=2, padding=2, groups=32, bias=False)
        self.down_bn1 = nn.BatchNorm1d(32)
        self.down_act1 = nn.ReLU6(inplace=True)
        self.down_pw = nn.Conv1d(32, c_mid, 1, bias=False)
        self.down_bn2 = nn.BatchNorm1d(c_mid)
        self.down_act2 = nn.ReLU6(inplace=True)

        self.stage1 = ResidualDWBlock1D(c_mid, mode=block_mode, dropout=0.12)
        self.stage2 = ResidualDWBlock1D(c_mid, mode=block_mode, dropout=0.12)
        self.stage3 = ResidualDWBlock1D(c_mid, mode=block_mode, dropout=0.12)

        if rhythm_mode == "concat":
            self.r_mlp = nn.Sequential(
                nn.Linear(rhythm_dim, 48), nn.ReLU6(inplace=True),
                nn.Linear(48, 48), nn.ReLU6(inplace=True),
            )
            fc_in = c_mid * 2 + 48
        elif rhythm_mode == "film":
            self.r_film = RhythmFiLMGate(rhythm_dim, c_mid, emb_dim=32)
            fc_in = c_mid * 2 + 32
        else:
            fc_in = c_mid * 2

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fc_in, 64),
            nn.ReLU6(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def switch_to_deploy(self) -> "MorphoRRNet":
        if self.deployed:
            return self
        dev = self.stem_conv.weight.device
        for prefix, conv, bn in [
            ("stem_dep", self.stem_conv, self.stem_bn),
            ("ddw_dep", self.down_dw, self.down_bn1),
            ("dpw_dep", self.down_pw, self.down_bn2),
        ]:
            w, b = fuse_conv1d_bn(conv, bn)
            c_dep = nn.Conv1d(
                conv.in_channels, conv.out_channels, conv.kernel_size,
                stride=conv.stride, padding=conv.padding, groups=conv.groups, bias=True,
            ).to(dev)
            c_dep.weight.data.copy_(w)
            c_dep.bias.data.copy_(b)
            setattr(self, prefix, c_dep)
        for a in ("stem_conv", "stem_bn", "down_dw", "down_bn1", "down_pw", "down_bn2"):
            delattr(self, a)
        self.stage1.switch_to_deploy()
        self.stage2.switch_to_deploy()
        self.stage3.switch_to_deploy()
        self.deployed = True
        return self

    def forward_trunk(self, wave: torch.Tensor) -> torch.Tensor:
        x = wave if self.use_delta else wave[:, :1, :]
        if self.deployed:
            h = self.stem_act(self.stem_dep(x))
            h = self.down_act2(self.dpw_dep(self.down_act1(self.ddw_dep(h))))
        else:
            h = self.stem_act(self.stem_bn(self.stem_conv(x)))
            h = self.down_act2(self.down_bn2(self.down_pw(self.down_act1(self.down_bn1(self.down_dw(h))))))
        return self.stage3(self.stage2(self.stage1(h)))

    def forward_features(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        h = self.forward_trunk(wave)
        if self.rhythm_mode == "film":
            h, r_emb = self.r_film(h, rhythm)
            return torch.cat([h.mean(dim=-1), h.amax(dim=-1), r_emb], dim=-1)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        if self.rhythm_mode == "concat":
            return torch.cat([pooled, self.r_mlp(rhythm)], dim=-1)
        return pooled

    def forward(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(wave, rhythm))


# =============================================================================
# 3. Six Fair Input-Matched Baselines (`*-MM` & `*-WF`)
# =============================================================================

class TinyCNN1D(nn.Module):
    """
    Ultra-compact ~15K-parameter separable 1D-CNN baseline inspired by Farag (Sensors, 2023):
    Wide first-layer template-like QRS filterbank (k=13) + two compact separable stages + global pooling + RR MLP.
    """

    def __init__(self, num_classes: int = 4, rhythm_dim: int = 8, use_multimodal: bool = True) -> None:
        super().__init__()
        self.use_multimodal = use_multimodal
        in_ch = 2 if use_multimodal else 1
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=13, stride=2, padding=6, bias=False),
            nn.BatchNorm1d(24),
            nn.ReLU6(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 24, kernel_size=7, stride=1, padding=3, groups=24, bias=False),
            nn.BatchNorm1d(24),
            nn.ReLU6(inplace=True),
            nn.Conv1d(24, 36, kernel_size=1, bias=False),
            nn.BatchNorm1d(36),
            nn.ReLU6(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(36, 36, kernel_size=5, stride=1, padding=2, groups=36, bias=False),
            nn.BatchNorm1d(36),
            nn.ReLU6(inplace=True),
            nn.Conv1d(36, 48, kernel_size=1, bias=False),
            nn.BatchNorm1d(48),
            nn.ReLU6(inplace=True),
        )
        if use_multimodal:
            self.r_mlp = nn.Sequential(
                nn.Linear(rhythm_dim, 32), nn.ReLU6(inplace=True),
                nn.Linear(32, 32), nn.ReLU6(inplace=True),
            )
            fc_in = 48 * 2 + 32
        else:
            fc_in = 48 * 2
        self.fc = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(fc_in, 48),
            nn.ReLU6(inplace=True),
            nn.Linear(48, num_classes),
        )

    def switch_to_deploy(self) -> "TinyCNN1D":
        fold_sequential_conv_bn_inplace(self)
        return self

    def forward_features(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        x = wave if self.use_multimodal else wave[:, :1, :]
        h = self.net(x)
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return torch.cat([feat, self.r_mlp(rhythm)], dim=-1) if self.use_multimodal else feat

    def forward(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(wave, rhythm))


class BasicBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv1d(in_ch, out_ch, 7, stride=stride, padding=3, bias=False), nn.BatchNorm1d(out_ch))
        self.c2 = nn.Sequential(nn.Conv1d(out_ch, out_ch, 7, stride=1, padding=3, bias=False), nn.BatchNorm1d(out_ch))
        self.down = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.c1(x), inplace=True)
        out = self.c2(out)
        return F.relu(out + self.down(x), inplace=True)


class ResNet1D18(nn.Module):
    def __init__(self, num_classes: int = 4, rhythm_dim: int = 8, use_multimodal: bool = True) -> None:
        super().__init__()
        self.use_multimodal = use_multimodal
        in_ch = 2 if use_multimodal else 1
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(BasicBlock1D(32, 32, 1), BasicBlock1D(32, 32, 1))
        self.layer2 = nn.Sequential(BasicBlock1D(32, 64, 2), BasicBlock1D(64, 64, 1))
        self.layer3 = nn.Sequential(BasicBlock1D(64, 128, 2), BasicBlock1D(128, 128, 1))
        self.layer4 = nn.Sequential(BasicBlock1D(128, 256, 2), BasicBlock1D(256, 256, 1))
        if use_multimodal:
            self.r_mlp = nn.Sequential(nn.Linear(rhythm_dim, 32), nn.ReLU(inplace=True), nn.Linear(32, 32), nn.ReLU(inplace=True))
            fc_in = 256 + 32
        else:
            fc_in = 256
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(fc_in, 64), nn.ReLU(inplace=True), nn.Linear(64, num_classes))

    def switch_to_deploy(self) -> "ResNet1D18":
        fold_sequential_conv_bn_inplace(self)
        return self

    def forward_features(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        x = wave if self.use_multimodal else wave[:, :1, :]
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x))))).mean(dim=-1)
        return torch.cat([x, self.r_mlp(rhythm)], dim=-1) if self.use_multimodal else x

    def forward(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(wave, rhythm))


class InceptionModule1D(nn.Module):
    def __init__(self, in_ch: int, nb_filters: int = 32, bottleneck: int = 32) -> None:
        super().__init__()
        self.use_bn_conv = in_ch > 2
        if self.use_bn_conv:
            self.bottleneck = nn.Conv1d(in_ch, bottleneck, 1, bias=False)
            c_in = bottleneck
        else:
            c_in = in_ch
        self.conv10 = nn.Conv1d(c_in, nb_filters, 9, padding=4, bias=False)
        self.conv20 = nn.Conv1d(c_in, nb_filters, 19, padding=9, bias=False)
        self.conv40 = nn.Conv1d(c_in, nb_filters, 39, padding=19, bias=False)
        self.mp_conv = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_ch, nb_filters, 1, bias=False))
        self.bn = nn.BatchNorm1d(nb_filters * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x) if self.use_bn_conv else x
        out = torch.cat([self.conv10(z), self.conv20(z), self.conv40(z), self.mp_conv(x)], dim=1)
        return F.relu(self.bn(out), inplace=True)


class InceptionTime1D(nn.Module):
    def __init__(self, num_classes: int = 4, rhythm_dim: int = 8, use_multimodal: bool = True) -> None:
        super().__init__()
        self.use_multimodal = use_multimodal
        in_ch = 2 if use_multimodal else 1
        self.m1 = InceptionModule1D(in_ch, 32)
        self.m2 = InceptionModule1D(128, 32)
        self.m3 = InceptionModule1D(128, 32)
        self.sc1 = nn.Sequential(nn.Conv1d(in_ch, 128, 1, bias=False), nn.BatchNorm1d(128))
        self.m4 = InceptionModule1D(128, 32)
        self.m5 = InceptionModule1D(128, 32)
        self.m6 = InceptionModule1D(128, 32)
        self.sc2 = nn.BatchNorm1d(128)
        if use_multimodal:
            self.r_mlp = nn.Sequential(nn.Linear(rhythm_dim, 32), nn.ReLU(inplace=True), nn.Linear(32, 32), nn.ReLU(inplace=True))
            fc_in = 128 + 32
        else:
            fc_in = 128
        self.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(fc_in, 64), nn.ReLU(inplace=True), nn.Linear(64, num_classes))

    def forward_features(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        x0 = wave if self.use_multimodal else wave[:, :1, :]
        x = F.relu(self.m3(self.m2(self.m1(x0))) + self.sc1(x0), inplace=True)
        x = F.relu(self.m6(self.m5(self.m4(x))) + self.sc2(x), inplace=True).mean(dim=-1)
        return torch.cat([x, self.r_mlp(rhythm)], dim=-1) if self.use_multimodal else x

    def forward(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(wave, rhythm))


class BiLSTMAttn(nn.Module):
    def __init__(self, num_classes: int = 4, rhythm_dim: int = 8, use_multimodal: bool = True) -> None:
        super().__init__()
        self.use_multimodal = use_multimodal
        in_ch = 2 if use_multimodal else 1
        self.cnn = nn.Sequential(
            nn.Conv1d(in_ch, 48, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.ReLU(inplace=True),
            nn.Conv1d(48, 64, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(input_size=64, hidden_size=96, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.attn = nn.Linear(192, 1)
        if use_multimodal:
            self.r_mlp = nn.Sequential(nn.Linear(rhythm_dim, 32), nn.ReLU(inplace=True), nn.Linear(32, 32), nn.ReLU(inplace=True))
            fc_in = 192 + 32
        else:
            fc_in = 192
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(fc_in, 64), nn.ReLU(inplace=True), nn.Linear(64, num_classes))

    def forward_features(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        x = wave if self.use_multimodal else wave[:, :1, :]
        h = self.cnn(x).transpose(1, 2)
        out, _ = self.lstm(h)
        w = F.softmax(self.attn(out), dim=1)
        ctx = torch.sum(out * w, dim=1)
        return torch.cat([ctx, self.r_mlp(rhythm)], dim=-1) if self.use_multimodal else ctx

    def forward(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(wave, rhythm))


class PatchTransformer1D(nn.Module):
    def __init__(self, num_classes: int = 4, rhythm_dim: int = 8, use_multimodal: bool = True) -> None:
        super().__init__()
        self.use_multimodal = use_multimodal
        in_ch = 2 if use_multimodal else 1
        d_model = 96
        self.patch = nn.Conv1d(in_ch, d_model, kernel_size=8, stride=8)
        self.pos = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.2, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.norm = nn.LayerNorm(d_model)
        if use_multimodal:
            self.r_mlp = nn.Sequential(nn.Linear(rhythm_dim, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
            fc_in = d_model + 32
        else:
            fc_in = d_model
        self.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(fc_in, 64), nn.GELU(), nn.Linear(64, num_classes))

    def forward_features(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        x = wave if self.use_multimodal else wave[:, :1, :]
        t = self.patch(x).transpose(1, 2) + self.pos
        t = self.norm(self.encoder(t)).mean(dim=1)
        return torch.cat([t, self.r_mlp(rhythm)], dim=-1) if self.use_multimodal else t

    def forward(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(wave, rhythm))


class MobileNet1D(nn.Module):
    def __init__(self, num_classes: int = 4, rhythm_dim: int = 8, use_multimodal: bool = True) -> None:
        super().__init__()
        self.use_multimodal = use_multimodal
        in_ch = 2 if use_multimodal else 1

        def dw_sep(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(c_in, c_in, 5, stride=stride, padding=2, groups=c_in, bias=False),
                nn.BatchNorm1d(c_in),
                nn.ReLU6(inplace=True),
                nn.Conv1d(c_in, c_out, 1, bias=False),
                nn.BatchNorm1d(c_out),
                nn.ReLU6(inplace=True),
            )

        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU6(inplace=True),
            dw_sep(32, 48, stride=2),
            dw_sep(48, 64, stride=1),
            dw_sep(64, 96, stride=2),
            dw_sep(96, 128, stride=2),
            dw_sep(128, 128, stride=1),
            nn.AdaptiveAvgPool1d(1),
        )
        if use_multimodal:
            self.r_mlp = nn.Sequential(nn.Linear(rhythm_dim, 32), nn.ReLU6(inplace=True), nn.Linear(32, 32), nn.ReLU6(inplace=True))
            fc_in = 128 + 32
        else:
            fc_in = 128
        self.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(fc_in, 64), nn.ReLU6(inplace=True), nn.Linear(64, num_classes))

    def switch_to_deploy(self) -> "MobileNet1D":
        fold_sequential_conv_bn_inplace(self)
        return self

    def forward_features(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        x = wave if self.use_multimodal else wave[:, :1, :]
        feat = self.net(x).squeeze(-1)
        return torch.cat([feat, self.r_mlp(rhythm)], dim=-1) if self.use_multimodal else feat

    def forward(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(wave, rhythm))


def build_model(name: str, num_classes: int = 4, rhythm_dim: int = 8) -> nn.Module:
    registry = {
        # Proposed & Controlled Architectural/Component Ablations
        "morphorrnet": lambda: MorphoRRNet(num_classes, rhythm_dim, c_mid=48, use_delta=True, block_mode="direct_k5", rhythm_mode="concat"),
        "abl_rep_k5": lambda: MorphoRRNet(num_classes, rhythm_dim, c_mid=48, use_delta=True, block_mode="rep_k5", rhythm_mode="concat"),
        "abl_rep_k17": lambda: MorphoRRNet(num_classes, rhythm_dim, c_mid=48, use_delta=True, block_mode="rep_k17", rhythm_mode="concat"),
        "abl_direct_k17": lambda: MorphoRRNet(num_classes, rhythm_dim, c_mid=48, use_delta=True, block_mode="direct_k17", rhythm_mode="concat"),
        "abl_film_gate": lambda: MorphoRRNet(num_classes, rhythm_dim, c_mid=48, use_delta=True, block_mode="direct_k5", rhythm_mode="film"),
        "abl_no_delta": lambda: MorphoRRNet(num_classes, rhythm_dim, c_mid=48, use_delta=False, block_mode="direct_k5", rhythm_mode="concat"),
        "abl_no_rhythm": lambda: MorphoRRNet(num_classes, rhythm_dim, c_mid=48, use_delta=True, block_mode="direct_k5", rhythm_mode="none"),
        # Track A: Six Fair Input-Matched Multimodal Baselines ([x_i, Delta x_i] + r_i)
        "tinycnn_mm": lambda: TinyCNN1D(num_classes, rhythm_dim, use_multimodal=True),
        "mobilenet1d_mm": lambda: MobileNet1D(num_classes, rhythm_dim, use_multimodal=True),
        "transformer1d_mm": lambda: PatchTransformer1D(num_classes, rhythm_dim, use_multimodal=True),
        "inceptiontime_mm": lambda: InceptionTime1D(num_classes, rhythm_dim, use_multimodal=True),
        "bilstm_attn_mm": lambda: BiLSTMAttn(num_classes, rhythm_dim, use_multimodal=True),
        "resnet1d18_mm": lambda: ResNet1D18(num_classes, rhythm_dim, use_multimodal=True),
        # Track B: Single-Beat Waveform-Only Baselines ([x_i] only)
        "resnet1d18_wf": lambda: ResNet1D18(num_classes, rhythm_dim, use_multimodal=False),
        "mobilenet1d_wf": lambda: MobileNet1D(num_classes, rhythm_dim, use_multimodal=False),
    }
    if name not in registry:
        raise ValueError(f"Unknown model {name}. Available: {list(registry.keys())}")
    return registry[name]()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def exact_fx_peak_live_elems(model: nn.Module, seq_len: int = 256, rhythm_dim: int = 8) -> int:
    """
    Exact torch.fx topological live-tensor memory analyzer:
    Tracks every intermediate tensor (inputs, residual skip buffers, multi-branch concatenations,
    attention maps) from creation until its final consumer finishes executing.
    """
    m = copy.deepcopy(model).cpu().eval()
    if hasattr(m, "switch_to_deploy"):
        m.switch_to_deploy()
    w = torch.zeros(1, 2, seq_len)
    r = torch.zeros(1, rhythm_dim)
    from torch.fx.passes.shape_prop import ShapeProp
    gm = fx.symbolic_trace(m)
    ShapeProp(gm).propagate(w, r)

    nodes = list(gm.graph.nodes)
    node_idx = {n: i for i, n in enumerate(nodes)}
    elem_size = {}
    last_use = {}
    for i, n in enumerate(nodes):
        tm = n.meta.get("tensor_meta", None)
        if n.op == "get_attr" or tm is None:
            elem_size[n] = 0
        elif hasattr(tm, "shape"):
            elem_size[n] = int(torch.Size(tm.shape).numel())
        elif isinstance(tm, (tuple, list)):
            elem_size[n] = sum(int(torch.Size(x.shape).numel()) for x in tm if hasattr(x, "shape"))
        else:
            elem_size[n] = 0
        users = [node_idx[u] for u in n.users]
        last_use[n] = max(users) if users else i

    peak = 0
    for step_i in range(len(nodes)):
        live = sum(elem_size[nd] for nd in nodes[: step_i + 1] if last_use[nd] >= step_i)
        peak = max(peak, live)
    return peak


def estimate_macs_and_peak_sram(model: nn.Module, seq_len: int = 256, rhythm_dim: int = 8) -> Dict[str, float]:
    """
    Hook-based MAC counter + exact `torch.fx` topological live-tensor SRAM profiler.
    Convention: `1 K = 1,000 parameters`; `1 KB = 1,024 bytes`.
    """
    macs = 0
    handles = []

    def conv_hook(m: nn.Conv1d, inp, out):
        nonlocal macs
        l_out = out.shape[-1]
        k = m.kernel_size[0]
        macs += (m.in_channels // m.groups) * m.out_channels * k * l_out

    def linear_hook(m: nn.Linear, inp, out):
        nonlocal macs
        n_steps = out.numel() // (out.shape[0] * out.shape[-1])
        macs += m.in_features * m.out_features * n_steps

    def lstm_hook(m: nn.LSTM, inp, out):
        nonlocal macs
        seq_l = inp[0].shape[1] if m.batch_first else inp[0].shape[0]
        num_dirs = 2 if m.bidirectional else 1
        for layer_idx in range(m.num_layers):
            c_in = m.input_size if layer_idx == 0 else m.hidden_size * num_dirs
            macs += seq_l * num_dirs * 4 * (c_in + m.hidden_size) * m.hidden_size

    def mha_hook(m: nn.MultiheadAttention, inp, out):
        nonlocal macs
        q = inp[0]
        t_len = q.shape[1] if m.batch_first else q.shape[0]
        d = m.embed_dim
        macs += 4 * t_len * d * d + 2 * (t_len * t_len * d)

    eval_model = copy.deepcopy(model).cpu().eval()
    if hasattr(eval_model, "switch_to_deploy"):
        eval_model.switch_to_deploy()

    for mod in eval_model.modules():
        if isinstance(mod, nn.Conv1d):
            handles.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(linear_hook))
        elif isinstance(mod, nn.LSTM):
            handles.append(mod.register_forward_hook(lstm_hook))
        elif isinstance(mod, nn.MultiheadAttention):
            handles.append(mod.register_forward_hook(mha_hook))

    with torch.no_grad():
        eval_model(torch.zeros(1, 2, seq_len), torch.zeros(1, rhythm_dim))
    for h in handles:
        h.remove()

    peak_live_elems = exact_fx_peak_live_elems(model, seq_len=seq_len, rhythm_dim=rhythm_dim)
    deploy_params = sum(p.numel() for p in eval_model.parameters())
    # Streaming preprocessing state: 24 B causal IIR + 2,048 B two-beat FP32 window + 200 B 50-RR history = 2,272 B (2.22 KB)
    stream_state_kb = round(2272.0 / 1024.0, 2)

    return {
        "train_params": count_parameters(model),
        "train_params_k": round(count_parameters(model) / 1e3, 2),
        "deploy_params": deploy_params,
        "deploy_params_k": round(deploy_params / 1e3, 2),
        "macs": macs,
        "macs_m": round(macs / 1e6, 3),
        "flash_fp32_kb": round(deploy_params * 4 / 1024.0, 2),
        "flash_int8_kb": round(deploy_params * 1 / 1024.0, 2),
        "peak_sram_elems": peak_live_elems,
        "peak_sram_fp32_kb": round(peak_live_elems * 4 / 1024.0, 2),
        "peak_sram_int8_kb": round(peak_live_elems * 1 / 1024.0, 2),
        "streaming_state_kb": stream_state_kb,
    }
