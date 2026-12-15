"""
GPU-Vectorized Training, Single-Margin Logit-Adjusted Focal Loss, and Evaluation Engine
for Inter-Patient ECG Arrhythmia Classification.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def gpu_batch_augment(w: torch.Tensor, r: torch.Tensor, t_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized physiological waveform augmentation on GPU batch w: (B, 2, L), r: (B, 8).
    """
    B, C, L = w.shape
    device = w.device

    scale = torch.empty((B, 1, 1), device=device).uniform_(0.88, 1.12)
    w_aug = w * scale

    shifts = torch.randint(-4, 5, (B, 1, 1), device=device)
    base_idx = torch.arange(L, device=device).view(1, 1, L)
    gather_idx = (base_idx - shifts).clamp(0, L - 1).expand(B, C, L)
    w_aug = torch.gather(w_aug, dim=-1, index=gather_idx)

    phase = torch.empty((B, 1, 1), device=device).uniform_(0.0, 2.0 * math.pi)
    amp = torch.empty((B, 1, 1), device=device).uniform_(0.0, 0.06)
    wander = amp * torch.sin(2.0 * math.pi * t_grid + phase)
    noise = torch.randn_like(w_aug) * 0.02
    w_aug = w_aug + wander + noise

    r_aug = r + torch.randn_like(r) * 0.015
    return w_aug, r_aug


class LogitAdjustedFocalLoss(nn.Module):
    """
    Prior-Calibrated Logit-Adjusted Focal Loss (Menon et al., ICLR 2021 + Lin et al., TPAMI 2020).
    Calibrated strictly on DS1_val (tau = 0.25, gamma = 1.5) to enlarge minority-class margins
    without double-weighting false positives.
    """

    def __init__(self, class_counts: np.ndarray, tau: float = 0.25, gamma: float = 1.5) -> None:
        super().__init__()
        priors = class_counts.astype(np.float64) / np.sum(class_counts)
        logit_adj = tau * np.log(np.clip(priors, 1e-8, 1.0))
        self.register_buffer("logit_adj", torch.tensor(logit_adj, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adj_logits = logits + self.logit_adj.unsqueeze(0)
        ce = F.cross_entropy(adj_logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return torch.mean(((1.0 - pt) ** self.gamma) * ce)


@torch.no_grad()
def evaluate_gpu_tensors(
    model: nn.Module,
    w_gpu: torch.Tensor,
    r_gpu: torch.Tensor,
    y_np: np.ndarray,
    batch_size: int = 2048,
    num_classes: int = 4,
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    n = w_gpu.size(0)
    probs_list = []
    for i in range(0, n, batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(w_gpu[i : i + batch_size], r_gpu[i : i + batch_size]).float()
        probs_list.append(F.softmax(logits, dim=-1))
    probs_t = torch.cat(probs_list, dim=0)
    preds_np = torch.argmax(probs_t, dim=-1).cpu().numpy()
    probs_np = probs_t.cpu().numpy()
    metrics = compute_metrics_dict(y_np, preds_np, probs_np, num_classes=num_classes)
    return metrics, y_np, preds_np, probs_np


def compute_metrics_dict(
    targets: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    num_classes: int = 4,
) -> Dict:
    acc = float(accuracy_score(targets, preds))
    bal_acc = float(balanced_accuracy_score(targets, preds))
    prec, rec, f1, sup = precision_recall_fscore_support(
        targets, preds, labels=list(range(num_classes)), zero_division=0
    )
    macro_f1 = float(np.mean(f1))
    macro_3class_f1 = float(np.mean(f1[:3]))
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0))

    cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))
    total = np.sum(cm)
    per_class = {}
    class_names = ["N", "SVEB", "VEB", "F"][:num_classes]
    for i, cname in enumerate(class_names):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = total - tp - fn - fp
        spec = float(tn / max(tn + fp, 1))
        per_class[cname] = {
            "Se": float(rec[i]),
            "PPV": float(prec[i]),
            "Sp": spec,
            "F1": float(f1[i]),
            "Support": int(sup[i]),
        }

    try:
        present = [c for c in range(num_classes) if np.sum(targets == c) > 0]
        if len(present) == num_classes:
            macro_auc = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro"))
        else:
            aucs = [roc_auc_score((targets == c).astype(np.int32), probs[:, c]) for c in present]
            macro_auc = float(np.mean(aucs))
    except Exception:
        macro_auc = 0.0

    return {
        "Acc": acc,
        "BalAcc": bal_acc,
        "MacroF1": macro_f1,
        "MacroF1_NSV": macro_3class_f1,
        "WeightedF1": weighted_f1,
        "MacroAUC": macro_auc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def train_single_run(
    model: nn.Module,
    gpu_cache: Dict[str, Dict],
    r_mean: np.ndarray,
    r_std: np.ndarray,
    device: torch.device,
    seed: int = 42,
    epochs: int = 28,
    batch_size: int = 512,
    lr: float = 2.0e-3,
    weight_decay: float = 1e-3,
    loss_type: str = "lafocal",
    save_ckpt_path: Path | None = None,
) -> Dict:
    seed_everything(seed)

    tr_w, tr_r, tr_y = gpu_cache["train"]["w"], gpu_cache["train"]["r"], gpu_cache["train"]["y"]
    va_w, va_r, va_y_np = gpu_cache["val"]["w"], gpu_cache["val"]["r"], gpu_cache["val"]["y_np"]
    te_w, te_r, te_y_np = gpu_cache["ds2"]["w"], gpu_cache["ds2"]["r"], gpu_cache["ds2"]["y_np"]
    sv_w, sv_r, sv_y_np = gpu_cache["svdb"]["w"], gpu_cache["svdb"]["r"], gpu_cache["svdb"]["y_np"]

    model = model.to(device)
    cls_counts = gpu_cache["train"]["cls_counts"]
    if loss_type == "lafocal":
        criterion = LogitAdjustedFocalLoss(cls_counts, tau=0.25, gamma=1.5).to(device)
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss().to(device)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    n_train = tr_w.size(0)
    t_grid = torch.linspace(0.0, 1.0, tr_w.size(-1), device=device).view(1, 1, -1)

    best_val_score = -1.0
    best_state = None
    best_epoch = 0
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        ep_loss = 0.0
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            wb, rb = gpu_batch_augment(tr_w[idx], tr_r[idx], t_grid)
            yb = tr_y[idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(wb, rb)
                loss = criterion(logits.float(), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            ep_loss += float(loss.item()) * idx.numel()

        scheduler.step()
        val_metrics, _, _, _ = evaluate_gpu_tensors(model, va_w, va_r, va_y_np, batch_size=2048)
        val_sel_score = 0.5 * val_metrics["MacroF1"] + 0.5 * val_metrics["MacroF1_NSV"]
        history.append(
            {
                "epoch": ep,
                "train_loss": round(ep_loss / n_train, 5),
                "val_MacroF1": round(val_metrics["MacroF1"], 5),
                "val_MacroF1_NSV": round(val_metrics["MacroF1_NSV"], 5),
                "val_Acc": round(val_metrics["Acc"], 5),
            }
        )
        if val_sel_score > best_val_score:
            best_val_score = val_sel_score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time_s = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "r_mean": r_mean,
                "r_std": r_std,
                "best_epoch": best_epoch,
                "seed": seed,
            },
            save_ckpt_path,
        )

    ds2_metrics, ds2_y, ds2_pred, ds2_prob = evaluate_gpu_tensors(model, te_w, te_r, te_y_np, batch_size=2048)
    svdb_metrics, svdb_y, svdb_pred, svdb_prob = evaluate_gpu_tensors(model, sv_w, sv_r, sv_y_np, batch_size=2048)

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "train_time_sec": round(train_time_s, 2),
        "val_best_score": round(best_val_score, 5),
        "ds2": ds2_metrics,
        "svdb": svdb_metrics,
        "history": history,
        "ds2_arrays": (ds2_y, ds2_pred, ds2_prob),
        "svdb_arrays": (svdb_y, svdb_pred, svdb_prob),
    }
