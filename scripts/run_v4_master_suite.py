"""
Master V4 Peer-Review-Complete Experiment Suite (`scripts/run_v4_master_suite.py`):
1. Strictly causal forward-only Butterworth IIR filtering (`sosfilt`, 24-byte state) across all datasets.
2. Expanded 5-point per-architecture learning-rate grid tuning on `DS1_val`:
   `LR_CANDIDATES = [5e-4, 1e-3, 2e-3, 4e-3, 8e-3]` (eliminating upper-boundary saturation).
3. 16 Configurations x 5 Seeds (`[42, 123, 1024, 2025, 2026]`) with checkpoint resume:
   - Proposed `MorphoRRNet` (22.79K deploy params, 0.659M MACs, 100% piecewise-linear, zero softmax)
   - Six input-matched multimodal baselines (`TinyCNN-MM` ~15K, `MobileNet1D-MM`, `PatchTransformer-1D-MM`,
     `InceptionTime-MM`, `CNN-BiLSTM-Attn-MM`, `ResNet1D-18-MM`) — ALL trained with identical `LA-Focal`!
   - Seven controlled architectural & component ablations (including `RepVGG k=5+k=3+ID`, `Rep Dilated k=17`,
     `Direct Single-Branch k=17`, `Rhythm-FiLM Gate`, `w/o Delta x_i`, `Standard CE`, `w/o Delayed RR`)
   - Two single-beat waveform-only reference baselines (`ResNet1D-18-WF`, `MobileNet1D-WF`).
4. Simulated Static W8A8 PTQ across ALL 5 convolutional families (`MorphoRRNet`, `TinyCNN-MM`,
   `MobileNet1D-MM`, `InceptionTime-MM`, `ResNet1D-18-MM`) across all 5 seeds.
5. Complete metrics on `SVDB` (78 recs), `DS2_std` (22 recs), `DS2_strict` (21 unseen subjects excl. 202),
   and `DS2_excl_232` (21 recs excl. 232), saving BOTH per-seed means AND pooled confusion-matrix Se/PPV/Sp.
6. 5-Seed Precision-Recall (AUPRC) curves & SVEB logit-threshold operating-point sweep on SVDB & DS2.
7. 5,000-iteration cluster paired bootstrap + Holm-Bonferroni + Strictly Causal NSTDB + Causal Pan-Tompkins.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
import torch
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aami_protocol import CLASS_NAMES, DS2_RECORDS
from src.models import build_model, estimate_macs_and_peak_sram
from src.quantization_and_nstdb import (
    extract_blind_detector_beats_and_align,
    inject_nstdb_noise,
    load_nstdb_noise_streams,
    quantize_model_w8a8,
)
from src.train_eval import compute_metrics_dict, evaluate_gpu_tensors, train_single_run

SEEDS = [42, 123, 1024, 2025, 2026]
LR_CANDIDATES = [5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2]

EXPERIMENTS = [
    # Track A: Fair Input-Matched Multimodal Models (ALL receive [x_i, Delta x_i] + r_i & LA-Focal)
    ("morphorrnet", "morphorrnet", "lafocal", "MorphoRRNet (Ours)", "main_mm"),
    ("tinycnn_mm", "tinycnn_mm", "lafocal", "TinyCNN-MM (Farag-Style)", "main_mm"),
    ("mobilenet1d_mm", "mobilenet1d_mm", "lafocal", "MobileNet1D-MM", "main_mm"),
    ("transformer1d_mm", "transformer1d_mm", "lafocal", "PatchTransformer-1D-MM", "main_mm"),
    ("bilstm_attn_mm", "bilstm_attn_mm", "lafocal", "CNN-BiLSTM-Attn-MM", "main_mm"),
    ("inceptiontime_mm", "inceptiontime_mm", "lafocal", "InceptionTime-MM", "main_mm"),
    ("resnet1d18_mm", "resnet1d18_mm", "lafocal", "ResNet1D-18-MM", "main_mm"),
    # Controlled Architectural & Component Ablations of MorphoRRNet
    ("abl_rep_k5", "abl_rep_k5", "lafocal", "Multi-Branch Re-Param (k=5+k=3+ID -> k=5)", "ablation"),
    ("abl_rep_k17", "abl_rep_k17", "lafocal", "Multi-Scale Dilated Re-Param (d=1,2,4 -> k=17)", "ablation"),
    ("abl_direct_k17", "abl_direct_k17", "lafocal", "Direct Single-Branch Wide Kernel (k=17)", "ablation"),
    ("abl_film_gate", "abl_film_gate", "lafocal", "Rhythm-FiLM Channel Gating (vs. Late Concat)", "ablation"),
    ("abl_no_delta", "abl_no_delta", "lafocal", "w/o Inter-Beat Difference (1-ch x_i Only)", "ablation"),
    ("abl_ce_loss", "morphorrnet", "ce", "w/o LA-Focal Loss (Standard Unweighted CE)", "ablation"),
    ("abl_no_rhythm", "abl_no_rhythm", "lafocal", "w/o Delayed R-R Ratios (Waveform Only)", "ablation"),
    # Track B: Single-Beat Waveform-Only Reference Baselines ([x_i] only)
    ("resnet1d18_wf", "resnet1d18_wf", "lafocal", "ResNet1D-18-WF (Waveform Only)", "ref_wf"),
    ("mobilenet1d_wf", "mobilenet1d_wf", "lafocal", "MobileNet1D-WF (Waveform Only)", "ref_wf"),
]


def load_split(proc_dir: Path, name: str) -> Dict[str, np.ndarray]:
    z = np.load(proc_dir / f"{name}.npz", allow_pickle=True)
    return {
        "wave": z["wave"].astype(np.float32),
        "rhythm": z["rhythm"].astype(np.float32),
        "label": z["label"].astype(np.int64),
        "record_id": z["record_id"],
    }


def profile_hardware_metrics(model_key: str, gpu_device: torch.device) -> Dict:
    base_model = build_model(model_key).eval()
    mem = estimate_macs_and_peak_sram(base_model)

    dep_gpu = copy.deepcopy(base_model).eval()
    if hasattr(dep_gpu, "switch_to_deploy"):
        dep_gpu.switch_to_deploy()
    dep_gpu = dep_gpu.to(gpu_device)

    w_b256 = torch.randn(256, 2, 256, device=gpu_device)
    r_b256 = torch.randn(256, 8, device=gpu_device)
    with torch.no_grad():
        for _ in range(20):
            _ = dep_gpu(w_b256, r_b256)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = dep_gpu(w_b256, r_b256)
        torch.cuda.synchronize()
        gpu_bps = (100 * 256) / (time.perf_counter() - t0)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    dep_cpu = copy.deepcopy(base_model).cpu().eval()
    if hasattr(dep_cpu, "switch_to_deploy"):
        dep_cpu.switch_to_deploy()
    w_cpu = torch.randn(1, 2, 256)
    r_cpu = torch.randn(1, 8)
    with torch.no_grad():
        for _ in range(40):
            _ = dep_cpu(w_cpu, r_cpu)
        t0 = time.perf_counter()
        for _ in range(400):
            _ = dep_cpu(w_cpu, r_cpu)
        cpu_ms = (time.perf_counter() - t0) / 400.0 * 1000.0
    torch.set_num_threads(prev_threads)

    mem["cpu_1thread_ms"] = round(cpu_ms, 3)
    mem["gpu_beats_per_sec"] = round(gpu_bps, 1)
    return mem


def summarize_seeds(seed_runs: List[Dict], split_key: str) -> Dict:
    keys = ["Acc", "BalAcc", "MacroF1", "MacroF1_NSV", "WeightedF1", "MacroAUC"]
    out = {}
    for k in keys:
        vals = [r[split_key][k] * 100.0 for r in seed_runs]
        out[k] = {
            "mean": round(float(np.mean(vals)), 2),
            "std": round(float(np.std(vals, ddof=1)), 2),
            "raw": [round(float(v), 4) for v in vals],
        }
    per_cls = {}
    for cname in CLASS_NAMES:
        per_cls[cname] = {}
        for mk in ["Se", "PPV", "Sp", "F1"]:
            vals = [r[split_key]["per_class"][cname][mk] * 100.0 for r in seed_runs]
            per_cls[cname][mk] = {
                "mean": round(float(np.mean(vals)), 2),
                "std": round(float(np.std(vals, ddof=1)), 2),
                "raw": [round(float(v), 4) for v in vals],
            }
    out["per_class"] = per_cls
    cms = np.array([r[split_key]["confusion_matrix"] for r in seed_runs], dtype=np.float64)
    mean_cm = np.mean(cms, axis=0)
    out["mean_confusion_matrix"] = np.round(mean_cm, 1).tolist()

    # Exact pooled confusion-matrix Se, PPV, Sp, F1 (matching Fig. 3 beat counts identically!)
    pooled_cls = {}
    tot = float(np.sum(mean_cm))
    for i, cname in enumerate(CLASS_NAMES):
        tp = float(mean_cm[i, i])
        fn = float(np.sum(mean_cm[i, :]) - tp)
        fp = float(np.sum(mean_cm[:, i]) - tp)
        tn = tot - tp - fn - fp
        se = tp / max(tp + fn, 1e-8) * 100.0
        ppv = tp / max(tp + fp, 1e-8) * 100.0
        sp = tn / max(tn + fp, 1e-8) * 100.0
        f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1e-8) * 100.0
        pooled_cls[cname] = {"Se": round(se, 2), "PPV": round(ppv, 2), "Sp": round(sp, 2), "F1": round(f1, 2)}
    out["pooled_cm_per_class"] = pooled_cls
    return out


def cluster_paired_bootstrap(
    y_true: np.ndarray,
    rec_ids: np.ndarray,
    preds_ours_seeds: List[np.ndarray],
    preds_base_seeds: List[np.ndarray],
    metric_mode: str = "MacroF1_NSV",
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, float]:
    unique_recs = np.unique(rec_ids)
    rec_to_idx = [np.flatnonzero(rec_ids == r) for r in unique_recs]
    n_recs = len(unique_recs)
    n_seeds = len(preds_ours_seeds)

    cm_ours = np.zeros((n_recs, n_seeds, 4, 4), dtype=np.int64)
    cm_base = np.zeros((n_recs, n_seeds, 4, 4), dtype=np.int64)
    for r_i, idxs in enumerate(rec_to_idx):
        yt = y_true[idxs]
        for s_i in range(n_seeds):
            np.add.at(cm_ours[r_i, s_i], (yt, preds_ours_seeds[s_i][idxs]), 1)
            np.add.at(cm_base[r_i, s_i], (yt, preds_base_seeds[s_i][idxs]), 1)

    def f1_from_cm_batch(cm_b: np.ndarray) -> np.ndarray:
        tp = np.diagonal(cm_b, axis1=-2, axis2=-1).astype(np.float64)
        fp = cm_b.sum(axis=-2) - tp
        fn = cm_b.sum(axis=-1) - tp
        f1_c = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1e-8) * 100.0
        if metric_mode == "MacroF1_NSV":
            return f1_c[:, :, :3].mean(axis=(1, 2))
        return f1_c.mean(axis=(1, 2))

    rng = np.random.default_rng(seed)
    boot_choices = rng.integers(0, n_recs, size=(n_boot, n_recs))
    diffs = np.empty((n_boot,), dtype=np.float64)
    ours_vals = np.empty((n_boot,), dtype=np.float64)

    for start in range(0, n_boot, 500):
        ch = boot_choices[start : start + 500]
        vo = f1_from_cm_batch(cm_ours[ch].sum(axis=1))
        vb = f1_from_cm_batch(cm_base[ch].sum(axis=1))
        ours_vals[start : start + 500] = vo
        diffs[start : start + 500] = vo - vb

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    ours_ci = np.percentile(ours_vals, [2.5, 97.5])
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge) + 1.0 / n_boot)
    return {
        "boot_mean_diff": round(float(np.mean(diffs)), 2),
        "ci95_low": round(float(ci_lo), 2),
        "ci95_high": round(float(ci_hi), 2),
        "ours_ci95": [round(float(ours_ci[0]), 2), round(float(ours_ci[1]), 2)],
        "p_boot_raw": round(p_two, 6),
    }


def holm_bonferroni(p_dict: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        running_max = max(running_max, min(1.0, p * (m - idx)))
        adj[k] = round(running_max, 6)
    return adj


def compute_pr_and_operating_points(
    y_true: np.ndarray,
    probs_by_model: Dict[str, List[np.ndarray]],
    target_models: List[str],
) -> Dict:
    """Computes 5-seed mean Precision-Recall curves (AUPRC) & SVEB threshold operating points."""
    out = {"auprc": {}, "pr_curves_sveb": {}, "pr_curves_veb": {}, "sveb_operating_points_ours": []}
    recall_grid = np.linspace(0.02, 0.98, 49)

    for mkey in target_models:
        ap_s, ap_v = [], []
        interp_p_s, interp_p_v = [], []
        for pr in probs_by_model[mkey]:
            ys_bin = (y_true == 1).astype(np.int32)
            yv_bin = (y_true == 2).astype(np.int32)
            ap_s.append(float(average_precision_score(ys_bin, pr[:, 1])) * 100.0)
            ap_v.append(float(average_precision_score(yv_bin, pr[:, 2])) * 100.0)

            ps, rs, _ = precision_recall_curve(ys_bin, pr[:, 1])
            # precision_recall_curve returns decreasing recall; flip to increasing
            interp_p_s.append(np.interp(recall_grid, rs[::-1], ps[::-1]) * 100.0)
            pv, rv, _ = precision_recall_curve(yv_bin, pr[:, 2])
            interp_p_v.append(np.interp(recall_grid, rv[::-1], pv[::-1]) * 100.0)

        out["auprc"][mkey] = {
            "SVEB_AP_mean": round(float(np.mean(ap_s)), 2),
            "SVEB_AP_std": round(float(np.std(ap_s, ddof=1)), 2),
            "VEB_AP_mean": round(float(np.mean(ap_v)), 2),
            "VEB_AP_std": round(float(np.std(ap_v, ddof=1)), 2),
        }
        out["pr_curves_sveb"][mkey] = {
            "recall_grid": np.round(recall_grid * 100.0, 1).tolist(),
            "precision_mean": np.round(np.mean(interp_p_s, axis=0), 2).tolist(),
        }
        out["pr_curves_veb"][mkey] = {
            "recall_grid": np.round(recall_grid * 100.0, 1).tolist(),
            "precision_mean": np.round(np.mean(interp_p_v, axis=0), 2).tolist(),
        }

    # Explicit inference logit-margin shift delta_z_S on MorphoRRNet probabilities (post-hoc prior tuning)
    shifts = [-0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6]
    for dz in shifts:
        se_l, ppv_l, f1_l, nsv_l = [], [], [], []
        for pr in probs_by_model["morphorrnet"]:
            log_p = np.log(np.clip(pr, 1e-12, 1.0))
            log_p[:, 1] += dz
            yp = np.argmax(log_p, axis=-1)
            tp = float(np.sum((y_true == 1) & (yp == 1)))
            fp = float(np.sum((y_true != 1) & (yp == 1)))
            fn = float(np.sum((y_true == 1) & (yp != 1)))
            se_l.append(tp / max(tp + fn, 1e-8) * 100.0)
            ppv_l.append(tp / max(tp + fp, 1e-8) * 100.0)
            f1_l.append(2.0 * tp / max(2.0 * tp + fp + fn, 1e-8) * 100.0)
            f1_all = f1_score(y_true, yp, labels=[0, 1, 2, 3], average=None, zero_division=0) * 100.0
            nsv_l.append(float(np.mean(f1_all[:3])))
        out["sveb_operating_points_ours"].append({
            "delta_z_S": dz,
            "Se_S": round(float(np.mean(se_l)), 2),
            "PPV_S": round(float(np.mean(ppv_l)), 2),
            "F1_S": round(float(np.mean(f1_l)), 2),
            "MacroF1_NSV": round(float(np.mean(nsv_l)), 2),
        })
    return out


@torch.no_grad()
def evaluate_nstdb_causal_suite(
    main_keys: List[str],
    ckpt_dir: Path,
    r_mean: np.ndarray,
    r_std: np.ndarray,
    device: torch.device,
) -> Dict:
    raw_mit = ROOT / "data" / "raw" / "mitdb"
    nstdb_streams = load_nstdb_noise_streams(ROOT / "data" / "raw" / "nstdb")
    min_len = min(len(v) for v in nstdb_streams.values())
    comp_stream = (
        nstdb_streams["em"][:min_len] / np.std(nstdb_streams["em"][:min_len])
        + nstdb_streams["ma"][:min_len] / np.std(nstdb_streams["ma"][:min_len])
        + nstdb_streams["bw"][:min_len] / np.std(nstdb_streams["bw"][:min_len])
    )
    conditions = [
        ("Clean_Det", None, None),
        ("NSTDB_24dB", comp_stream, 24.0),
        ("NSTDB_18dB", comp_stream, 18.0),
        ("NSTDB_12dB", comp_stream, 12.0),
        ("NSTDB_6dB", comp_stream, 6.0),
        ("EM_12dB", nstdb_streams["em"], 12.0),
        ("MA_12dB", nstdb_streams["ma"], 12.0),
        ("BW_12dB", nstdb_streams["bw"], 12.0),
    ]

    loaded_models = {}
    for mkey in main_keys:
        loaded_models[mkey] = []
        for seed in SEEDS:
            ck = torch.load(ckpt_dir / mkey / f"seed_{seed}.pt", map_location=device, weights_only=False)
            mod = build_model(mkey).to(device).eval()
            mod.load_state_dict(ck["state_dict"])
            if hasattr(mod, "switch_to_deploy"):
                mod.switch_to_deploy()
            loaded_models[mkey].append(mod)

    raw_ds2 = []
    for rec_id in DS2_RECORDS:
        rec = wfdb.rdrecord(str(raw_mit / rec_id))
        ann = wfdb.rdann(str(raw_mit / rec_id), "atr")
        ch = rec.sig_name.index("MLII") if (rec.sig_name and "MLII" in rec.sig_name) else 0
        sig = rec.p_signal[:, ch].astype(np.float32)
        if np.isnan(sig).any():
            nans = np.isnan(sig)
            sig[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), sig[~nans])
        raw_ds2.append((rec_id, sig, ann.sample, ann.symbol))

    out_results = {mkey: {} for mkey in main_keys}
    out_results["detector_qrs_quality"] = {}

    for cond_name, n_stream, snr_db in conditions:
        all_det_w, all_det_r, all_ref_y, all_matched = [], [], [], []
        offset = 0
        total_tp_qrs, total_ref_qrs, total_det_qrs = 0, 0, 0
        for idx_r, (_, clean_sig, t_peaks, t_syms) in enumerate(raw_ds2):
            eval_sig = clean_sig if n_stream is None else inject_nstdb_noise(clean_sig, n_stream, snr_db=snr_db, offset_seed=1000 + idx_r * 37 + int(snr_db))
            dw, dr, ry, m_slot, _ = extract_blind_detector_beats_and_align(eval_sig, t_peaks, t_syms)
            m_global = np.where(m_slot >= 0, m_slot + offset, -1)
            if len(dw) > 0:
                all_det_w.append(dw)
                all_det_r.append(dr)
            all_ref_y.append(ry)
            all_matched.append(m_global)
            total_tp_qrs += int(np.sum(m_slot >= 0))
            total_ref_qrs += len(ry)
            total_det_qrs += len(dw)
            offset += len(dw)

        W_det = np.concatenate(all_det_w, axis=0)
        R_det = np.clip((np.concatenate(all_det_r, axis=0) - r_mean) / r_std, -8.0, 8.0).astype(np.float32)
        Y_ref = np.concatenate(all_ref_y, axis=0)
        M_idx = np.concatenate(all_matched, axis=0)

        qrs_se = round(total_tp_qrs / max(total_ref_qrs, 1) * 100.0, 2)
        qrs_ppv = round(total_tp_qrs / max(total_det_qrs, 1) * 100.0, 2)
        out_results["detector_qrs_quality"][cond_name] = {"QRS_Se": qrs_se, "QRS_PPV": qrs_ppv}

        w_gpu = torch.from_numpy(W_det).to(device)
        r_gpu = torch.from_numpy(R_det).to(device)

        for mkey in main_keys:
            nsv_f1s, mac4_f1s, accs = [], [], []
            for mod in loaded_models[mkey]:
                preds_det_list = []
                for i in range(0, len(w_gpu), 2048):
                    logits = mod(w_gpu[i : i + 2048], r_gpu[i : i + 2048])
                    preds_det_list.append(torch.argmax(logits, dim=-1).cpu().numpy())
                preds_det = np.concatenate(preds_det_list, axis=0)
                e2e_pred = np.where(M_idx >= 0, preds_det[np.maximum(M_idx, 0)], -1)
                accs.append(float(np.mean(e2e_pred == Y_ref)) * 100.0)
                f1_per_c = []
                for c in range(4):
                    tp = float(np.sum((Y_ref == c) & (e2e_pred == c)))
                    fp = float(np.sum((Y_ref != c) & (e2e_pred == c)))
                    fn = float(np.sum((Y_ref == c) & (e2e_pred != c)))
                    f1_per_c.append(2.0 * tp / max(2.0 * tp + fp + fn, 1e-8) * 100.0)
                nsv_f1s.append(float(np.mean(f1_per_c[:3])))
                mac4_f1s.append(float(np.mean(f1_per_c)))

            out_results[mkey][cond_name] = {
                "Acc_mean": round(float(np.mean(accs)), 2),
                "Acc_std": round(float(np.std(accs, ddof=1)), 2),
                "NSV_F1_mean": round(float(np.mean(nsv_f1s)), 2),
                "NSV_F1_std": round(float(np.std(nsv_f1s, ddof=1)), 2),
                "MacroF1_mean": round(float(np.mean(mac4_f1s)), 2),
                "MacroF1_std": round(float(np.std(mac4_f1s, ddof=1)), 2),
            }
        print(
            f"  [Causal NSTDB+PT {cond_name:11s}] QRS_Se={qrs_se:5.2f}% QRS_PPV={qrs_ppv:5.2f}% | "
            + " ".join([f"{mk.split('_')[0]}={out_results[mk][cond_name]['NSV_F1_mean']:5.2f}%" for mk in main_keys[:4]])
        )
    return out_results


def main() -> None:
    proc_dir = ROOT / "data" / "processed"
    out_dir = ROOT / "outputs" / "v4"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running V4 Master Suite on {device} ===", flush=True)

    ds1_train = load_split(proc_dir, "ds1_train")
    ds1_val = load_split(proc_dir, "ds1_val")
    ds2_test = load_split(proc_dir, "ds2_test")
    svdb_ext = load_split(proc_dir, "svdb_ext")

    r_mean = ds1_train["rhythm"].mean(axis=0, keepdims=True)
    r_std = np.clip(ds1_train["rhythm"].std(axis=0, keepdims=True), 1e-5, None)
    norm_r = lambda r: np.clip((r - r_mean) / r_std, -8.0, 8.0).astype(np.float32)

    gpu_cache = {
        "train": {
            "w": torch.from_numpy(ds1_train["wave"]).to(device),
            "r": torch.from_numpy(norm_r(ds1_train["rhythm"])).to(device),
            "y": torch.from_numpy(ds1_train["label"]).to(device),
            "cls_counts": np.bincount(ds1_train["label"], minlength=4),
        },
        "val": {
            "w": torch.from_numpy(ds1_val["wave"]).to(device),
            "r": torch.from_numpy(norm_r(ds1_val["rhythm"])).to(device),
            "y_np": ds1_val["label"],
        },
        "ds2": {
            "w": torch.from_numpy(ds2_test["wave"]).to(device),
            "r": torch.from_numpy(norm_r(ds2_test["rhythm"])).to(device),
            "y_np": ds2_test["label"],
        },
        "svdb": {
            "w": torch.from_numpy(svdb_ext["wave"]).to(device),
            "r": torch.from_numpy(norm_r(svdb_ext["rhythm"])).to(device),
            "y_np": svdb_ext["label"],
        },
    }

    # Step 1: Hardware & Exact fx Live-Tensor SRAM Profiling
    print("\n--- Step 1: Hardware, Flash, Exact fx Live-Tensor SRAM & Latency ---", flush=True)
    distinct_models = sorted({mkey for _, mkey, _, _, _ in EXPERIMENTS})
    efficiency = {}
    for mkey in distinct_models:
        eff = profile_hardware_metrics(mkey, device)
        efficiency[mkey] = eff
        print(
            f"  {mkey:18s}: Train={eff['train_params_k']:7.2f}K Deploy={eff['deploy_params_k']:7.2f}K "
            f"MACs={eff['macs_m']:6.3f}M Flash8={eff['flash_int8_kb']:7.2f}KB "
            f"fxSRAM8={eff['peak_sram_int8_kb']:6.2f}KB CPU={eff['cpu_1thread_ms']:5.2f}ms",
            flush=True,
        )

    # Step 2: Expanded 6-Point LR Grid Tuning on DS1_val ({5e-4..1.6e-2}) with incremental cache
    lr_cache_path = out_dir / "lr_tuning_v4.json"
    tune_families = ["morphorrnet", "tinycnn_mm", "mobilenet1d_mm", "transformer1d_mm", "bilstm_attn_mm", "inceptiontime_mm", "resnet1d18_mm"]
    if lr_cache_path.exists():
        lr_data = json.loads(lr_cache_path.read_text(encoding="utf-8-sig"))
        lr_tuning_log = lr_data.get("scores", {})
        prev_best_lrs = {k: float(v) for k, v in lr_data.get("selected_lrs", {}).items()}
    else:
        lr_tuning_log = {}
        prev_best_lrs = {}

    print("\n--- Step 2: Expanded 6-Point LR Tuning on DS1_val ({5e-4..1.6e-2}) ---", flush=True)
    best_lrs = {}
    cache_dirty = False
    for fam in tune_families:
        bs = 256 if "inceptiontime" in fam else 512
        lr_tuning_log.setdefault(fam, {})
        for cand_lr in LR_CANDIDATES:
            k_lr = str(cand_lr)
            if k_lr not in lr_tuning_log[fam]:
                mod = build_model(fam)
                res = train_single_run(
                    model=mod, gpu_cache=gpu_cache, r_mean=r_mean, r_std=r_std,
                    device=device, seed=42, epochs=28, batch_size=bs, lr=cand_lr, loss_type="lafocal",
                )
                lr_tuning_log[fam][k_lr] = round(res["val_best_score"] * 100.0, 2)
                cache_dirty = True
                del mod
                torch.cuda.empty_cache()
        best_lr = max(LR_CANDIDATES, key=lambda lr_val: lr_tuning_log[fam][str(lr_val)])
        best_lrs[fam] = best_lr
        if fam in prev_best_lrs and abs(prev_best_lrs[fam] - best_lr) > 1e-9:
            targets = [fam] + (["abl_direct_k17", "abl_rep_k5", "abl_direct_k5"] if fam == "morphorrnet" else [])
            for tk in targets:
                fam_ckpt_dir = ckpt_dir / tk
                if fam_ckpt_dir.exists():
                    for pt_file in fam_ckpt_dir.glob("seed_*.pt"):
                        pt_file.unlink()
            print(f"  [LR Updated] {fam}: {prev_best_lrs[fam]:.1e} -> {best_lr:.1e}; cleared stale checkpoints.", flush=True)
        print(f"  [LR Tune] {fam:18s}: scores={lr_tuning_log[fam]} -> selected lr*={best_lr:.1e}", flush=True)
    if cache_dirty or not lr_cache_path.exists():
        lr_cache_path.write_text(json.dumps({"scores": lr_tuning_log, "selected_lrs": best_lrs}, indent=2), encoding="utf-8")

    for rkey, _, _, _, group in EXPERIMENTS:
        if rkey not in best_lrs:
            if group == "ablation":
                best_lrs[rkey] = best_lrs["morphorrnet"]
            elif "resnet1d18" in rkey:
                best_lrs[rkey] = best_lrs["resnet1d18_mm"]
            elif "mobilenet1d" in rkey:
                best_lrs[rkey] = best_lrs["mobilenet1d_mm"]

    # Step 3: 5-Seed Full Training & Evaluation (with checkpoint resume)
    print("\n--- Step 3: 5-Seed Training & Evaluation Across All 16 Configurations ---", flush=True)
    mask_strict21 = ds2_test["record_id"] != "202"
    mask_no232 = ds2_test["record_id"] != "232"

    all_experiments = {}
    preds_ds2_all: Dict[str, List[np.ndarray]] = {}
    preds_s21_all: Dict[str, List[np.ndarray]] = {}
    preds_svdb_all: Dict[str, List[np.ndarray]] = {}
    probs_ds2_all: Dict[str, List[np.ndarray]] = {}
    probs_svdb_all: Dict[str, List[np.ndarray]] = {}
    excl232_summary: Dict[str, Dict] = {}

    for run_key, model_key, loss_type, disp_name, group in EXPERIMENTS:
        lr_opt = best_lrs[run_key]
        bs = 256 if "inceptiontime" in model_key else 512
        print(f"\n>>> [{run_key}] {disp_name} | lr*={lr_opt:.0e}", flush=True)
        seed_runs = []
        preds_ds2_all[run_key] = []
        preds_s21_all[run_key] = []
        preds_svdb_all[run_key] = []
        probs_ds2_all[run_key] = []
        probs_svdb_all[run_key] = []

        for seed in SEEDS:
            ckpt_path = ckpt_dir / run_key / f"seed_{seed}.pt"
            if ckpt_path.exists():
                ck = torch.load(ckpt_path, map_location=device, weights_only=False)
                mod = build_model(model_key).to(device).eval()
                mod.load_state_dict(ck["state_dict"])
                d2_m, _, d2_pred, d2_prob = evaluate_gpu_tensors(mod, gpu_cache["ds2"]["w"], gpu_cache["ds2"]["r"], gpu_cache["ds2"]["y_np"], batch_size=2048)
                sv_m, _, sv_pred, sv_prob = evaluate_gpu_tensors(mod, gpu_cache["svdb"]["w"], gpu_cache["svdb"]["r"], gpu_cache["svdb"]["y_np"], batch_size=2048)
                s21_m = compute_metrics_dict(ds2_test["label"][mask_strict21], d2_pred[mask_strict21], d2_prob[mask_strict21], num_classes=4)
                res = {"seed": seed, "best_epoch": ck.get("best_epoch", -1), "ds2": d2_m, "ds2_strict21": s21_m, "svdb": sv_m, "ds2_arrays": (ds2_test["label"], d2_pred, d2_prob), "svdb_arrays": (svdb_ext["label"], sv_pred, sv_prob)}
                del mod
            else:
                mod = build_model(model_key)
                res = train_single_run(
                    model=mod, gpu_cache=gpu_cache, r_mean=r_mean, r_std=r_std,
                    device=device, seed=seed, epochs=28, batch_size=bs, lr=lr_opt,
                    loss_type=loss_type, save_ckpt_path=ckpt_path,
                )
                d2_pred, d2_prob = res["ds2_arrays"][1], res["ds2_arrays"][2]
                res["ds2_strict21"] = compute_metrics_dict(ds2_test["label"][mask_strict21], d2_pred[mask_strict21], d2_prob[mask_strict21], num_classes=4)
                del mod

            torch.cuda.empty_cache()
            preds_ds2_all[run_key].append(res["ds2_arrays"][1])
            preds_s21_all[run_key].append(res["ds2_arrays"][1][mask_strict21])
            preds_svdb_all[run_key].append(res["svdb_arrays"][1])
            probs_ds2_all[run_key].append(res["ds2_arrays"][2])
            probs_svdb_all[run_key].append(res["svdb_arrays"][2])
            res_clean = {k: v for k, v in res.items() if k not in ("ds2_arrays", "svdb_arrays", "history")}
            seed_runs.append(res_clean)

        d2_sum = summarize_seeds(seed_runs, "ds2")
        s21_sum = summarize_seeds(seed_runs, "ds2_strict21")
        sv_sum = summarize_seeds(seed_runs, "svdb")

        # DS2 excluding Record 232 summary
        f1_no232, sf1_no232 = [], []
        for pr in preds_ds2_all[run_key]:
            f1s = f1_score(ds2_test["label"][mask_no232], pr[mask_no232], labels=[0, 1, 2, 3], average=None, zero_division=0) * 100.0
            f1_no232.append(float(np.mean(f1s[:3])))
            sf1_no232.append(float(f1s[1]))
        excl232_summary[run_key] = {
            "NSV_F1_mean": round(float(np.mean(f1_no232)), 2),
            "NSV_F1_std": round(float(np.std(f1_no232, ddof=1)), 2),
            "SVEB_F1_mean": round(float(np.mean(sf1_no232)), 2),
            "SVEB_F1_std": round(float(np.std(sf1_no232, ddof=1)), 2),
        }

        all_experiments[run_key] = {
            "display_name": disp_name,
            "model_key": model_key,
            "loss_type": loss_type,
            "group": group,
            "tuned_lr": lr_opt,
            "efficiency": efficiency[model_key],
            "ds2": d2_sum,
            "ds2_strict21": s21_sum,
            "ds2_excl232": excl232_summary[run_key],
            "svdb": sv_sum,
        }
        print(
            f"  [5-Seed] SVDB NSV={sv_sum['MacroF1_NSV']['mean']:.2f}±{sv_sum['MacroF1_NSV']['std']:.2f}% | "
            f"DS2_std Acc={d2_sum['Acc']['mean']:.2f}±{d2_sum['Acc']['std']:.2f}% NSV={d2_sum['MacroF1_NSV']['mean']:.2f}±{d2_sum['MacroF1_NSV']['std']:.2f}% Mac4={d2_sum['MacroF1']['mean']:.2f}% | "
            f"DS2_strict21 NSV={s21_sum['MacroF1_NSV']['mean']:.2f}% | Excl232 NSV={excl232_summary[run_key]['NSV_F1_mean']:.2f}%",
            flush=True,
        )

    # Step 4: Simulated Static W8A8 PTQ Across ALL 5 Convolutional Families
    print("\n--- Step 4: Simulated Static W8A8 PTQ Across All 5 CNN Families ---", flush=True)
    calib_w = gpu_cache["train"]["w"][:4096]
    calib_r = gpu_cache["train"]["r"][:4096]
    w8a8_families = ["morphorrnet", "tinycnn_mm", "mobilenet1d_mm", "inceptiontime_mm", "resnet1d18_mm"]
    w8a8_results = {}
    for q_key in w8a8_families:
        q_runs = []
        for seed in SEEDS:
            ck = torch.load(ckpt_dir / q_key / f"seed_{seed}.pt", map_location=device, weights_only=False)
            fp_m = build_model(q_key).to(device).eval()
            fp_m.load_state_dict(ck["state_dict"])
            q_m = quantize_model_w8a8(fp_m, calib_w, calib_r)
            qd2, _, qp_d2, qpr_d2 = evaluate_gpu_tensors(q_m, gpu_cache["ds2"]["w"], gpu_cache["ds2"]["r"], gpu_cache["ds2"]["y_np"], batch_size=2048)
            qsv, _, _, _ = evaluate_gpu_tensors(q_m, gpu_cache["svdb"]["w"], gpu_cache["svdb"]["r"], gpu_cache["svdb"]["y_np"], batch_size=2048)
            qs21 = compute_metrics_dict(ds2_test["label"][mask_strict21], qp_d2[mask_strict21], qpr_d2[mask_strict21], num_classes=4)
            q_runs.append({"ds2": qd2, "ds2_strict21": qs21, "svdb": qsv})
        w8a8_results[q_key] = {
            "ds2": summarize_seeds(q_runs, "ds2"),
            "ds2_strict21": summarize_seeds(q_runs, "ds2_strict21"),
            "svdb": summarize_seeds(q_runs, "svdb"),
            "flash_int8_kb": efficiency[q_key]["flash_int8_kb"],
            "peak_sram_int8_kb": efficiency[q_key]["peak_sram_int8_kb"],
        }
        print(
            f"  [W8A8 PTQ] {q_key:18s}: SVDB NSV={w8a8_results[q_key]['svdb']['MacroF1_NSV']['mean']:.2f}% | "
            f"DS2 NSV={w8a8_results[q_key]['ds2']['MacroF1_NSV']['mean']:.2f}% | Strict21 NSV={w8a8_results[q_key]['ds2_strict21']['MacroF1_NSV']['mean']:.2f}%",
            flush=True,
        )

    # Step 5: 5,000-Iter Cluster Paired Bootstrap + Holm-Bonferroni + Per-Record DS2 + PR Curves
    print("\n--- Step 5: Cluster Paired Bootstrap, Per-Record DS2 & PR Operating Points ---", flush=True)
    main_bases = ["tinycnn_mm", "mobilenet1d_mm", "transformer1d_mm", "bilstm_attn_mm", "inceptiontime_mm", "resnet1d18_mm"]
    boot_svdb, boot_s21, boot_d2 = {}, {}, {}

    ours_sv_mean = all_experiments["morphorrnet"]["svdb"]["MacroF1_NSV"]["mean"]
    ours_s21_mean = all_experiments["morphorrnet"]["ds2_strict21"]["MacroF1_NSV"]["mean"]
    ours_d2_mean = all_experiments["morphorrnet"]["ds2"]["MacroF1_NSV"]["mean"]

    for rkey, _, _, _, _ in EXPERIMENTS:
        if rkey == "morphorrnet":
            continue
        bsv = cluster_paired_bootstrap(svdb_ext["label"], svdb_ext["record_id"], preds_svdb_all["morphorrnet"], preds_svdb_all[rkey], "MacroF1_NSV", 5000)
        bsv["cohort_mean_diff"] = round(ours_sv_mean - all_experiments[rkey]["svdb"]["MacroF1_NSV"]["mean"], 2)
        boot_svdb[rkey] = bsv

        bs21 = cluster_paired_bootstrap(ds2_test["label"][mask_strict21], ds2_test["record_id"][mask_strict21], preds_s21_all["morphorrnet"], preds_s21_all[rkey], "MacroF1_NSV", 5000)
        bs21["cohort_mean_diff"] = round(ours_s21_mean - all_experiments[rkey]["ds2_strict21"]["MacroF1_NSV"]["mean"], 2)
        boot_s21[rkey] = bs21

        bd2 = cluster_paired_bootstrap(ds2_test["label"], ds2_test["record_id"], preds_ds2_all["morphorrnet"], preds_ds2_all[rkey], "MacroF1_NSV", 5000)
        bd2["cohort_mean_diff"] = round(ours_d2_mean - all_experiments[rkey]["ds2"]["MacroF1_NSV"]["mean"], 2)
        boot_d2[rkey] = bd2

    for b_dict in (boot_svdb, boot_s21, boot_d2):
        hm = holm_bonferroni({k: b_dict[k]["p_boot_raw"] for k in main_bases})
        for k, ph in hm.items():
            b_dict[k]["p_holm"] = ph

    # Per-record DS2 for MorphoRRNet
    per_rec_ours = {}
    for rec in DS2_RECORDS:
        m = ds2_test["record_id"] == rec
        yt = ds2_test["label"][m]
        accs, sveb_se, veb_se = [], [], []
        for pr in preds_ds2_all["morphorrnet"]:
            yp = pr[m]
            accs.append(float(np.mean(yt == yp)) * 100.0)
            if np.sum(yt == 1) > 0:
                sveb_se.append(float(np.mean(yp[yt == 1] == 1)) * 100.0)
            if np.sum(yt == 2) > 0:
                veb_se.append(float(np.mean(yp[yt == 2] == 2)) * 100.0)
        per_rec_ours[rec] = {
            "total": int(len(yt)),
            "counts": {CLASS_NAMES[c]: int(np.sum(yt == c)) for c in range(4)},
            "Acc_mean": round(float(np.mean(accs)), 2),
            "Acc_std": round(float(np.std(accs, ddof=1)), 2),
            "SVEB_Se_mean": round(float(np.mean(sveb_se)), 2) if sveb_se else None,
            "VEB_Se_mean": round(float(np.mean(veb_se)), 2) if veb_se else None,
        }
    mask_232 = ds2_test["record_id"] == "232"
    rec232_sf1 = [float(f1_score(ds2_test["label"][mask_232], pr[mask_232], labels=[0, 1, 2, 3], average=None, zero_division=0)[1]) * 100.0 for pr in preds_ds2_all["morphorrnet"]]

    main_7 = ["morphorrnet"] + main_bases
    pr_ds2 = compute_pr_and_operating_points(ds2_test["label"], probs_ds2_all, main_7)
    pr_svdb = compute_pr_and_operating_points(svdb_ext["label"], probs_svdb_all, main_7)

    # Step 6: Causal NSTDB + Causal Pan-Tompkins End-to-End Stress Suite
    print("\n--- Step 6: Strictly Causal NSTDB + Causal Pan-Tompkins End-to-End Suite ---", flush=True)
    nstdb_e2e = evaluate_nstdb_causal_suite(main_7, ckpt_dir, r_mean, r_std, device)

    master_out = {
        "lr_tuning_ds1_val": {"candidates": LR_CANDIDATES, "scores": lr_tuning_log, "selected_lrs": best_lrs},
        "experiments": all_experiments,
        "w8a8_ptq_all_cnns": w8a8_results,
        "cluster_bootstrap_vs_morphorrnet": {
            "svdb_78rec_MacroF1_NSV": boot_svdb,
            "ds2_strict21_MacroF1_NSV": boot_s21,
            "ds2_std22_MacroF1_NSV": boot_d2,
        },
        "per_record_ds2": {
            "morphorrnet_records": per_rec_ours,
            "morphorrnet_rec232_SVEB_F1": {"mean": round(float(np.mean(rec232_sf1)), 2), "std": round(float(np.std(rec232_sf1, ddof=1)), 2)},
            "excl_232_all_models": excl232_summary,
        },
        "pr_and_operating_points": {"ds2": pr_ds2, "svdb": pr_svdb},
        "nstdb_causal_pantompkins_e2e": nstdb_e2e,
    }
    res_path = out_dir / "all_results_v4.json"
    res_path.write_text(json.dumps(master_out, indent=2), encoding="utf-8")
    print(f"\n=== Saved Complete V4 Master Results -> {res_path} ===", flush=True)


if __name__ == "__main__":
    main()
