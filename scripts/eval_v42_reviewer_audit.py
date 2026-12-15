"""
Zero-Retraining V4.2 Reviewer Audit & Multi-Cohort End-to-End Evaluation (`scripts/eval_v42_reviewer_audit.py`):
Loads saved 5-seed checkpoints (`outputs/v4/checkpoints/`) and computes:
1. 20,000-replicate cluster paired bootstrap + Holm-Bonferroni correction across:
   - SVDB (78 recordings): 6 multimodal baselines + 7 controlled ablations
   - INCART (32 unique patients ONLY): 6 multimodal baselines + 7 controlled ablations
   - DS2_strict (21 unseen subjects) & DS2_strict_excl232 (20 unseen subjects excluding both 202 and 232)
2. Three-cohort strictly causal streaming Pan-Tompkins detector-in-the-loop end-to-end evaluation
   across SVDB (78 recs, 128->360 Hz), INCART (75 recs / 32 patients, 257->360 Hz), and DS2_std (22 recs, 360 Hz),
   with matched-beat vs. missed-QRS error decomposition and 20,000-replicate paired cluster bootstrap
   (including DS2 Clean_Det and DS2 NSTDB_6dB paired comparisons against TinyCNN-MM).
3. Pan-Tompkins 2-s SPKI initialization percentile sensitivity (92nd, 96th, 98th) across all three cohorts.
4. Clinical false-alarm burden (SVEB FP/h and VEB FP/h) across post-hoc Delta z_S operating points
   using exact recording durations from PhysioNet headers.
"""

from __future__ import annotations

import json
import re
import sys
from math import gcd
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, find_peaks, lfilter, resample_poly, sosfilt
from sklearn.metrics import f1_score
import torch
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aami_protocol import AAMI_MAP_4CLASS, DS2_RECORDS, POST_SAMPLES, PRE_SAMPLES, TARGET_FS, bandpass_denoise, zscore_beat
from src.models import build_model
from src.quantization_and_nstdb import extract_blind_detector_beats_and_align, inject_nstdb_noise, load_nstdb_noise_streams
from src.train_eval import evaluate_gpu_tensors
from scripts.run_v4_master_suite import SEEDS, cluster_paired_bootstrap, holm_bonferroni, load_split


MAIN7 = [
    "morphorrnet",
    "tinycnn_mm",
    "mobilenet1d_mm",
    "transformer1d_mm",
    "bilstm_attn_mm",
    "inceptiontime_mm",
    "resnet1d18_mm",
]
MAIN6 = MAIN7[1:]
ABLS7 = [
    "abl_direct_k17",
    "abl_no_delta",
    "abl_ce_loss",
    "abl_no_rhythm",
    "abl_rep_k5",
    "abl_rep_k17",
    "abl_film_gate",
]


def parse_incart_patient_id(hea_path: Path, rec_id: str) -> str:
    txt = hea_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"patient\s+(\d+)", txt, flags=re.IGNORECASE)
    return f"P{int(m.group(1)):02d}" if m else rec_id


def pan_tompkins_detect_with_pct(sig: np.ndarray, fs: int = TARGET_FS, spki_pct: float = 96.0) -> np.ndarray:
    nyq = 0.5 * fs
    sos_qrs = butter(3, [5.0 / nyq, 15.0 / nyq], btype="band", output="sos")
    qrs_band = sosfilt(sos_qrs, sig.astype(np.float64))
    deriv = np.ediff1d(qrs_band, to_begin=0.0)
    sq = deriv ** 2
    win = max(1, int(round(0.150 * fs)))
    mwi = lfilter(np.ones(win, dtype=np.float64) / win, [1.0], sq)

    init_n = min(len(mwi), 2 * fs)
    spki = float(np.percentile(mwi[:init_n], spki_pct))
    npki = float(np.median(mwi[:init_n]))
    min_dist = int(round(0.24 * fs))

    cand_peaks, _ = find_peaks(mwi, distance=int(round(0.12 * fs)))
    accepted = []
    last_acc = -min_dist
    for p in cand_peaks:
        val = float(mwi[p])
        thr1 = npki + 0.25 * (spki - npki)
        if val >= thr1 and (p - last_acc) >= min_dist:
            accepted.append(int(p))
            last_acc = int(p)
            spki = 0.125 * val + 0.875 * spki
        else:
            npki = 0.125 * min(val, spki) + 0.875 * npki

    clean_bp = bandpass_denoise(sig, fs=fs)
    grp_delay = int(round(0.095 * fs))
    half_ref = int(round(0.070 * fs))
    n = len(sig)
    refined = []
    for p in accepted:
        center = max(0, int(p) - grp_delay)
        lo = max(0, center - half_ref)
        hi = min(n, center + half_ref + 1)
        refined.append(lo + int(np.argmax(np.abs(clean_bp[lo:hi]))))

    if not refined:
        return np.zeros((0,), dtype=np.int64)
    dedup = [refined[0]]
    for p in refined[1:]:
        if p - dedup[-1] >= int(round(0.20 * fs)):
            dedup.append(p)
    return np.array(dedup, dtype=np.int64)


def qrs_quality_for_pct(raw_recs: List[Tuple], spki_pct: float) -> Dict[str, float]:
    tol = int(round(0.150 * TARGET_FS))
    valid_qrs_syms = set(AAMI_MAP_4CLASS.keys()) | {"/", "f", "Q"}
    tp_tot, ref_tot, det_tot = 0, 0, 0
    for _, _, sig360, peaks360, syms in raw_recs:
        det_peaks = pan_tompkins_detect_with_pct(sig360, fs=TARGET_FS, spki_pct=spki_pct)
        n_s = len(sig360)
        qrs_mask = [s in valid_qrs_syms for s in syms]
        rq = peaks360[qrs_mask]
        rs = [s for s, m in zip(syms, qrs_mask) if m]
        ref_p = [
            int(rq[i])
            for i in range(1, len(rq) - 1)
            if rq[i] - PRE_SAMPLES >= 0 and rq[i] + POST_SAMPLES <= n_s and rs[i] in AAMI_MAP_4CLASS
        ]
        ref_arr = np.array(ref_p, dtype=np.int64)
        valid_det = [int(det_peaks[j]) for j in range(1, len(det_peaks) - 1) if det_peaks[j] - PRE_SAMPLES >= 0 and det_peaks[j] + POST_SAMPLES <= n_s]
        vd_arr = np.array(valid_det, dtype=np.int64)
        tp = 0
        if len(vd_arr) > 0 and len(ref_arr) > 0:
            ins = np.searchsorted(vd_arr, ref_arr)
            for i, rp in enumerate(ref_arr):
                ok = False
                for c in (ins[i] - 1, ins[i]):
                    if 0 <= c < len(vd_arr) and abs(int(vd_arr[c]) - int(rp)) <= tol:
                        ok = True
                        break
                if ok:
                    tp += 1
        tp_tot += tp
        ref_tot += len(ref_arr)
        det_tot += len(vd_arr)
    return {
        "QRS_Se": round(tp_tot / max(ref_tot, 1) * 100.0, 2),
        "QRS_PPV": round(tp_tot / max(det_tot, 1) * 100.0, 2),
    }


def cluster_paired_bootstrap_e2e(
    y_true: np.ndarray,
    cluster_ids: np.ndarray,
    e2e_ours_seeds: List[np.ndarray],
    e2e_base_seeds: List[np.ndarray],
    n_boot: int = 20000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired cluster bootstrap for E2E predictions where missed detections are coded as -1 (mapped to col 4)."""
    unique_cl = np.unique(cluster_ids)
    cl_to_idx = [np.flatnonzero(cluster_ids == c) for c in unique_cl]
    n_cl = len(unique_cl)
    n_seeds = len(e2e_ours_seeds)

    cm_ours = np.zeros((n_cl, n_seeds, 4, 5), dtype=np.int64)
    cm_base = np.zeros((n_cl, n_seeds, 4, 5), dtype=np.int64)
    for r_i, idxs in enumerate(cl_to_idx):
        yt = y_true[idxs]
        for s_i in range(n_seeds):
            po = np.where(e2e_ours_seeds[s_i][idxs] >= 0, e2e_ours_seeds[s_i][idxs], 4)
            pb = np.where(e2e_base_seeds[s_i][idxs] >= 0, e2e_base_seeds[s_i][idxs], 4)
            np.add.at(cm_ours[r_i, s_i], (yt, po), 1)
            np.add.at(cm_base[r_i, s_i], (yt, pb), 1)

    def nsv_f1_batch(cm_b: np.ndarray) -> np.ndarray:
        # cm_b: (B, n_seeds, 4, 5)
        tp = np.diagonal(cm_b[:, :, :, :4], axis1=-2, axis2=-1).astype(np.float64)
        fp = cm_b[:, :, :, :4].sum(axis=-2) - tp
        fn = cm_b.sum(axis=-1) - tp
        f1_c = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1e-8) * 100.0
        return f1_c[:, :, :3].mean(axis=(1, 2))

    rng = np.random.default_rng(seed)
    boot_choices = rng.integers(0, n_cl, size=(n_boot, n_cl))
    diffs = np.empty((n_boot,), dtype=np.float64)
    ours_vals = np.empty((n_boot,), dtype=np.float64)
    for start in range(0, n_boot, 500):
        ch = boot_choices[start : start + 500]
        vo = nsv_f1_batch(cm_ours[ch].sum(axis=1))
        vb = nsv_f1_batch(cm_base[ch].sum(axis=1))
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
        "p_boot_raw": round(float(p_two), 5),
    }


def load_raw_cohort(raw_dir: Path, rec_list: List[str], lead_mode: str, parse_patient: bool = False) -> Tuple[List[Tuple], float]:
    items = []
    total_hours = 0.0
    for rec_id in rec_list:
        rec = wfdb.rdrecord(str(raw_dir / rec_id))
        ann = wfdb.rdann(str(raw_dir / rec_id), "atr")
        orig_fs = int(rec.fs)
        total_hours += len(rec.p_signal) / float(orig_fs) / 3600.0
        ch = 0
        if lead_mode == "MLII" and rec.sig_name and "MLII" in rec.sig_name:
            ch = rec.sig_name.index("MLII")
        elif lead_mode == "II":
            ch = 1
            if rec.sig_name:
                if "II" in rec.sig_name:
                    ch = rec.sig_name.index("II")
                elif "MLII" in rec.sig_name:
                    ch = rec.sig_name.index("MLII")
        sig = rec.p_signal[:, ch].astype(np.float64)
        if np.isnan(sig).any():
            nans = np.isnan(sig)
            sig[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), sig[~nans])
        if orig_fs != TARGET_FS:
            g = gcd(TARGET_FS, orig_fs)
            up, down = TARGET_FS // g, orig_fs // g
            sig360 = resample_poly(sig, up, down).astype(np.float32)
            peaks360 = np.round(ann.sample.astype(np.float64) * (TARGET_FS / float(orig_fs))).astype(np.int64)
        else:
            sig360 = sig.astype(np.float32)
            peaks360 = ann.sample.astype(np.int64)
        cl_id = parse_incart_patient_id(raw_dir / f"{rec_id}.hea", rec_id) if parse_patient else rec_id
        items.append((rec_id, cl_id, sig360, peaks360, ann.symbol))
    return items, round(total_hours, 2)


def extract_blind_detector_beats_with_pct(
    noisy_sig: np.ndarray,
    true_peaks: np.ndarray,
    true_symbols: List[str],
    fs: int = TARGET_FS,
    spki_pct: float = 96.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    if abs(spki_pct - 96.0) < 1e-6:
        return extract_blind_detector_beats_and_align(noisy_sig, true_peaks, true_symbols, fs=fs)
    det_peaks = pan_tompkins_detect_with_pct(noisy_sig, fs=fs, spki_pct=spki_pct)
    sig_bp = bandpass_denoise(noisy_sig, fs=fs)
    n_samples = len(sig_bp)
    valid_qrs_syms = set(AAMI_MAP_4CLASS.keys()) | {"/", "f", "Q"}
    qrs_mask = [s in valid_qrs_syms for s in true_symbols]
    ref_qrs_peaks = true_peaks[qrs_mask]
    ref_qrs_syms = [s for s, m in zip(true_symbols, qrs_mask) if m]
    eval_ref_peaks, eval_ref_labels = [], []
    for idx in range(1, len(ref_qrs_peaks) - 1):
        pk = int(ref_qrs_peaks[idx])
        sym = ref_qrs_syms[idx]
        if pk - PRE_SAMPLES < 0 or pk + POST_SAMPLES > n_samples or sym not in AAMI_MAP_4CLASS:
            continue
        eval_ref_peaks.append(pk)
        eval_ref_labels.append(AAMI_MAP_4CLASS[sym])
    eval_ref_peaks_arr = np.array(eval_ref_peaks, dtype=np.int64)
    eval_ref_labels_arr = np.array(eval_ref_labels, dtype=np.int64)
    n_ref = len(eval_ref_labels_arr)
    det_rr = np.clip(np.diff(det_peaks).astype(np.float64) / float(fs), 0.20, 2.50)
    det_waves = np.zeros((len(det_peaks), 2, 256), dtype=np.float32)
    det_rhythms = np.zeros((len(det_peaks), 8), dtype=np.float32)
    det_valid = np.zeros((len(det_peaks),), dtype=bool)
    prev_w = None
    for j in range(len(det_peaks)):
        pk = int(det_peaks[j])
        if pk - PRE_SAMPLES < 0 or pk + POST_SAMPLES > n_samples:
            continue
        cur_w = zscore_beat(sig_bp[pk - PRE_SAMPLES : pk + POST_SAMPLES])
        if prev_w is None:
            prev_w = cur_w
        if 1 <= j <= len(det_peaks) - 2:
            det_waves[j, 0] = cur_w
            det_waves[j, 1] = (cur_w - prev_w).astype(np.float32)
            rr_pre, rr_post = float(det_rr[j - 1]), float(det_rr[j])
            h10, h50 = det_rr[max(0, j - 10) : j], det_rr[max(0, j - 50) : j]
            m10, m50 = float(np.mean(h10)), float(np.mean(h50))
            s10 = float(np.std(h10)) if len(h10) > 1 else 0.0
            det_rhythms[j] = np.array(
                [rr_pre / max(m10, 1e-4) - 1.0, rr_post / max(m10, 1e-4) - 1.0, rr_post / max(rr_pre, 1e-4) - 1.0,
                 rr_pre / max(m50, 1e-4) - 1.0, rr_post / max(m50, 1e-4) - 1.0, s10 / max(m10, 1e-4),
                 rr_pre - m10, rr_post - rr_pre],
                dtype=np.float32,
            )
            det_valid[j] = True
        prev_w = cur_w
    tol = int(round(0.150 * fs))
    valid_det_indices = np.flatnonzero(det_valid)
    valid_det_pos = det_peaks[valid_det_indices]
    matched_det_slot = np.full((n_ref,), -1, dtype=np.int64)
    if len(valid_det_pos) > 0:
        ins = np.searchsorted(valid_det_pos, eval_ref_peaks_arr)
        for i, rp in enumerate(eval_ref_peaks_arr):
            best_dist, best_k = tol + 1, -1
            for cand in (ins[i] - 1, ins[i]):
                if 0 <= cand < len(valid_det_pos):
                    d = abs(int(valid_det_pos[cand]) - int(rp))
                    if d <= tol and d < best_dist:
                        best_dist, best_k = d, cand
            if best_k >= 0:
                matched_det_slot[i] = best_k
    tp_qrs = int(np.sum(matched_det_slot >= 0))
    return (
        det_waves[valid_det_indices],
        det_rhythms[valid_det_indices],
        eval_ref_labels_arr,
        matched_det_slot,
        {"qrs_se": float(tp_qrs / max(n_ref, 1)), "qrs_ppv": float(tp_qrs / max(len(valid_det_pos), 1))},
    )


@torch.no_grad()
def predict_batched(model: torch.nn.Module, w_np: np.ndarray, r_np: np.ndarray, device: torch.device, batch_size: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list = []
    n = len(w_np)
    for i in range(0, n, batch_size):
        wb = torch.from_numpy(w_np[i : i + batch_size]).to(device)
        rb = torch.from_numpy(r_np[i : i + batch_size]).to(device)
        logits = model(wb, rb).float()
        probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    return np.argmax(probs, axis=-1), probs


@torch.no_grad()
def main() -> None:
    proc_dir = ROOT / "data" / "processed"
    out_dir = ROOT / "outputs" / "v4"
    ckpt_dir = out_dir / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running V4.2 Zero-Retraining Reviewer Audit on {device} ===", flush=True)

    ds1_tr = load_split(proc_dir, "ds1_train")
    ds2_te = load_split(proc_dir, "ds2_test")
    svdb_ex = load_split(proc_dir, "svdb_ext")
    inc_z = np.load(proc_dir / "incart_ext.npz", allow_pickle=True)
    inc_ex = {
        "wave": inc_z["wave"].astype(np.float32),
        "rhythm": inc_z["rhythm"].astype(np.float32),
        "label": inc_z["label"].astype(np.int64),
        "record_id": inc_z["record_id"],
        "patient_id": inc_z["patient_id"],
    }

    r_mean = ds1_tr["rhythm"].mean(axis=0, keepdims=True)
    r_std = np.clip(ds1_tr["rhythm"].std(axis=0, keepdims=True), 1e-5, None)
    norm_r = lambda r: np.clip((r - r_mean) / r_std, -8.0, 8.0).astype(np.float32)

    only_step4c = "--only-step4c" in sys.argv
    audit_path = out_dir / "v42_reviewer_audit.json"
    if only_step4c and audit_path.exists():
        prev_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        strict20_summary = prev_audit["ds2_strict20_excl232"]
        boot20k = prev_audit["bootstrap_20k"]
        fp_per_hour = prev_audit["clinical_fp_per_hour"]
        spki_sens = prev_audit["spki_percentile_sensitivity"]
        print("--- Skipping Steps 1-4b (--only-step4c), running pure-FP32 Step 4c + INCART p92 ---", flush=True)
        sv_recs = sorted([p.stem for p in (ROOT / "data/raw/svdb").glob("*.hea")])
        in_recs = sorted([p.stem for p in (ROOT / "data/raw/incartdb").glob("*.hea")])
        raw_ds2, _ = load_raw_cohort(ROOT / "data/raw/mitdb", DS2_RECORDS, "MLII", parse_patient=False)
        raw_svdb, _ = load_raw_cohort(ROOT / "data/raw/svdb", sv_recs, "ECG1", parse_patient=False)
        raw_incart, _ = load_raw_cohort(ROOT / "data/raw/incartdb", in_recs, "II", parse_patient=True)
    else:
        d2_r = norm_r(ds2_te["rhythm"])
        sv_r = norm_r(svdb_ex["rhythm"])
        in_r = norm_r(inc_ex["rhythm"])

        all_keys = MAIN7 + ABLS7
        preds_d2, preds_sv, preds_in = {}, {}, {}
        probs_ours = {}

        # 1. Batched inference on oracle splits for 20,000-iter bootstrap & strict20_excl232 & FP/h
        print("\n--- Step 1: Batched Oracle Inference (14 Configs x 5 Seeds) ---", flush=True)
        for rk in all_keys:
            mkey = "morphorrnet" if rk == "abl_ce_loss" else rk
            preds_d2[rk], preds_sv[rk], preds_in[rk] = [], [], []
            if rk == "morphorrnet":
                probs_ours["ds2"], probs_ours["svdb"], probs_ours["incart"] = [], [], []
            for seed in SEEDS:
                ck = torch.load(ckpt_dir / rk / f"seed_{seed}.pt", map_location=device, weights_only=False)
                mod = build_model(mkey).to(device).eval()
                mod.load_state_dict(ck["state_dict"])
                if hasattr(mod, "switch_to_deploy"):
                    mod.switch_to_deploy()
                pd2, prd2 = predict_batched(mod, ds2_te["wave"], d2_r, device)
                psv, prsv = predict_batched(mod, svdb_ex["wave"], sv_r, device)
                pin, prin = predict_batched(mod, inc_ex["wave"], in_r, device)
                preds_d2[rk].append(pd2)
                preds_sv[rk].append(psv)
                preds_in[rk].append(pin)
                if rk == "morphorrnet":
                    probs_ours["ds2"].append(prd2)
                    probs_ours["svdb"].append(prsv)
                    probs_ours["incart"].append(prin)
                del mod
            torch.cuda.empty_cache()

        # 2. DS2_strict excluding Record 232 (20 strictly unseen subjects: excl. 202 & 232)
        mask_s21 = ds2_te["record_id"] != "202"
        mask_s20 = (ds2_te["record_id"] != "202") & (ds2_te["record_id"] != "232")
        strict20_summary = {}
        print(f"\n--- Step 2: DS2_strict Excluding Record 232 (20 Unseen Subjects, {int(mask_s20.sum())} beats) ---", flush=True)
        for rk in MAIN7:
            nsv_l, mac4_l, acc_l, sf1_l = [], [], [], []
            yt = ds2_te["label"][mask_s20]
            for pr in preds_d2[rk]:
                yp = pr[mask_s20]
                f1s = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0) * 100.0
                nsv_l.append(float(np.mean(f1s[:3])))
                mac4_l.append(float(np.mean(f1s)))
                acc_l.append(float(np.mean(yt == yp)) * 100.0)
                sf1_l.append(float(f1s[1]))
            strict20_summary[rk] = {
                "NSV_F1_mean": round(float(np.mean(nsv_l)), 2),
                "NSV_F1_std": round(float(np.std(nsv_l, ddof=1)), 2),
                "MacroF1_4_mean": round(float(np.mean(mac4_l)), 2),
                "MacroF1_4_std": round(float(np.std(mac4_l, ddof=1)), 2),
                "Acc_mean": round(float(np.mean(acc_l)), 2),
                "Acc_std": round(float(np.std(acc_l, ddof=1)), 2),
                "SVEB_F1_mean": round(float(np.mean(sf1_l)), 2),
                "SVEB_F1_std": round(float(np.std(sf1_l, ddof=1)), 2),
            }
            print(f"  {rk:18s}: NSV={strict20_summary[rk]['NSV_F1_mean']:.2f}±{strict20_summary[rk]['NSV_F1_std']:.2f}% | Acc={strict20_summary[rk]['Acc_mean']:.2f}%", flush=True)

        # 3. 20,000-replicate cluster paired bootstrap + Holm-Bonferroni
        print("\n--- Step 3: 20,000-Replicate Cluster Paired Bootstrap + Holm-Bonferroni ---", flush=True)
        boot20k = {"svdb_78rec": {}, "incart_32pat": {}, "ds2_strict21": {}, "ds2_strict20_excl232": {}}
        for rk in MAIN6 + ABLS7:
            boot20k["svdb_78rec"][rk] = cluster_paired_bootstrap(svdb_ex["label"], svdb_ex["record_id"], preds_sv["morphorrnet"], preds_sv[rk], "MacroF1_NSV", 20000, 2026)
            boot20k["incart_32pat"][rk] = cluster_paired_bootstrap(inc_ex["label"], inc_ex["patient_id"], preds_in["morphorrnet"], preds_in[rk], "MacroF1_NSV", 20000, 2026)
            if rk in MAIN6:
                boot20k["ds2_strict21"][rk] = cluster_paired_bootstrap(
                    ds2_te["label"][mask_s21], ds2_te["record_id"][mask_s21],
                    [p[mask_s21] for p in preds_d2["morphorrnet"]], [p[mask_s21] for p in preds_d2[rk]],
                    "MacroF1_NSV", 20000, 2026,
                )
                boot20k["ds2_strict20_excl232"][rk] = cluster_paired_bootstrap(
                    ds2_te["label"][mask_s20], ds2_te["record_id"][mask_s20],
                    [p[mask_s20] for p in preds_d2["morphorrnet"]], [p[mask_s20] for p in preds_d2[rk]],
                    "MacroF1_NSV", 20000, 2026,
                )
        for coh in ("svdb_78rec", "incart_32pat", "ds2_strict21", "ds2_strict20_excl232"):
            hm_m = holm_bonferroni({k: boot20k[coh][k]["p_boot_raw"] for k in MAIN6})
            for k, ph in hm_m.items():
                boot20k[coh][k]["p_holm"] = round(float(ph), 5)
            if coh in ("svdb_78rec", "incart_32pat"):
                hm_a = holm_bonferroni({k: boot20k[coh][k]["p_boot_raw"] for k in ABLS7})
                for k, ph in hm_a.items():
                    boot20k[coh][k]["p_holm_abl7"] = round(float(ph), 5)

        # 4. Load raw cohorts once for Causal Pan-Tompkins E2E + SPKI sensitivity + exact hours FP/h
        print("\n--- Step 4: Loading Raw Cohorts for 3-Cohort Causal Pan-Tompkins E2E & SPKI Sensitivity ---", flush=True)
        sv_recs = sorted([p.stem for p in (ROOT / "data/raw/svdb").glob("*.hea")])
        in_recs = sorted([p.stem for p in (ROOT / "data/raw/incartdb").glob("*.hea")])
        raw_ds2, hrs_ds2 = load_raw_cohort(ROOT / "data/raw/mitdb", DS2_RECORDS, "MLII", parse_patient=False)
        raw_svdb, hrs_svdb = load_raw_cohort(ROOT / "data/raw/svdb", sv_recs, "ECG1", parse_patient=False)
        raw_incart, hrs_incart = load_raw_cohort(ROOT / "data/raw/incartdb", in_recs, "II", parse_patient=True)

        # 4a. Clinical FP/h across operating points
        fp_per_hour = {}
        for cname, y_arr, p_list, hrs in [
            ("svdb", svdb_ex["label"], probs_ours["svdb"], hrs_svdb),
            ("incart", inc_ex["label"], probs_ours["incart"], hrs_incart),
            ("ds2_std", ds2_te["label"], probs_ours["ds2"], hrs_ds2),
        ]:
            fp_per_hour[cname] = {"hours": hrs, "operating_points": []}
            for dz in (-0.8, -0.4, 0.0, 0.4):
                s_fph, v_fph, se_s_l, ppv_s_l, nsv_l = [], [], [], [], []
                for pr in p_list:
                    lp = np.log(np.clip(pr, 1e-12, 1.0))
                    lp[:, 1] += dz
                    yp = np.argmax(lp, axis=-1)
                    tp_s = float(np.sum((y_arr == 1) & (yp == 1)))
                    fp_s = float(np.sum((y_arr != 1) & (yp == 1)))
                    fn_s = float(np.sum((y_arr == 1) & (yp != 1)))
                    fp_v = float(np.sum((y_arr != 2) & (yp == 2)))
                    s_fph.append(fp_s / hrs)
                    v_fph.append(fp_v / hrs)
                    se_s_l.append(tp_s / max(tp_s + fn_s, 1e-8) * 100.0)
                    ppv_s_l.append(tp_s / max(tp_s + fp_s, 1e-8) * 100.0)
                    f1s = f1_score(y_arr, yp, labels=[0, 1, 2, 3], average=None, zero_division=0) * 100.0
                    nsv_l.append(float(np.mean(f1s[:3])))
                fp_per_hour[cname]["operating_points"].append({
                    "delta_z_S": dz,
                    "Se_S": round(float(np.mean(se_s_l)), 1),
                    "PPV_S": round(float(np.mean(ppv_s_l)), 1),
                    "SVEB_FP_per_h": round(float(np.mean(s_fph)), 1),
                    "VEB_FP_per_h": round(float(np.mean(v_fph)), 1),
                    "MacroF1_NSV": round(float(np.mean(nsv_l)), 2),
                })

        # 4b. SPKI percentile sensitivity
        spki_sens = {}
        for cname, raw_list in [("ds2_std", raw_ds2), ("svdb", raw_svdb), ("incart", raw_incart)]:
            spki_sens[cname] = {str(p): qrs_quality_for_pct(raw_list, float(p)) for p in (92, 96, 98)}

    # 4c. Three-Cohort Causal Pan-Tompkins E2E + DS2 NSTDB 6 dB Paired Bootstrap
    print("\n--- Step 4c: 3-Cohort Causal Pan-Tompkins E2E & Error Decomposition ---", flush=True)
    loaded_m7 = {}
    for mk in MAIN7:
        loaded_m7[mk] = []
        for seed in SEEDS:
            ck = torch.load(ckpt_dir / mk / f"seed_{seed}.pt", map_location=device, weights_only=False)
            mod = build_model(mk).to(device).eval()
            mod.load_state_dict(ck["state_dict"])
            if hasattr(mod, "switch_to_deploy"):
                mod.switch_to_deploy()
            loaded_m7[mk].append(mod)

    nstdb_streams = load_nstdb_noise_streams(ROOT / "data/raw/nstdb")
    min_len = min(len(v) for v in nstdb_streams.values())
    comp_stream = (
        nstdb_streams["em"][:min_len] / np.std(nstdb_streams["em"][:min_len])
        + nstdb_streams["ma"][:min_len] / np.std(nstdb_streams["ma"][:min_len])
        + nstdb_streams["bw"][:min_len] / np.std(nstdb_streams["bw"][:min_len])
    )
    raw_ds2_6db = [
        (rec_id, cl_id, inject_nstdb_noise(sig360, comp_stream, snr_db=6.0, offset_seed=1000 + idx_r * 37 + 6), peaks360, syms)
        for idx_r, (rec_id, cl_id, sig360, peaks360, syms) in enumerate(raw_ds2)
    ]

    causal_e2e_3cohort = {}
    for cname, raw_list, spki_p in [
        ("svdb_clean_det", raw_svdb, 96.0),
        ("incart_clean_det", raw_incart, 96.0),
        ("incart_clean_det_p92", raw_incart, 92.0),
        ("ds2_clean_det", raw_ds2, 96.0),
        ("ds2_nstdb_6db", raw_ds2_6db, 96.0),
    ]:
        all_dw, all_dr, all_ry, all_m, all_cl = [], [], [], [], []
        offset = 0
        tp_q, ref_q, det_q = 0, 0, 0
        for _, cl_id, sig360, peaks360, syms in raw_list:
            dw, dr, ry, m_slot, _ = extract_blind_detector_beats_with_pct(sig360, peaks360, syms, fs=TARGET_FS, spki_pct=spki_p)
            m_glob = np.where(m_slot >= 0, m_slot + offset, -1)
            if len(dw) > 0:
                all_dw.append(dw)
                all_dr.append(dr)
            all_ry.append(ry)
            all_m.append(m_glob)
            all_cl.extend([cl_id] * len(ry))
            tp_q += int(np.sum(m_slot >= 0))
            ref_q += len(ry)
            det_q += len(dw)
            offset += len(dw)

        W_det = np.concatenate(all_dw, axis=0)
        R_det = norm_r(np.concatenate(all_dr, axis=0))
        Y_ref = np.concatenate(all_ry, axis=0)
        M_idx = np.concatenate(all_m, axis=0)
        CL_arr = np.array(all_cl)
        matched_mask = M_idx >= 0

        q_se = round(tp_q / max(ref_q, 1) * 100.0, 2)
        q_ppv = round(tp_q / max(det_q, 1) * 100.0, 2)
        print(f"\n  [{cname}] QRS_Se={q_se:.2f}% QRS_PPV={q_ppv:.2f}% (Matched {tp_q}/{ref_q})", flush=True)

        coh_out = {"QRS_Se": q_se, "QRS_PPV": q_ppv, "models": {}, "bootstrap_20k_vs_morphorrnet": {}}
        e2e_preds_by_model = {}
        for mk in MAIN7:
            e2e_nsv, e2e_mac4, e2e_acc, mat_nsv, mat_acc = [], [], [], [], []
            e2e_preds_by_model[mk] = []
            for mod in loaded_m7[mk]:
                p_det, _ = predict_batched(mod, W_det, R_det, device)
                e2e_p = np.where(M_idx >= 0, p_det[np.maximum(M_idx, 0)], -1)
                e2e_preds_by_model[mk].append(e2e_p)
                e2e_acc.append(float(np.mean(e2e_p == Y_ref)) * 100.0)
                f1_c = []
                for c in range(4):
                    tp = float(np.sum((Y_ref == c) & (e2e_p == c)))
                    fp = float(np.sum((Y_ref != c) & (e2e_p == c)))
                    fn = float(np.sum((Y_ref == c) & (e2e_p != c)))
                    f1_c.append(2.0 * tp / max(2.0 * tp + fp + fn, 1e-8) * 100.0)
                e2e_nsv.append(float(np.mean(f1_c[:3])))
                e2e_mac4.append(float(np.mean(f1_c)))
                f1_m = f1_score(Y_ref[matched_mask], e2e_p[matched_mask], labels=[0, 1, 2, 3], average=None, zero_division=0) * 100.0
                mat_nsv.append(float(np.mean(f1_m[:3])))
                mat_acc.append(float(np.mean(Y_ref[matched_mask] == e2e_p[matched_mask])) * 100.0)
            coh_out["models"][mk] = {
                "E2E_NSV_mean": round(float(np.mean(e2e_nsv)), 2),
                "E2E_NSV_std": round(float(np.std(e2e_nsv, ddof=1)), 2),
                "E2E_Mac4_mean": round(float(np.mean(e2e_mac4)), 2),
                "E2E_Acc_mean": round(float(np.mean(e2e_acc)), 2),
                "E2E_Acc_std": round(float(np.std(e2e_acc, ddof=1)), 2),
                "Matched_NSV_mean": round(float(np.mean(mat_nsv)), 2),
                "Matched_NSV_std": round(float(np.std(mat_nsv, ddof=1)), 2),
                "Matched_Acc_mean": round(float(np.mean(mat_acc)), 2),
            }
            m = coh_out["models"][mk]
            print(
                f"    {mk:18s}: E2E_NSV={m['E2E_NSV_mean']:5.2f}±{m['E2E_NSV_std']:4.2f}% | "
                f"Matched_NSV={m['Matched_NSV_mean']:5.2f}±{m['Matched_NSV_std']:4.2f}% | "
                f"E2E_Acc={m['E2E_Acc_mean']:5.2f}±{m['E2E_Acc_std']:4.2f}%",
                flush=True,
            )

        for mk in MAIN6:
            coh_out["bootstrap_20k_vs_morphorrnet"][mk] = cluster_paired_bootstrap_e2e(
                Y_ref, CL_arr, e2e_preds_by_model["morphorrnet"], e2e_preds_by_model[mk], n_boot=20000, seed=2026
            )
        hm_e = holm_bonferroni({k: coh_out["bootstrap_20k_vs_morphorrnet"][k]["p_boot_raw"] for k in MAIN6})
        for k, ph in hm_e.items():
            coh_out["bootstrap_20k_vs_morphorrnet"][k]["p_holm"] = round(float(ph), 5)
        b_tiny = coh_out["bootstrap_20k_vs_morphorrnet"]["tinycnn_mm"]
        print(f"    [Boot20k E2E vs TinyCNN-MM]: d_boot={b_tiny['boot_mean_diff']:+.2f} [{b_tiny['ci95_low']:+.2f}, {b_tiny['ci95_high']:+.2f}] p_raw={b_tiny['p_boot_raw']:.5f} p_holm={b_tiny['p_holm']:.5f}", flush=True)
        causal_e2e_3cohort[cname] = coh_out

    audit_payload = {
        "ds2_strict20_excl232": strict20_summary,
        "bootstrap_20k": boot20k,
        "clinical_fp_per_hour": fp_per_hour,
        "spki_percentile_sensitivity": spki_sens,
        "causal_pantompkins_e2e_3cohort": causal_e2e_3cohort,
    }
    audit_path = out_dir / "v42_reviewer_audit.json"
    audit_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    master_path = out_dir / "all_results_v4.json"
    master = json.loads(master_path.read_text(encoding="utf-8"))
    master["v42_reviewer_audit"] = audit_payload
    master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n=== Saved V4.2 Audit -> {audit_path} & updated {master_path} ===", flush=True)


if __name__ == "__main__":
    main()
