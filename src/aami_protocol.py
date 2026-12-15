"""
Deterministic AAMI EC57 Inter-Patient Protocol for ECG Arrhythmia Classification.

Follows the gold-standard patient-independent split of de Chazal et al. (IEEE TBME, 2004):
- Paced records excluded per AAMI EC57: 102, 104, 107, 217
- DS1 (22 patient records, Training/Validation):
  101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
  124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230
- DS2 (22 completely unseen patient records, Hold-out Test):
  100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
  212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234

External Zero-Shot Cross-Database Cohort:
- MIT-BIH Supraventricular Arrhythmia Database (SVDB, PhysioNet `svdb`):
  78 half-hour two-lead Holter recordings originally sampled at 128 Hz,
  resampled via polyphase bandlimited interpolation to 360 Hz.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

# Official de Chazal (2004) Inter-Patient DS1 / DS2 record lists
DS1_RECORDS: List[str] = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
]

DS2_RECORDS: List[str] = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
]

# Patient-level validation split inside DS1 (4 records held out strictly at patient level
# preserving all 4 AAMI classes in both DS1_train and DS1_val; DS2 is NEVER touched until final test)
DS1_VAL_RECORDS: List[str] = ["114", "118", "124", "223"]
DS1_TRAIN_RECORDS: List[str] = [r for r in DS1_RECORDS if r not in DS1_VAL_RECORDS]

# Standard AAMI EC57 4-class physiological heartbeat mapping (N, SVEB, VEB, F)
# Note: Unclassifiable/paced class Q contains only 8 beats in DS1 and 7 beats in DS2
# (~0.015% of total beats) and is excluded following standard 4-class AAMI inter-patient benchmarks;
# we also log full counts in the deterministic manifest for transparency.
AAMI_MAP_4CLASS: Dict[str, int] = {
    # Class 0: N (Normal & bundle branch block / escape beats per AAMI EC57)
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    # Class 1: SVEB (Supraventricular ectopic beats)
    "A": 1, "a": 1, "J": 1, "S": 1,
    # Class 2: VEB (Ventricular ectopic beats)
    "V": 2, "E": 2,
    # Class 3: F (Fusion of ventricular and normal beat)
    "F": 3,
}

CLASS_NAMES: List[str] = ["N", "SVEB", "VEB", "F"]

TARGET_FS: int = 360
PRE_SAMPLES: int = 108    # 300 ms before R-peak at 360 Hz
POST_SAMPLES: int = 148   # ~411 ms after R-peak at 360 Hz -> total 256 samples (power of 2 for FFT)
WINDOW_LEN: int = PRE_SAMPLES + POST_SAMPLES  # 256 samples (~0.711 s)
RHYTHM_DIM: int = 8


def bandpass_denoise(sig: np.ndarray, fs: int = TARGET_FS) -> np.ndarray:
    """Strictly causal forward-only 3rd-order Butterworth bandpass IIR filter (0.5 - 45 Hz; 3 biquads = 24-byte state)."""
    nyq = 0.5 * fs
    sos = butter(3, [0.5 / nyq, 45.0 / nyq], btype="band", output="sos")
    return sosfilt(sos, sig.astype(np.float64)).astype(np.float32)


def zscore_beat(w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-beat zero-mean unit-variance normalization for amplitude invariance across leads/patients."""
    mu = float(np.mean(w))
    sd = float(np.std(w))
    return ((w - mu) / max(sd, eps)).astype(np.float32)


def extract_record_beats(
    signal_1d: np.ndarray,
    r_peaks: np.ndarray,
    symbols: List[str],
    orig_fs: int,
    record_id: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, int]]:
    """
    Extract beat morphology + causal beat-difference channel + causal 8-D relative RR rhythm descriptor.

    Returns:
        waveforms: (M, 2, 256) float32 -> Channel 0: normalized current beat x_i(t);
                                          Channel 1: template-free morphological delta x_i(t) - x_{i-1}(t)
        rhythm:    (M, 8) float32      -> Causal patient-adaptive relative RR descriptors (strictly no future leakage
                                          beyond the immediate post-beat RR_{i+1} standard in 1-beat delayed Holter/wearable buffers)
        labels:    (M,) int64          -> AAMI 4-class index
        rec_ids:   list of record_id strings of length M
        stats:     dict of raw/kept/skipped counts
    """
    if orig_fs != TARGET_FS:
        # Exact rational resampling (e.g., 128 Hz -> 360 Hz via up=45, down=16)
        from math import gcd
        g = gcd(TARGET_FS, orig_fs)
        up, down = TARGET_FS // g, orig_fs // g
        sig = resample_poly(signal_1d.astype(np.float64), up, down).astype(np.float32)
        peaks = np.round(r_peaks.astype(np.float64) * (TARGET_FS / float(orig_fs))).astype(np.int64)
    else:
        sig = signal_1d.astype(np.float32)
        peaks = r_peaks.astype(np.int64)

    sig = bandpass_denoise(sig, fs=TARGET_FS)
    n_samples = len(sig)

    # Filter to valid physiological beat annotations (all QRS annotations for accurate RR intervals)
    valid_qrs_syms = set(AAMI_MAP_4CLASS.keys()) | {"/", "f", "Q"}
    qrs_mask = [s in valid_qrs_syms for s in symbols]
    qrs_peaks = peaks[qrs_mask]
    qrs_syms = [s for s, m in zip(symbols, qrs_mask) if m]

    waveforms_list: List[np.ndarray] = []
    rhythm_list: List[np.ndarray] = []
    labels_list: List[int] = []
    rec_list: List[str] = []

    skipped_q = 0
    skipped_boundary = 0
    prev_norm_wave: np.ndarray | None = None

    # Precompute RR intervals in seconds (clipped to physiological range [0.20, 2.50] s)
    rr_sec = np.diff(qrs_peaks).astype(np.float64) / float(TARGET_FS)
    rr_sec = np.clip(rr_sec, 0.20, 2.50)

    for idx in range(len(qrs_peaks)):
        pk = int(qrs_peaks[idx])
        sym = qrs_syms[idx]

        # Need at least 1 preceding and 1 succeeding beat for RR_pre and RR_post, plus window bounds
        if idx == 0 or idx >= len(qrs_peaks) - 1:
            skipped_boundary += 1
            continue
        if pk - PRE_SAMPLES < 0 or pk + POST_SAMPLES > n_samples:
            skipped_boundary += 1
            continue

        cur_raw = sig[pk - PRE_SAMPLES : pk + POST_SAMPLES]
        cur_wave = zscore_beat(cur_raw)

        # Previous beat waveform for patient-specific baseline cancellation
        prev_pk = int(qrs_peaks[idx - 1])
        if prev_pk - PRE_SAMPLES >= 0 and prev_pk + POST_SAMPLES <= n_samples:
            prev_wave = zscore_beat(sig[prev_pk - PRE_SAMPLES : prev_pk + POST_SAMPLES])
        elif prev_norm_wave is not None:
            prev_wave = prev_norm_wave
        else:
            prev_wave = cur_wave
        prev_norm_wave = cur_wave

        if sym not in AAMI_MAP_4CLASS:
            skipped_q += 1
            continue

        delta_wave = (cur_wave - prev_wave).astype(np.float32)
        two_ch = np.stack([cur_wave, delta_wave], axis=0)  # (2, 256)

        # Causal local RR baseline (up to 10 preceding RR intervals ending at idx-1)
        rr_pre = float(rr_sec[idx - 1])
        rr_post = float(rr_sec[idx])
        hist_start = max(0, idx - 10)
        local_rr_hist = rr_sec[hist_start:idx]
        mean_rr_10 = float(np.mean(local_rr_hist))
        std_rr_10 = float(np.std(local_rr_hist)) if len(local_rr_hist) > 1 else 0.0

        hist_start_50 = max(0, idx - 50)
        mean_rr_50 = float(np.mean(rr_sec[hist_start_50:idx]))

        # 8-D strictly causal/1-beat-lookahead relative rhythm feature vector (scale-free ratios!)
        r_feat = np.array(
            [
                rr_pre / max(mean_rr_10, 1e-4) - 1.0,          # 0: pre-RR deviation vs 10-beat local mean
                rr_post / max(mean_rr_10, 1e-4) - 1.0,         # 1: post-RR compensatory pause vs 10-beat mean
                rr_post / max(rr_pre, 1e-4) - 1.0,             # 2: immediate post/pre coupling ratio
                rr_pre / max(mean_rr_50, 1e-4) - 1.0,          # 3: pre-RR deviation vs 50-beat medium baseline
                rr_post / max(mean_rr_50, 1e-4) - 1.0,         # 4: post-RR deviation vs 50-beat medium baseline
                std_rr_10 / max(mean_rr_10, 1e-4),             # 5: local coefficient of RR variation (AF/arrhythmia cue)
                (rr_pre - mean_rr_10),                         # 6: signed pre-RR delta in seconds
                (rr_post - rr_pre),                            # 7: signed compensatory delta in seconds
            ],
            dtype=np.float32,
        )

        waveforms_list.append(two_ch)
        rhythm_list.append(r_feat)
        labels_list.append(AAMI_MAP_4CLASS[sym])
        rec_list.append(record_id)

    if len(waveforms_list) == 0:
        return (
            np.zeros((0, 2, WINDOW_LEN), dtype=np.float32),
            np.zeros((0, RHYTHM_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            [],
            {"total_qrs": len(qrs_peaks), "kept": 0, "skipped_q": skipped_q, "skipped_boundary": skipped_boundary},
        )

    return (
        np.stack(waveforms_list, axis=0),
        np.stack(rhythm_list, axis=0),
        np.array(labels_list, dtype=np.int64),
        rec_list,
        {
            "total_qrs": len(qrs_peaks),
            "kept": len(labels_list),
            "skipped_q": skipped_q,
            "skipped_boundary": skipped_boundary,
        },
    )


def sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()
