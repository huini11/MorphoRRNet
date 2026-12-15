"""
Download official PhysioNet St. Petersburg INCART 12-Lead Arrhythmia Database (`incartdb`,
75 half-hour 257 Hz recordings from 32 unique patients), extract Lead II under the identical
strictly causal forward-only Butterworth `sosfilt` pipeline (resampled 257 Hz -> 360 Hz),
parse official patient IDs from `.hea` headers for exact 32-patient cluster bootstrap,
and save `data/processed/incart_ext.npz` + update `data/processed/data_manifest.json`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aami_protocol import CLASS_NAMES, extract_record_beats, sha256_arrays


def parse_incart_patient_id(hea_path: Path, rec_id: str) -> str:
    """Extract official patient cluster ID from INCART `.hea` comments (e.g. `#patient 1`)."""
    txt = hea_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"patient\s+(\d+)", txt, flags=re.IGNORECASE)
    if m:
        return f"P{int(m.group(1)):02d}"
    return rec_id


def main() -> None:
    raw_incart = ROOT / "data" / "raw" / "incartdb"
    raw_incart.mkdir(parents=True, exist_ok=True)

    cached = sorted([p.stem for p in raw_incart.glob("*.hea")])
    if len(cached) == 75:
        records = cached
        print(f"[incartdb] All 75 records already cached in {raw_incart}")
    else:
        records = wfdb.get_record_list("incartdb")
        missing = [r for r in records if not (raw_incart / f"{r}.hea").exists() or not (raw_incart / f"{r}.atr").exists() or not (raw_incart / f"{r}.dat").exists()]
        if missing:
            print(f"[incartdb] Downloading {len(missing)}/{len(records)} records from PhysioNet -> {raw_incart} ...", flush=True)
            wfdb.dl_database("incartdb", dl_dir=str(raw_incart), records=missing)
            print("[incartdb] Download complete.", flush=True)

    waves, rhythms, labels, rec_ids, pat_ids = [], [], [], [], []
    rec_to_pat = {}
    lead_used = set()

    for rec in records:
        rec_path = str(raw_incart / rec)
        record = wfdb.rdrecord(rec_path)
        ann = wfdb.rdann(rec_path, "atr")
        pat_id = parse_incart_patient_id(raw_incart / f"{rec}.hea", rec)
        rec_to_pat[rec] = pat_id

        # Select standard Lead II ("II") matching MIT-BIH MLII orientation
        ch = 1
        if hasattr(record, "sig_name") and record.sig_name:
            if "II" in record.sig_name:
                ch = record.sig_name.index("II")
            elif "MLII" in record.sig_name:
                ch = record.sig_name.index("MLII")
            lead_used.add(record.sig_name[ch])

        sig_1d = record.p_signal[:, ch].astype(np.float64)
        if np.isnan(sig_1d).any():
            nans = np.isnan(sig_1d)
            sig_1d[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), sig_1d[~nans])

        w, r, y, rlist, _ = extract_record_beats(
            signal_1d=sig_1d,
            r_peaks=ann.sample,
            symbols=ann.symbol,
            orig_fs=int(record.fs),
            record_id=rec,
        )
        if len(y) > 0:
            waves.append(w)
            rhythms.append(r)
            labels.append(y)
            rec_ids.extend(rlist)
            pat_ids.extend([pat_id] * len(y))

    W = np.concatenate(waves, axis=0)
    R = np.concatenate(rhythms, axis=0)
    Y = np.concatenate(labels, axis=0)
    rec_arr = np.array(rec_ids)
    pat_arr = np.array(pat_ids)

    proc_dir = ROOT / "data" / "processed"
    out_npz = proc_dir / "incart_ext.npz"
    np.savez_compressed(out_npz, wave=W, rhythm=R, label=Y, record_id=rec_arr, patient_id=pat_arr)

    digest = sha256_arrays(W, R, Y)
    dist = {CLASS_NAMES[c]: int(np.sum(Y == c)) for c in range(len(CLASS_NAMES))}
    dist["total"] = int(len(Y))
    unique_pats = sorted(set(pat_arr.tolist()))
    print(f"[incart_ext] leads={sorted(lead_used)} | recs={len(records)} | unique_patients={len(unique_pats)} | counts={dist} | sha256={digest[:16]}...")

    manifest_path = proc_dir / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["protocol"] = "AAMI EC57 Inter-Patient (de Chazal et al., 2004) + Dual External Zero-Shot (SVDB + INCART)"
    manifest["splits"]["incart_ext"] = {
        "num_recordings": len(records),
        "num_unique_patients": len(unique_pats),
        "leads": sorted(lead_used),
        "patient_records": records,
        "record_to_patient": rec_to_pat,
        "class_counts": dist,
        "sha256": digest,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Updated deterministic manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
