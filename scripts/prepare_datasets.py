"""
Download official PhysioNet databases (`mitdb` and `svdb`), verify zero patient overlap,
extract deterministic AAMI EC57 inter-patient splits, and emit SHA-256 hash manifest.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aami_protocol import (
    CLASS_NAMES,
    DS1_RECORDS,
    DS1_TRAIN_RECORDS,
    DS1_VAL_RECORDS,
    DS2_RECORDS,
    extract_record_beats,
    sha256_arrays,
)


def download_physionet_records(db_name: str, records: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [r for r in records if not (out_dir / f"{r}.hea").exists() or not (out_dir / f"{r}.atr").exists()]
    if not missing:
        print(f"[{db_name}] All {len(records)} records already cached in {out_dir}")
        return
    print(f"[{db_name}] Downloading {len(missing)}/{len(records)} records from PhysioNet -> {out_dir} ...")
    wfdb.dl_database(db_name, dl_dir=str(out_dir), records=missing)
    print(f"[{db_name}] Download complete.")


def process_record_list(db_dir: Path, records: list[str], lead_idx: int = 0) -> dict:
    waves, rhythms, labels, rec_ids = [], [], [], []
    per_record_stats = {}
    for rec in records:
        rec_path = str(db_dir / rec)
        record = wfdb.rdrecord(rec_path)
        ann = wfdb.rdann(rec_path, "atr")
        # Primary lead: MLII on MIT-BIH (channel 0 for all 44 DS1/DS2 records except 114 where MLII is ch 1!)
        ch = lead_idx
        if hasattr(record, "sig_name") and record.sig_name:
            if "MLII" in record.sig_name:
                ch = record.sig_name.index("MLII")
        sig_1d = record.p_signal[:, ch]
        # Replace any rare NaNs with linear interpolation / 0
        if np.isnan(sig_1d).any():
            nans = np.isnan(sig_1d)
            sig_1d[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), sig_1d[~nans])

        w, r, y, rlist, st = extract_record_beats(
            signal_1d=sig_1d,
            r_peaks=ann.sample,
            symbols=ann.symbol,
            orig_fs=int(record.fs),
            record_id=rec,
        )
        per_record_stats[rec] = st
        if len(y) > 0:
            waves.append(w)
            rhythms.append(r)
            labels.append(y)
            rec_ids.extend(rlist)

    W = np.concatenate(waves, axis=0)
    R = np.concatenate(rhythms, axis=0)
    Y = np.concatenate(labels, axis=0)
    rec_arr = np.array(rec_ids)
    return {
        "wave": W,
        "rhythm": R,
        "label": Y,
        "record_id": rec_arr,
        "per_record_stats": per_record_stats,
    }


def class_distribution(y: np.ndarray) -> dict:
    counts = {CLASS_NAMES[c]: int(np.sum(y == c)) for c in range(len(CLASS_NAMES))}
    counts["total"] = int(len(y))
    return counts


def main() -> None:
    # 1. Strict patient-disjointness assertions
    assert set(DS1_RECORDS).isdisjoint(set(DS2_RECORDS)), "FATAL: Patient overlap between DS1 and DS2!"
    assert set(DS1_TRAIN_RECORDS).isdisjoint(set(DS1_VAL_RECORDS)), "FATAL: Patient overlap between DS1_train and DS1_val!"
    assert set(DS1_TRAIN_RECORDS) | set(DS1_VAL_RECORDS) == set(DS1_RECORDS)

    raw_mit = ROOT / "data" / "raw" / "mitdb"
    raw_svdb = ROOT / "data" / "raw" / "svdb"
    proc_dir = ROOT / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    all_mit_records = sorted(DS1_RECORDS + DS2_RECORDS)
    download_physionet_records("mitdb", all_mit_records, raw_mit)

    cached_svdb = sorted([p.stem for p in raw_svdb.glob("*.hea")])
    if len(cached_svdb) == 78:
        svdb_records = cached_svdb
    else:
        svdb_records = wfdb.get_record_list("svdb")
    download_physionet_records("svdb", svdb_records, raw_svdb)

    print("Extracting MIT-BIH DS1_train (18 patients), DS1_val (4 patients), DS2_test (22 patients)...")
    ds1_train = process_record_list(raw_mit, DS1_TRAIN_RECORDS)
    ds1_val = process_record_list(raw_mit, DS1_VAL_RECORDS)
    ds2_test = process_record_list(raw_mit, DS2_RECORDS)

    print(f"Extracting external zero-shot cohort SVDB ({len(svdb_records)} patients, 128Hz->360Hz)...")
    svdb_ext = process_record_list(raw_svdb, svdb_records)

    # Save compressed tensors
    splits = {
        "ds1_train": ds1_train,
        "ds1_val": ds1_val,
        "ds2_test": ds2_test,
        "svdb_ext": svdb_ext,
    }
    manifest = {
        "protocol": "AAMI EC57 Inter-Patient (de Chazal et al., 2004) + External Zero-Shot SVDB",
        "window_samples": 256,
        "sampling_rate_hz": 360,
        "classes": CLASS_NAMES,
        "patient_disjoint_verified": True,
        "splits": {},
    }

    for name, d in splits.items():
        out_npz = proc_dir / f"{name}.npz"
        np.savez_compressed(
            out_npz,
            wave=d["wave"],
            rhythm=d["rhythm"],
            label=d["label"],
            record_id=d["record_id"],
        )
        digest = sha256_arrays(d["wave"], d["rhythm"], d["label"])
        dist = class_distribution(d["label"])
        manifest["splits"][name] = {
            "num_patients": int(len(np.unique(d["record_id"]))),
            "patient_records": sorted(list(set(d["record_id"].tolist()))),
            "class_counts": dist,
            "sha256": digest,
        }
        print(f"  [{name}] patients={manifest['splits'][name]['num_patients']} | counts={dist} | sha256={digest[:16]}...")

    manifest_path = proc_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved deterministic manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
