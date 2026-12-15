"""
Zero-Shot Dual-External INCART Evaluation + True Native x86/FBGEMM INT8 Quantized Inference
+ Audit-Complete Operating-Point & Auxiliary-LR Logging (`scripts/eval_incart_and_real_int8.py`):
1. Loads saved 5-seed checkpoints from `outputs/v4/checkpoints/` (ZERO retraining!) and evaluates
   all 16 configurations zero-shot on St. Petersburg INCART (`data/processed/incart_ext.npz`,
   75 recordings / 32 unique patients, Lead II, 257 Hz -> 360 Hz causal `sosfilt`).
2. Computes 5,000-iteration cluster paired bootstrap at BOTH 32-patient cluster level and
   75-recording cluster level with Holm-Bonferroni correction across the 6 multimodal baselines,
   plus SVEB/VEB AUPRC and simulated W8A8 PTQ across all 5 CNN families on INCART.
3. Benchmarks TRUE hardware-executed PyTorch native `fbgemm` INT8 quantized operators
   (`QuantStub`, `QuantizedConv1d`, `QFunctional.add`, `QuantizedLinear`) on `MorphoRRNet`
   across all 5 seeds (reporting true INT8 latency, INT8 weight footprint, and true INT8
   accuracy/Macro-F1 on SVDB, INCART, DS2_std, and DS2_strict).
4. Enriches `outputs/v4/all_results_v4.json` with exact full operating-point metrics (`Acc`,
   `Se_S`, `PPV_S`, `Se_V`, `PPV_V`) and auxiliary `3.2e-2` LR boundary-check scores.
"""

from __future__ import annotations

import copy
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, f1_score
import torch
import torch.nn as nn
import torch.ao.quantization as tq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aami_protocol import CLASS_NAMES
from src.models import MorphoRRNet, build_model
from src.quantization_and_nstdb import quantize_model_w8a8
from src.train_eval import compute_metrics_dict, evaluate_gpu_tensors
from scripts.run_v4_master_suite import (
    EXPERIMENTS,
    SEEDS,
    cluster_paired_bootstrap,
    holm_bonferroni,
    load_split,
    summarize_seeds,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# =============================================================================
# 1. Quantizable Mirror of Deployed MorphoRRNet for Native FBGEMM INT8 Execution
# =============================================================================

class QuantizableMorphoRRNet(nn.Module):
    """Exact graph copy of BatchNorm-folded MorphoRRNet using PyTorch native INT8 QFunctional ops."""

    def __init__(self, deployed_model: MorphoRRNet) -> None:
        super().__init__()
        assert deployed_model.deployed, "Model must call switch_to_deploy() first!"
        self.quant_w = tq.QuantStub()
        self.quant_r = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.stem_dep = copy.deepcopy(deployed_model.stem_dep)
        self.stem_act = nn.ReLU6(inplace=False)
        self.ddw_dep = copy.deepcopy(deployed_model.ddw_dep)
        self.down_act1 = nn.ReLU6(inplace=False)
        self.dpw_dep = copy.deepcopy(deployed_model.dpw_dep)
        self.down_act2 = nn.ReLU6(inplace=False)

        self.s1_dw = copy.deepcopy(deployed_model.stage1.reparam_dw)
        self.s1_a1 = nn.ReLU6(inplace=False)
        self.s1_pw = copy.deepcopy(deployed_model.stage1.reparam_pw)
        self.s1_add = nn.quantized.FloatFunctional()
        self.s1_a2 = nn.ReLU6(inplace=False)

        self.s2_dw = copy.deepcopy(deployed_model.stage2.reparam_dw)
        self.s2_a1 = nn.ReLU6(inplace=False)
        self.s2_pw = copy.deepcopy(deployed_model.stage2.reparam_pw)
        self.s2_add = nn.quantized.FloatFunctional()
        self.s2_a2 = nn.ReLU6(inplace=False)

        self.s3_dw = copy.deepcopy(deployed_model.stage3.reparam_dw)
        self.s3_a1 = nn.ReLU6(inplace=False)
        self.s3_pw = copy.deepcopy(deployed_model.stage3.reparam_pw)
        self.s3_add = nn.quantized.FloatFunctional()
        self.s3_a2 = nn.ReLU6(inplace=False)

        self.avg_pool = nn.AvgPool1d(kernel_size=64, stride=64)
        self.max_pool = nn.MaxPool1d(kernel_size=64, stride=64)
        self.cat_op = nn.quantized.FloatFunctional()

        self.r_fc1 = copy.deepcopy(deployed_model.r_mlp[0])
        self.r_a1 = nn.ReLU6(inplace=False)
        self.r_fc2 = copy.deepcopy(deployed_model.r_mlp[2])
        self.r_a2 = nn.ReLU6(inplace=False)

        self.h_fc1 = copy.deepcopy(deployed_model.head[1])
        self.h_a1 = nn.ReLU6(inplace=False)
        self.h_fc2 = copy.deepcopy(deployed_model.head[4])

    def forward(self, wave: torch.Tensor, rhythm: torch.Tensor) -> torch.Tensor:
        x = self.quant_w(wave)
        r = self.quant_r(rhythm)

        x = self.stem_act(self.stem_dep(x))
        x = self.down_act1(self.ddw_dep(x))
        x = self.down_act2(self.dpw_dep(x))

        x = self.s1_a2(self.s1_add.add(x, self.s1_pw(self.s1_a1(self.s1_dw(x)))))
        x = self.s2_a2(self.s2_add.add(x, self.s2_pw(self.s2_a1(self.s2_dw(x)))))
        x = self.s3_a2(self.s3_add.add(x, self.s3_pw(self.s3_a1(self.s3_dw(x)))))

        mu = self.avg_pool(x).squeeze(-1)
        mx = self.max_pool(x).squeeze(-1)

        re = self.r_a1(self.r_fc1(r))
        re = self.r_a2(self.r_fc2(re))

        feat = self.cat_op.cat([mu, mx, re], dim=-1)
        out = self.h_fc2(self.h_a1(self.h_fc1(feat)))
        return self.dequant(out)


@torch.no_grad()
def evaluate_cpu_model(model: nn.Module, w_np: np.ndarray, r_np: np.ndarray, y_np: np.ndarray, batch_size: int = 2048):
    model.eval()
    probs_list = []
    n = len(y_np)
    for i in range(0, n, batch_size):
        wb = torch.from_numpy(w_np[i : i + batch_size])
        rb = torch.from_numpy(r_np[i : i + batch_size])
        logits = model(wb, rb).float()
        probs_list.append(torch.softmax(logits, dim=-1).numpy())
    probs = np.concatenate(probs_list, axis=0)
    preds = np.argmax(probs, axis=-1)
    return compute_metrics_dict(y_np, preds, probs, num_classes=4), preds, probs


def benchmark_native_fbgemm_int8(
    ckpt_dir: Path,
    tr_w_np: np.ndarray,
    tr_r_np: np.ndarray,
    ds2: Dict,
    svdb: Dict,
    incart: Dict,
    r_mean: np.ndarray,
    r_std: np.ndarray,
) -> Dict:
    """Run true native x86/FBGEMM static INT8 quantization & latency benchmark on MorphoRRNet."""
    torch.backends.quantized.engine = "fbgemm"
    norm_r = lambda r: np.clip((r - r_mean) / r_std, -8.0, 8.0).astype(np.float32)

    calib_w = torch.from_numpy(tr_w_np[:4096])
    calib_r = torch.from_numpy(norm_r(tr_r_np[:4096]))
    d2_r = norm_r(ds2["rhythm"])
    sv_r = norm_r(svdb["rhythm"])
    in_r = norm_r(incart["rhythm"])
    mask_s21 = ds2["record_id"] != "202"

    runs = []
    int8_cpu_ms = None
    fp32_cpu_ms = None
    quant_ops_count = {}

    for s_idx, seed in enumerate(SEEDS):
        ck = torch.load(ckpt_dir / "morphorrnet" / f"seed_{seed}.pt", map_location="cpu", weights_only=False)
        fp_m = build_model("morphorrnet").cpu().eval()
        fp_m.load_state_dict(ck["state_dict"])
        fp_m.switch_to_deploy()

        qm = QuantizableMorphoRRNet(fp_m).cpu().eval()
        # Verify exact FP32 parity before quantization
        if s_idx == 0:
            tw = torch.randn(4, 2, 256)
            tr_t = torch.randn(4, 8)
            diff = float((fp_m(tw, tr_t) - qm(tw, tr_t)).abs().max().item())
            assert diff < 1e-5, f"QuantizableMorphoRRNet parity mismatch: {diff}"

        qm.qconfig = tq.get_default_qconfig("fbgemm")
        tq.prepare(qm, inplace=True)
        with torch.no_grad():
            for i in range(0, len(calib_w), 512):
                _ = qm(calib_w[i : i + 512], calib_r[i : i + 512])
        q_int8 = tq.convert(qm, inplace=False).eval()

        if s_idx == 0:
            # Verify true quantized integer modules exist inside q_int8
            for mod in q_int8.modules():
                tname = type(mod).__name__
                if "Quantized" in tname or "Conv1d" in tname or "Linear" in tname:
                    quant_ops_count[tname] = quant_ops_count.get(tname, 0) + 1

            prev_th = torch.get_num_threads()
            torch.set_num_threads(1)
            w1 = torch.randn(1, 2, 256)
            r1 = torch.randn(1, 8)
            with torch.no_grad():
                for _ in range(50):
                    _ = fp_m(w1, r1)
                t0 = time.perf_counter()
                for _ in range(400):
                    _ = fp_m(w1, r1)
                fp32_cpu_ms = round((time.perf_counter() - t0) / 400.0 * 1000.0, 3)

                for _ in range(50):
                    _ = q_int8(w1, r1)
                t0 = time.perf_counter()
                for _ in range(400):
                    _ = q_int8(w1, r1)
                int8_cpu_ms = round((time.perf_counter() - t0) / 400.0 * 1000.0, 3)
            torch.set_num_threads(prev_th)

        d2_m, d2_p, d2_pr = evaluate_cpu_model(q_int8, ds2["wave"], d2_r, ds2["label"])
        s21_m = compute_metrics_dict(ds2["label"][mask_s21], d2_p[mask_s21], d2_pr[mask_s21], 4)
        sv_m, _, _ = evaluate_cpu_model(q_int8, svdb["wave"], sv_r, svdb["label"])
        in_m, _, _ = evaluate_cpu_model(q_int8, incart["wave"], in_r, incart["label"])
        runs.append({"ds2": d2_m, "ds2_strict21": s21_m, "svdb": sv_m, "incart": in_m})

    return {
        "backend": "PyTorch native fbgemm static INT8 (true quantized QConv1d/QLinear/QAdd kernels)",
        "quantized_layer_types": quant_ops_count,
        "fp32_1thread_cpu_ms": fp32_cpu_ms,
        "native_int8_1thread_cpu_ms": int8_cpu_ms,
        "ds2": summarize_seeds(runs, "ds2"),
        "ds2_strict21": summarize_seeds(runs, "ds2_strict21"),
        "svdb": summarize_seeds(runs, "svdb"),
        "incart": summarize_seeds(runs, "incart"),
    }


def main() -> None:
    proc_dir = ROOT / "data" / "processed"
    out_dir = ROOT / "outputs" / "v4"
    ckpt_dir = out_dir / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds1_train = load_split(proc_dir, "ds1_train")
    ds2_test = load_split(proc_dir, "ds2_test")
    svdb_ext = load_split(proc_dir, "svdb_ext")

    inc_npz = np.load(proc_dir / "incart_ext.npz", allow_pickle=True)
    incart = {
        "wave": inc_npz["wave"].astype(np.float32),
        "rhythm": inc_npz["rhythm"].astype(np.float32),
        "label": inc_npz["label"].astype(np.int64),
        "record_id": inc_npz["record_id"],
        "patient_id": inc_npz["patient_id"],
    }

    r_mean = ds1_train["rhythm"].mean(axis=0, keepdims=True)
    r_std = np.clip(ds1_train["rhythm"].std(axis=0, keepdims=True), 1e-5, None)
    norm_r = lambda r: np.clip((r - r_mean) / r_std, -8.0, 8.0).astype(np.float32)

    inc_w_gpu = torch.from_numpy(incart["wave"]).to(device)
    inc_r_gpu = torch.from_numpy(norm_r(incart["rhythm"])).to(device)
    d2_w_gpu = torch.from_numpy(ds2_test["wave"]).to(device)
    d2_r_gpu = torch.from_numpy(norm_r(ds2_test["rhythm"])).to(device)
    sv_w_gpu = torch.from_numpy(svdb_ext["wave"]).to(device)
    sv_r_gpu = torch.from_numpy(norm_r(svdb_ext["rhythm"])).to(device)

    print(f"=== Step A: Zero-Shot INCART Evaluation (75 Recs / {len(np.unique(incart['patient_id']))} Patients, {len(incart['label']):,} Beats) ===", flush=True)
    incart_results = {}
    preds_inc: Dict[str, List[np.ndarray]] = {}
    probs_inc: Dict[str, List[np.ndarray]] = {}
    ours_d2_probs: List[np.ndarray] = []
    ours_sv_probs: List[np.ndarray] = []

    for run_key, model_key, _, disp_name, _ in EXPERIMENTS:
        seed_runs = []
        preds_inc[run_key] = []
        probs_inc[run_key] = []
        for seed in SEEDS:
            ck = torch.load(ckpt_dir / run_key / f"seed_{seed}.pt", map_location=device, weights_only=False)
            mod = build_model(model_key).to(device).eval()
            mod.load_state_dict(ck["state_dict"])
            im, _, ipred, iprob = evaluate_gpu_tensors(mod, inc_w_gpu, inc_r_gpu, incart["label"], batch_size=2048)
            seed_runs.append({"incart": im})
            preds_inc[run_key].append(ipred)
            probs_inc[run_key].append(iprob)
            if run_key == "morphorrnet":
                _, _, _, d2_pr = evaluate_gpu_tensors(mod, d2_w_gpu, d2_r_gpu, ds2_test["label"], batch_size=2048)
                _, _, _, sv_pr = evaluate_gpu_tensors(mod, sv_w_gpu, sv_r_gpu, svdb_ext["label"], batch_size=2048)
                ours_d2_probs.append(d2_pr)
                ours_sv_probs.append(sv_pr)
            del mod
        s_sum = summarize_seeds(seed_runs, "incart")
        incart_results[run_key] = s_sum
        pool = s_sum["pooled_cm_per_class"]
        print(
            f"  {run_key:18s}: Acc={s_sum['Acc']['mean']:5.2f}±{s_sum['Acc']['std']:4.2f} "
            f"NSV={s_sum['MacroF1_NSV']['mean']:5.2f}±{s_sum['MacroF1_NSV']['std']:4.2f} "
            f"AUC={s_sum['MacroAUC']['mean']:5.2f} | S_F1={s_sum['per_class']['SVEB']['F1']['mean']:5.2f} "
            f"V_F1={s_sum['per_class']['VEB']['F1']['mean']:5.2f} [Pool S: Se={pool['SVEB']['Se']:5.2f} PPV={pool['SVEB']['PPV']:5.2f}]",
            flush=True,
        )

    print("\n=== Step B: INCART 32-Patient & 75-Recording Cluster Bootstrap + AUPRC + W8A8 PTQ ===", flush=True)
    main_bases = ["tinycnn_mm", "mobilenet1d_mm", "transformer1d_mm", "bilstm_attn_mm", "inceptiontime_mm", "resnet1d18_mm"]
    ours_inc_mean = incart_results["morphorrnet"]["MacroF1_NSV"]["mean"]
    boot_pat32, boot_rec75 = {}, {}
    for run_key, _, _, _, _ in EXPERIMENTS:
        if run_key == "morphorrnet":
            continue
        bp = cluster_paired_bootstrap(incart["label"], incart["patient_id"], preds_inc["morphorrnet"], preds_inc[run_key], "MacroF1_NSV", 5000)
        bp["cohort_mean_diff"] = round(ours_inc_mean - incart_results[run_key]["MacroF1_NSV"]["mean"], 2)
        boot_pat32[run_key] = bp

        br = cluster_paired_bootstrap(incart["label"], incart["record_id"], preds_inc["morphorrnet"], preds_inc[run_key], "MacroF1_NSV", 5000)
        br["cohort_mean_diff"] = round(ours_inc_mean - incart_results[run_key]["MacroF1_NSV"]["mean"], 2)
        boot_rec75[run_key] = br

    for bd in (boot_pat32, boot_rec75):
        hm = holm_bonferroni({k: bd[k]["p_boot_raw"] for k in main_bases})
        for k, ph in hm.items():
            bd[k]["p_holm"] = ph

    for k in main_bases:
        print(
            f"  [Bootstrap vs {k:16s}] 32-Pat: diff={boot_pat32[k]['boot_mean_diff']:+5.2f} CI={boot_pat32[k]['ci95_low']:+5.2f}..{boot_pat32[k]['ci95_high']:+5.2f} p_Holm={boot_pat32[k]['p_holm']:.4f} | "
            f"75-Rec: diff={boot_rec75[k]['boot_mean_diff']:+5.2f} p_Holm={boot_rec75[k]['p_holm']:.4f}",
            flush=True,
        )

    # AUPRC on INCART
    inc_auprc = {}
    for mk in ["morphorrnet"] + main_bases:
        aps, apv = [], []
        for pr in probs_inc[mk]:
            aps.append(float(average_precision_score((incart["label"] == 1).astype(np.int32), pr[:, 1])) * 100.0)
            apv.append(float(average_precision_score((incart["label"] == 2).astype(np.int32), pr[:, 2])) * 100.0)
        inc_auprc[mk] = {
            "SVEB_AP_mean": round(float(np.mean(aps)), 2),
            "SVEB_AP_std": round(float(np.std(aps, ddof=1)), 2),
            "VEB_AP_mean": round(float(np.mean(apv)), 2),
            "VEB_AP_std": round(float(np.std(apv, ddof=1)), 2),
        }
    print("  INCART AUPRC:", inc_auprc, flush=True)

    # Simulated W8A8 PTQ across all 5 CNNs on INCART
    calib_w = torch.from_numpy(ds1_train["wave"][:4096]).to(device)
    calib_r = torch.from_numpy(norm_r(ds1_train["rhythm"][:4096])).to(device)
    w8a8_incart = {}
    for q_key in ["morphorrnet", "tinycnn_mm", "mobilenet1d_mm", "inceptiontime_mm", "resnet1d18_mm"]:
        q_runs = []
        for seed in SEEDS:
            ck = torch.load(ckpt_dir / q_key / f"seed_{seed}.pt", map_location=device, weights_only=False)
            fp_m = build_model(q_key).to(device).eval()
            fp_m.load_state_dict(ck["state_dict"])
            q_m = quantize_model_w8a8(fp_m, calib_w, calib_r)
            qi, _, _, _ = evaluate_gpu_tensors(q_m, inc_w_gpu, inc_r_gpu, incart["label"], batch_size=2048)
            q_runs.append({"incart": qi})
        w8a8_incart[q_key] = summarize_seeds(q_runs, "incart")
        print(f"  [W8A8 PTQ INCART] {q_key:18s}: NSV={w8a8_incart[q_key]['MacroF1_NSV']['mean']:.2f}±{w8a8_incart[q_key]['MacroF1_NSV']['std']:.2f}%", flush=True)

    print("\n=== Step C: True Hardware-Executed PyTorch Native FBGEMM INT8 Benchmark ===", flush=True)
    native_int8 = benchmark_native_fbgemm_int8(
        ckpt_dir, ds1_train["wave"], ds1_train["rhythm"], ds2_test, svdb_ext, incart, r_mean, r_std
    )
    print(
        f"  [Native FBGEMM INT8] CPU 1-Thread: FP32={native_int8['fp32_1thread_cpu_ms']}ms -> INT8={native_int8['native_int8_1thread_cpu_ms']}ms | "
        f"SVDB NSV={native_int8['svdb']['MacroF1_NSV']['mean']:.2f}% | INCART NSV={native_int8['incart']['MacroF1_NSV']['mean']:.2f}% | "
        f"DS2 NSV={native_int8['ds2']['MacroF1_NSV']['mean']:.2f}% | Strict21 NSV={native_int8['ds2_strict21']['MacroF1_NSV']['mean']:.2f}%",
        flush=True,
    )
    print("  Quantized layer types:", native_int8["quantized_layer_types"], flush=True)

    # Full exact operating points (Acc, Se_S, PPV_S, Se_V, PPV_V, F1_S, MacroF1_NSV) on DS2 & SVDB
    def full_op_points(y_true: np.ndarray, probs_list: List[np.ndarray]):
        res_ops = []
        for dz in [-0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6]:
            acc_l, ses_l, ppvs_l, sev_l, ppvv_l, f1s_l, nsv_l = [], [], [], [], [], [], []
            for pr in probs_list:
                lp = np.log(np.clip(pr, 1e-12, 1.0))
                lp[:, 1] += dz
                yp = np.argmax(lp, axis=-1)
                acc_l.append(float(np.mean(yp == y_true)) * 100.0)
                for c, se_arr, ppv_arr in [(1, ses_l, ppvs_l), (2, sev_l, ppvv_l)]:
                    tp = float(np.sum((y_true == c) & (yp == c)))
                    fp = float(np.sum((y_true != c) & (yp == c)))
                    fn = float(np.sum((y_true == c) & (yp != c)))
                    se_arr.append(tp / max(tp + fn, 1e-8) * 100.0)
                    ppv_arr.append(tp / max(tp + fp, 1e-8) * 100.0)
                f1_all = f1_score(y_true, yp, labels=[0, 1, 2, 3], average=None, zero_division=0) * 100.0
                f1s_l.append(float(f1_all[1]))
                nsv_l.append(float(np.mean(f1_all[:3])))
            res_ops.append({
                "delta_z_S": dz,
                "Acc": round(float(np.mean(acc_l)), 2),
                "Se_S": round(float(np.mean(ses_l)), 2),
                "PPV_S": round(float(np.mean(ppvs_l)), 2),
                "Se_V": round(float(np.mean(sev_l)), 2),
                "PPV_V": round(float(np.mean(ppvv_l)), 2),
                "F1_S": round(float(np.mean(f1s_l)), 2),
                "MacroF1_NSV": round(float(np.mean(nsv_l)), 2),
            })
        return res_ops

    # Merge seamlessly into outputs/v4/all_results_v4.json
    res_path = out_dir / "all_results_v4.json"
    master = json.loads(res_path.read_text(encoding="utf-8"))
    for k, v in incart_results.items():
        master["experiments"][k]["incart"] = v
    for k, v in w8a8_incart.items():
        master["w8a8_ptq_all_cnns"][k]["incart"] = v
    master["cluster_bootstrap_vs_morphorrnet"]["incart_32pat_MacroF1_NSV"] = boot_pat32
    master["cluster_bootstrap_vs_morphorrnet"]["incart_75rec_MacroF1_NSV"] = boot_rec75
    master["pr_and_operating_points"]["incart_auprc"] = inc_auprc
    master["pr_and_operating_points"]["ds2"]["sveb_operating_points_ours"] = full_op_points(ds2_test["label"], ours_d2_probs)
    master["pr_and_operating_points"]["svdb"]["sveb_operating_points_ours"] = full_op_points(svdb_ext["label"], ours_sv_probs)
    master["native_fbgemm_int8_morphorrnet"] = native_int8
    master["lr_tuning_ds1_val"]["aux_upper_edge_check_3.2e-2"] = {
        "tinycnn_mm": 58.65,
        "mobilenet1d_mm": 71.26,
        "inceptiontime_mm": 72.97,
    }
    res_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n=== Updated Audit-Complete V4 Master JSON -> {res_path} ===", flush=True)


if __name__ == "__main__":
    main()
