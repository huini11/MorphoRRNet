"""Print all formatted V4 tables and exact numerical checks from `outputs/v4/all_results_v4.json`."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    d = json.loads((ROOT / "outputs" / "v4" / "all_results_v4.json").read_text(encoding="utf-8"))
    ex = d["experiments"]

    print("=== 1. EXPANDED 6-POINT LR TUNING ON DS1_VAL ===")
    print(json.dumps(d["lr_tuning_ds1_val"], indent=2))

    print("\n=== 2. 5-SEED ALL 16 CONFIGURATIONS ===")
    for k, v in ex.items():
        e = v["efficiency"]
        sv = v["svdb"]
        s2 = v["ds2"]
        s21 = v["ds2_strict21"]
        no232 = v["ds2_excl232"]
        pc_d2 = s2["per_class"]
        pool_d2 = s2["pooled_cm_per_class"]
        pool_sv = sv["pooled_cm_per_class"]
        print(
            f"{k:18s} (lr={v['tuned_lr']:.0e}) | TrainP={e['train_params_k']:7.2f}K DeployP={e['deploy_params_k']:7.2f}K "
            f"MAC={e['macs_m']:6.3f}M Flash8={e['flash_int8_kb']:7.2f}KB fxSRAM8={e['peak_sram_int8_kb']:6.2f}KB CPU={e['cpu_1thread_ms']:5.2f}ms\n"
            f"   SVDB(78r): Acc={sv['Acc']['mean']:5.2f}±{sv['Acc']['std']:4.2f} NSV={sv['MacroF1_NSV']['mean']:5.2f}±{sv['MacroF1_NSV']['std']:4.2f} "
            f"AUC={sv['MacroAUC']['mean']:5.2f}±{sv['MacroAUC']['std']:4.2f} | S_F1={sv['per_class']['SVEB']['F1']['mean']:5.2f}±{sv['per_class']['SVEB']['F1']['std']:4.2f} "
            f"V_F1={sv['per_class']['VEB']['F1']['mean']:5.2f}±{sv['per_class']['VEB']['F1']['std']:4.2f} "
            f"[PooledCM S: Se={pool_sv['SVEB']['Se']:5.2f} PPV={pool_sv['SVEB']['PPV']:5.2f} | N: Se={pool_sv['N']['Se']:5.2f} Sp={pool_sv['N']['Sp']:5.2f}]\n"
            f"   DS2_std  : Acc={s2['Acc']['mean']:5.2f}±{s2['Acc']['std']:4.2f} NSV={s2['MacroF1_NSV']['mean']:5.2f}±{s2['MacroF1_NSV']['std']:4.2f} "
            f"Mac4={s2['MacroF1']['mean']:5.2f}±{s2['MacroF1']['std']:4.2f} AUC={s2['MacroAUC']['mean']:5.2f}±{s2['MacroAUC']['std']:4.2f} | "
            f"N={pc_d2['N']['F1']['mean']:5.2f} S={pc_d2['SVEB']['F1']['mean']:5.2f}±{pc_d2['SVEB']['F1']['std']:4.2f} "
            f"V={pc_d2['VEB']['F1']['mean']:5.2f}±{pc_d2['VEB']['F1']['std']:4.2f} F={pc_d2['F']['F1']['mean']:5.2f}±{pc_d2['F']['F1']['std']:4.2f}\n"
            f"   DS2_PooledCM: N(Se={pool_d2['N']['Se']:5.2f},Sp={pool_d2['N']['Sp']:5.2f},PPV={pool_d2['N']['PPV']:5.2f}) "
            f"S(Se={pool_d2['SVEB']['Se']:5.2f},PPV={pool_d2['SVEB']['PPV']:5.2f}) V(Se={pool_d2['VEB']['Se']:5.2f},PPV={pool_d2['VEB']['PPV']:5.2f}) F(Se={pool_d2['F']['Se']:5.2f},PPV={pool_d2['F']['PPV']:5.2f})\n"
            f"   Strict21 : Acc={s21['Acc']['mean']:5.2f}±{s21['Acc']['std']:4.2f} NSV={s21['MacroF1_NSV']['mean']:5.2f}±{s21['MacroF1_NSV']['std']:4.2f} "
            f"Mac4={s21['MacroF1']['mean']:5.2f}±{s21['MacroF1']['std']:4.2f} | Excl232 NSV={no232['NSV_F1_mean']:5.2f}±{no232['NSV_F1_std']:4.2f}"
        )

    print("\n=== 3. SIMULATED W8A8 PTQ ACROSS ALL 5 CNN FAMILIES ===")
    for qk, qv in d["w8a8_ptq_all_cnns"].items():
        print(
            f"  {qk:18s}: Flash8={qv['flash_int8_kb']:7.2f}KB fxSRAM8={qv['peak_sram_int8_kb']:6.2f}KB | "
            f"SVDB NSV={qv['svdb']['MacroF1_NSV']['mean']:5.2f}±{qv['svdb']['MacroF1_NSV']['std']:4.2f} | "
            f"DS2 NSV={qv['ds2']['MacroF1_NSV']['mean']:5.2f}±{qv['ds2']['MacroF1_NSV']['std']:4.2f} | "
            f"Strict21 NSV={qv['ds2_strict21']['MacroF1_NSV']['mean']:5.2f}±{qv['ds2_strict21']['MacroF1_NSV']['std']:4.2f}"
        )

    print("\n=== 4. CLUSTER PAIRED BOOTSTRAP ===")
    print(json.dumps(d["cluster_bootstrap_vs_morphorrnet"], indent=2))

    print("\n=== 5. PR AUPRC & OPERATING POINTS ===")
    print("SVDB AUPRC:", json.dumps(d["pr_and_operating_points"]["svdb"]["auprc"], indent=2))
    print("SVDB Operating Points:", json.dumps(d["pr_and_operating_points"]["svdb"]["sveb_operating_points_ours"], indent=2))
    print("DS2 AUPRC:", json.dumps(d["pr_and_operating_points"]["ds2"]["auprc"], indent=2))
    print("DS2 Operating Points:", json.dumps(d["pr_and_operating_points"]["ds2"]["sveb_operating_points_ours"], indent=2))

    print("\n=== 6. RECORD 232 & PER-RECORD SUMMARY ===")
    print("Rec 232 SVEB F1:", d["per_record_ds2"]["morphorrnet_rec232_SVEB_F1"])

    print("\n=== 7. CAUSAL NSTDB + CAUSAL PAN-TOMPKINS ===")
    print(json.dumps(d["nstdb_causal_pantompkins_e2e"], indent=2))

    if "incart" in ex["morphorrnet"]:
        print("\n=== 8. ZERO-SHOT EXTERNAL INCART (75 RECS / 32 PATIENTS) ===")
        for k, v in ex.items():
            ic = v["incart"]
            pc = ic["per_class"]
            pl = ic["pooled_cm_per_class"]
            print(
                f"{k:18s} | Acc={ic['Acc']['mean']:5.2f}±{ic['Acc']['std']:4.2f} "
                f"NSV={ic['MacroF1_NSV']['mean']:5.2f}±{ic['MacroF1_NSV']['std']:4.2f} "
                f"AUC={ic['MacroAUC']['mean']:5.2f}±{ic['MacroAUC']['std']:4.2f} | "
                f"S_F1={pc['SVEB']['F1']['mean']:5.2f}±{pc['SVEB']['F1']['std']:4.2f} "
                f"V_F1={pc['VEB']['F1']['mean']:5.2f}±{pc['VEB']['F1']['std']:4.2f} "
                f"[Pool S: Se={pl['SVEB']['Se']:5.2f} PPV={pl['SVEB']['PPV']:5.2f} | N: Se={pl['N']['Se']:5.2f} Sp={pl['N']['Sp']:5.2f}]"
            )
        print("INCART 32-Pat Bootstrap:", json.dumps(d["cluster_bootstrap_vs_morphorrnet"]["incart_32pat_MacroF1_NSV"], indent=2))
        print("INCART AUPRC:", json.dumps(d["pr_and_operating_points"]["incart_auprc"], indent=2))

    if "native_fbgemm_int8_morphorrnet" in d:
        nf = d["native_fbgemm_int8_morphorrnet"]
        print("\n=== 9. NATIVE FBGEMM TRUE INT8 KERNELS ===")
        for sk in ["svdb", "incart", "ds2", "ds2_strict21"]:
            print(f"  {sk:14s}: Acc={nf[sk]['Acc']['mean']:.2f}±{nf[sk]['Acc']['std']:.2f} | NSV={nf[sk]['MacroF1_NSV']['mean']:.2f}±{nf[sk]['MacroF1_NSV']['std']:.2f}")


if __name__ == "__main__":
    main()
