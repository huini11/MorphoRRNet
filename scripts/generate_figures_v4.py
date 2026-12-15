"""
V4 Publication Vector Figure Generator (`scripts/generate_figures_v4.py`):
1. `fig1_architecture.pdf`: Proposed `MorphoRRNet` (22.79K deploy params, 0.659M MACs, 22.26 KB INT8 Flash,
   9.01 KB exact `torch.fx` live SRAM, 100% piecewise-linear / zero softmax, strictly causal `sosfilt`).
2. `fig2_pareto_efficiency.pdf`: (a) Primary Zero-Shot External SVDB (78 Recordings) Macro-F1_NSV vs. INT8 Weight
   Flash (comparing BOTH FP32 & Simulated W8A8 PTQ across CNNs!); (b) Strict 21-Subject DS2 vs. MACs.
3. `fig3_confusion_matrices.pdf`: 5-Seed Mean Confusion Matrices on (a) External SVDB (78 Recordings)
   and (b) MIT-BIH DS2_std (22 Recordings) — leading with SVDB!
4. `fig4_ablation_and_noise.pdf`: (a) 5-Seed Architectural & Component Ablation (Re-param, Kernel Width,
   FiLM vs Concat, Delta x_i, LA-Focal, Delayed RR); (b) Causal NSTDB + Causal Pan-Tompkins Stress Curve.
5. `fig5_pr_operating_points.pdf`: SVEB Precision-Recall curves (with AUPRC) on (a) External SVDB (78 Recs)
   and (b) MIT-BIH DS2 + Logit-Threshold Operating-Point Sweep (`Delta z_S`).
6. `fig6_tsne_embeddings.pdf`: Input-matched t-SNE (`MobileNet1D-MM` vs `MorphoRRNet` on unseen DS2).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from sklearn.manifold import TSNE
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aami_protocol import CLASS_NAMES
from src.models import build_model

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9.1,
    "axes.labelsize": 8.7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "morphorrnet": "#D55E00",
    "tinycnn_mm": "#8E44AD",
    "mobilenet1d_mm": "#56B4E9",
    "transformer1d_mm": "#E69F00",
    "bilstm_attn_mm": "#CC79A7",
    "inceptiontime_mm": "#009E73",
    "resnet1d18_mm": "#0072B2",
}


def save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / f"{stem}.png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  Saved {stem}.pdf + preview PNG")


def plot_fig1_architecture(res: dict, fig_dir: Path) -> None:
    eff = res["experiments"]["morphorrnet"]["efficiency"]
    fig, ax = plt.subplots(figsize=(7.3, 2.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F4F6F9", ec="#2C3E50", lw=1.1, fontsize=6.9, weight="normal", tc="#1A1A1A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.1", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color=tc)

    def arrow(x1, y1, x2, y2, color="#34495E", lw=1.1):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4,head_width=2.4", color=color, linewidth=lw))

    box(0.6, 23.5, 16.4, 14.8, "Causal IIR Bandpass\n(sosfilt, 24 B)\n$x_i(t),\\; \\Delta x_i(t)$\n$(2 \\times 256)$", fc="#EBF5FB", ec="#2874A6", weight="bold", fontsize=6.7)
    box(0.6, 3.8, 16.4, 14.0, "1-Beat-Delayed\nScale-Free RR $\\mathbf{r}_i$\nPast 10/50-Beat\nRatios $(1 \\times 8)$", fc="#FEF5E7", ec="#CA6F1E", weight="bold", fontsize=6.7)

    arrow(17.2, 30.9, 20.2, 30.9)
    box(20.4, 24.5, 14.2, 12.8, "Strided Stem & DW\n$256 \\to 128 \\to 64$\nFolded BN + ReLU6\n$(48 \\times 64)$", fc="#F8F9F9", ec="#566573", fontsize=6.1)

    arrow(34.8, 30.9, 37.6, 30.9)
    box(37.8, 22.8, 24.4, 16.2, "3 × Residual DW Stages\nDW $k=5$ ($144\\text{ ms}$) + PW $1\\times 1$\nBN Folded at Inference (ReLU6)\nZero Softmax / Zero LayerNorm", fc="#FDEDEC", ec="#D55E00", weight="bold", fontsize=6.2)

    arrow(17.2, 10.8, 37.6, 10.8, color="#CA6F1E")
    box(37.8, 4.2, 24.4, 13.0, "Compact Rhythm Encoder\n2-Layer ReLU6 MLP ($8 \\to 48 \\to 48$)\nScale-Free Embedding $\\mathbf{e}_r$", fc="#FEF5E7", ec="#CA6F1E", weight="bold", fontsize=6.2)

    arrow(62.4, 30.9, 66.6, 23.8)
    arrow(62.4, 10.8, 66.6, 18.2, color="#CA6F1E")
    box(66.8, 14.2, 14.2, 13.6, "Integer-Native\nMean + Max Pool\nConcat $\\mathbf{e}_r$\n$(144\\text{-D})$", fc="#F5EEF8", ec="#7D3C98", weight="bold", fontsize=6.7)

    arrow(81.2, 21.0, 84.2, 21.0)
    box(
        84.4, 10.8, 14.8, 20.4,
        f"Linear Head\n+ LA-Focal Loss\n\n{eff['deploy_params_k']:.2f}K Params\n{eff['macs_m']:.3f}M MACs\n{eff['flash_int8_kb']:.2f} KB Flash\n{eff['peak_sram_int8_kb']:.2f} KB SRAM",
        fc="#FADBD8", ec="#C0392B", weight="bold", fontsize=6.6,
    )
    save_fig(fig, fig_dir, "fig1_architecture")


def plot_fig2_pareto(res: dict, fig_dir: Path) -> None:
    exps = res["experiments"]
    w8 = res["w8a8_ptq_all_cnns"]
    main_keys = ["resnet1d18_mm", "bilstm_attn_mm", "inceptiontime_mm", "transformer1d_mm", "mobilenet1d_mm", "tinycnn_mm", "morphorrnet"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 3.0))

    for k in main_keys:
        info = exps[k]
        eff = info["efficiency"]
        sv_m, sv_s = info["svdb"]["MacroF1_NSV"]["mean"], info["svdb"]["MacroF1_NSV"]["std"]
        inc_m, inc_s = info["incart"]["MacroF1_NSV"]["mean"], info["incart"]["MacroF1_NSV"]["std"]
        c = PALETTE[k]
        marker = "*" if k == "morphorrnet" else "o"
        ms = 145 if k == "morphorrnet" else 54
        lbl = info["display_name"].replace("-MM", "").replace(" (Farag-Style)", "")

        # Panel (a): Zero-Shot SVDB vs Weight Flash (FP32 solid + W8A8 diamond for CNNs!)
        ax1.errorbar(eff["flash_fp32_kb"], sv_m, yerr=sv_s, fmt="none", ecolor=c, alpha=0.6, capsize=2.3, lw=0.95)
        ax1.scatter(eff["flash_fp32_kb"], sv_m, s=ms, c=c, marker=marker, edgecolors="black", linewidths=0.6, zorder=4, label=lbl)
        if k in w8:
            ax1.scatter(w8[k]["flash_int8_kb"], w8[k]["svdb"]["MacroF1_NSV"]["mean"], s=ms * 0.72, c=c, marker="D", edgecolors="black", linewidths=0.7, alpha=0.9, zorder=5)

        # Panel (b): Zero-Shot INCART (75 Recs / 32 Patients) vs MACs
        ax2.errorbar(eff["macs_m"], inc_m, yerr=inc_s, fmt="none", ecolor=c, alpha=0.6, capsize=2.3, lw=0.95)
        ax2.scatter(eff["macs_m"], inc_m, s=ms, c=c, marker=marker, edgecolors="black", linewidths=0.6, zorder=4, label=lbl)

    ax1.scatter([], [], s=40, c="#7F8C8D", marker="D", edgecolors="black", linewidths=0.7, label="W8A8 PTQ (CNNs)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Weight Flash Footprint (KB, log scale)")
    ax1.set_ylabel("Zero-Shot SVDB $\\mathrm{Macro\\text{-}F1_{NSV}}$ (%)")
    ax1.set_title("(a) External SVDB (78 Recs) vs. Weight Flash")
    ax1.grid(True, linestyle=":", alpha=0.45)

    ax2.set_xscale("log")
    ax2.set_xlabel("Multiply–Accumulate Operations (M MACs, log)")
    ax2.set_ylabel("Zero-Shot INCART $\\mathrm{Macro\\text{-}F1_{NSV}}$ (%)")
    ax2.set_title("(b) External INCART (32 Pats) vs. MACs")
    ax2.grid(True, linestyle=":", alpha=0.45)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=4, fontsize=6.8, frameon=True)
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, fig_dir, "fig2_pareto_efficiency")


def plot_fig3_confusion_matrices(res: dict, fig_dir: Path) -> None:
    exps = res["experiments"]
    cm_svdb = np.array(exps["morphorrnet"]["svdb"]["mean_confusion_matrix"])
    cm_ds2 = np.array(exps["morphorrnet"]["ds2"]["mean_confusion_matrix"])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))
    titles = [
        "(a) Zero-Shot External SVDB (78 Recordings)",
        "(b) MIT-BIH $\\mathrm{DS2_{std}}$ (22 Recordings)",
    ]
    for ax, cm, title in zip(axes, [cm_svdb, cm_ds2], titles):
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1e-6)
        norm_cm = cm / row_sums * 100.0
        ax.imshow(norm_cm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted AAMI Class")
        ax.set_ylabel("True AAMI Class")
        ax.set_title(title, fontsize=8.6)
        for i in range(4):
            for j in range(4):
                pct = norm_cm[i, j]
                cnt = int(round(cm[i, j]))
                tc = "white" if pct > 52 else "#1A1A1A"
                ax.text(j, i, f"{pct:.1f}%\n({cnt})", ha="center", va="center", fontsize=6.9, color=tc)
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, fig_dir, "fig3_confusion_matrices")


def plot_fig4_ablation_and_nstdb(res: dict, fig_dir: Path) -> None:
    exps = res["experiments"]
    nstdb = res["nstdb_causal_pantompkins_e2e"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 3.1))
    abl_order = [
        ("morphorrnet", "MorphoRRNet (Single $k$=5)"),
        ("abl_rep_k5", "Multi-Branch Rep ($k$=5+3+ID)"),
        ("abl_rep_k17", "Dilated Rep ($d$=1,2,4→$k$=17)"),
        ("abl_direct_k17", "Direct Wide Kernel ($k$=17)"),
        ("abl_film_gate", "Rhythm-FiLM Gate Variant"),
        ("abl_no_delta", "w/o Diff. Beat (1-ch $x_i$)"),
        ("abl_ce_loss", "w/o LA-Focal (Standard CE)"),
        ("abl_no_rhythm", "w/o Delayed RR Ratios"),
    ]
    y_pos = np.arange(len(abl_order))[::-1]
    sv_m = [exps[k]["svdb"]["MacroF1_NSV"]["mean"] for k, _ in abl_order]
    sv_s = [exps[k]["svdb"]["MacroF1_NSV"]["std"] for k, _ in abl_order]
    d2_m = [exps[k]["ds2"]["MacroF1_NSV"]["mean"] for k, _ in abl_order]
    d2_s = [exps[k]["ds2"]["MacroF1_NSV"]["std"] for k, _ in abl_order]

    h = 0.37
    ax1.barh(y_pos + h / 2, sv_m, height=h, xerr=sv_s, color="#0072B2", alpha=0.88, capsize=1.8, label="Zero-Shot SVDB (78 Recs)")
    ax1.barh(y_pos - h / 2, d2_m, height=h, xerr=d2_s, color="#D55E00", alpha=0.85, capsize=1.8, label="MIT-BIH DS2 (22 Recs)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in abl_order], fontsize=6.9)
    ax1.set_xlabel("5-Seed $\\mathrm{Macro\\text{-}F1_{NSV}}$ (%)")
    ax1.set_title("(a) Architectural & Component Ablation")
    ax1.set_xlim(max(40.0, min(sv_m + d2_m) - 5.0), min(93.0, max(d2_m) + 5.5))
    ax1.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=6.5, frameon=True)

    conds = ["Clean_Det", "NSTDB_24dB", "NSTDB_18dB", "NSTDB_12dB", "NSTDB_6dB"]
    x_idx = np.arange(len(conds))
    plot_models = [
        ("morphorrnet", "MorphoRRNet (Ours)", "-", "*"),
        ("mobilenet1d_mm", "MobileNet1D-MM", ":", "v"),
        ("tinycnn_mm", "TinyCNN-MM", "--", "P"),
        ("bilstm_attn_mm", "CNN-BiLSTM-Attn-MM", "-.", "d"),
        ("resnet1d18_mm", "ResNet1D-18-MM", "-.", "o"),
        ("inceptiontime_mm", "InceptionTime-MM", "--", "s"),
        ("transformer1d_mm", "PatchTransformer-MM", ":", "^"),
    ]
    all_vals = []
    for mk, lbl, ls, marker in plot_models:
        ys = [nstdb[mk][c]["NSV_F1_mean"] for c in conds]
        all_vals.extend(ys)
        lw = 2.1 if mk == "morphorrnet" else 1.15
        ax2.plot(x_idx, ys, linestyle=ls, marker=marker, markersize=4.8, linewidth=lw, color=PALETTE[mk], label=lbl)

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(["Clean\n(Det)", "24 dB", "18 dB", "12 dB", "6 dB"])
    ax2.set_xlabel("Real NSTDB (em+ma+bw) + Causal Pan–Tompkins")
    ax2.set_ylabel("End-to-End DS2 $\\mathrm{Macro\\text{-}F1_{NSV}}$ (%)")
    ax2.set_title("(b) Causal Streaming Noise Stress Test")
    ax2.set_ylim(min(all_vals) - 7.5, max(all_vals) + 1.8)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower left", ncol=2, fontsize=5.6, frameon=True, framealpha=0.94, columnspacing=0.7)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, fig_dir, "fig5_ablation_and_noise")


def plot_fig5_pr_operating_points(res: dict, fig_dir: Path) -> None:
    pr_sv = res["pr_and_operating_points"]["svdb"]
    pr_d2 = res["pr_and_operating_points"]["ds2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 3.05))
    order = ["morphorrnet", "mobilenet1d_mm", "tinycnn_mm", "transformer1d_mm", "bilstm_attn_mm", "resnet1d18_mm", "inceptiontime_mm"]
    short_names = {
        "morphorrnet": "MorphoRRNet",
        "mobilenet1d_mm": "MobileNet1D",
        "tinycnn_mm": "TinyCNN",
        "transformer1d_mm": "PatchTrans.",
        "bilstm_attn_mm": "BiLSTM-Attn",
        "resnet1d18_mm": "ResNet1D-18",
        "inceptiontime_mm": "InceptionTime",
    }

    for mk in order:
        rg = pr_sv["pr_curves_sveb"][mk]["recall_grid"]
        pm = pr_sv["pr_curves_sveb"][mk]["precision_mean"]
        ap = pr_sv["auprc"][mk]["SVEB_AP_mean"]
        lw = 2.2 if mk == "morphorrnet" else 1.15
        ls = "-" if mk == "morphorrnet" else "--"
        ax1.plot(rg, pm, lw=lw, ls=ls, color=PALETTE[mk], label=f"{short_names[mk]} (AP={ap:.1f}%)")

        rg2 = pr_d2["pr_curves_sveb"][mk]["recall_grid"]
        pm2 = pr_d2["pr_curves_sveb"][mk]["precision_mean"]
        ap2 = pr_d2["auprc"][mk]["SVEB_AP_mean"]
        ax2.plot(rg2, pm2, lw=lw, ls=ls, color=PALETTE[mk], label=f"{short_names[mk]} (AP={ap2:.1f}%)")

    # Overlay explicit logit-threshold operating points Delta z_S on both panels for MorphoRRNet!
    for ax, ops in [(ax1, pr_sv["sveb_operating_points_ours"]), (ax2, pr_d2["sveb_operating_points_ours"])]:
        xs = [o["Se_S"] for o in ops]
        ys = [o["PPV_S"] for o in ops]
        ax.scatter(xs, ys, s=26, c="#D55E00", edgecolors="black", linewidths=0.6, zorder=6)
        for o in ops:
            if o["delta_z_S"] in (-0.4, 0.0, 0.8):
                lbl_t = "Default" if o["delta_z_S"] == 0.0 else f"$\\Delta z={o['delta_z_S']:+.1f}$"
                ax.annotate(lbl_t, (o["Se_S"], o["PPV_S"]), textcoords="offset points", xytext=(3, 3), fontsize=6.0, fontweight="bold")

    ax1.set_xlabel("SVEB Recall / Sensitivity (%)")
    ax1.set_ylabel("SVEB Precision / PPV (%)")
    ax1.set_title("(a) Zero-Shot SVDB SVEB PR Curves (78 Recs)")
    ax1.set_xlim(0, 98)
    ax1.set_ylim(0, 95)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=5.8, frameon=True, framealpha=0.93)

    ax2.set_xlabel("SVEB Recall / Sensitivity (%)")
    ax2.set_ylabel("SVEB Precision / PPV (%)")
    ax2.set_title("(b) MIT-BIH DS2 SVEB PR & Operating Points")
    ax2.set_xlim(0, 98)
    ax2.set_ylim(0, 95)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, fig_dir, "fig4_pr_operating_points")


@torch.no_grad()
def plot_fig6_tsne(fig_dir: Path) -> None:
    proc_dir = ROOT / "data" / "processed"
    ds2 = np.load(proc_dir / "ds2_test.npz", allow_pickle=True)
    rng = np.random.default_rng(42)
    sel = np.concatenate([rng.choice(np.where(ds2["label"] == c)[0], size=min(int(np.sum(ds2["label"] == c)), 420), replace=False) for c in range(4)])
    y_sub = ds2["label"][sel]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    cls_colors = ["#2E86C1", "#D55E00", "#009E73", "#8E44AD"]
    pairs = [
        ("mobilenet1d_mm", "(a) Input-Matched MobileNet1D-MM (DS2)"),
        ("morphorrnet", "(b) Proposed MorphoRRNet (DS2)"),
    ]
    for ax, (mkey, title) in zip(axes, pairs):
        ckpt = torch.load(ROOT / "outputs" / "v4" / "checkpoints" / mkey / "seed_42.pt", map_location="cpu", weights_only=False)
        model = build_model(mkey).eval()
        model.load_state_dict(ckpt["state_dict"])
        r_norm = np.clip((ds2["rhythm"][sel] - ckpt["r_mean"]) / ckpt["r_std"], -8.0, 8.0).astype(np.float32)
        feats = model.forward_features(torch.from_numpy(ds2["wave"][sel]), torch.from_numpy(r_norm)).numpy()
        emb = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(feats)
        for c, cname in enumerate(CLASS_NAMES):
            m = y_sub == c
            ax.scatter(emb[m, 0], emb[m, 1], s=10, c=cls_colors[c], alpha=0.72, label=cname, edgecolors="none")
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ["bottom", "left"]:
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#CCCCCC")
    axes[1].legend(loc="best", markerscale=1.6, frameon=True)
    fig.tight_layout(w_pad=1.4)
    save_fig(fig, fig_dir, "fig6_tsne_embeddings")


def main() -> None:
    fig_dir = ROOT / "manuscript" / "figures"
    res = json.loads((ROOT / "outputs" / "v4" / "all_results_v4.json").read_text(encoding="utf-8"))
    print("Generating all 6 V4 vector PDF figures...")
    plot_fig1_architecture(res, fig_dir)
    plot_fig2_pareto(res, fig_dir)
    plot_fig3_confusion_matrices(res, fig_dir)
    plot_fig4_ablation_and_nstdb(res, fig_dir)
    plot_fig5_pr_operating_points(res, fig_dir)
    plot_fig6_tsne(fig_dir)
    print("All 6 V4 figures generated successfully!")


if __name__ == "__main__":
    main()
