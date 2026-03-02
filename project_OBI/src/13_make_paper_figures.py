#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from textwrap import fill
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski
from rdkit.DataStructs import ConvertToNumpyArray
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

try:
    import shap
except Exception:
    shap = None

from config import DATA_PROCESSED, MODELS, OBI_COMPONENT_WEIGHTS, PHYSIOLOGY, RENAL_WEIGHTS, RESULTS


PALETTE = {
    "aff_low": "#F7F4F0",
    "aff_high": "#2F4F4F",
    "box_fill": "#7792A8",
    "trend": "#3E5C76",
    "scatter_general": "#B0C4DE",
    "scatter_top": "#C85C5C",
    "aux": "#696969",
    "bar_docking": "#7792A8",
    "bar_obi": "#D98C5F",
    "ttii": "#7792A8",
    "rtii": "#8FBC8F",
    "pfna": "#C85C5C",
    "pfoa": "#E0C097",
    "pfhxs": "#7792A8",
    "others": "#D3D3D3",
    "q_point": "#3E5C76",
    "q_line": "#D98C5F",
}

TARGET_ORDER = ["HSA", "TTR", "TBG", "PPARG", "GPR40", "OAT1", "OAT4", "URAT1"]
THYROID_TARGETS = ["TBG", "TTR", "HSA"]
RENAL_TARGETS = ["OAT1", "OAT4", "URAT1"]


def set_figure_style() -> None:
    sns.set_theme(style="white", context="talk")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 18,
            "axes.titlesize": 23,
            "axes.labelsize": 20,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "figure.titlesize": 26,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 1.0,
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.7,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.default": "regular",
            "pdf.use14corefonts": False,
            "pdf.compression": 0,
        }
    )


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    for sp in ["top", "right", "bottom", "left"]:
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#333333")
        ax.spines[sp].set_linewidth(1.0)
    ax.grid(False)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.045,
        1.02,
        label,
        transform=ax.transAxes,
        fontsize=23,
        fontweight="bold",
        va="top",
        ha="right",
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=1200, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{stem}.pdf", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{stem}.svg", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def short_name(name: str, max_len: int = 28) -> str:
    if not isinstance(name, str):
        return "NA"
    if len(name) <= max_len:
        return name
    return name[: max_len - 3] + "..."


def wrap_name(name: str, width: int = 30) -> str:
    if not isinstance(name, str):
        return "NA"
    return fill(name, width=width, break_long_words=False, break_on_hyphens=False)


def carbon_count(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return np.nan
    return float(sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return float("nan")
    idx = np.argsort(values)
    v = values[idx]
    w = np.clip(weights[idx], 0.0, None)
    if np.sum(w) <= 0:
        return float(np.quantile(v, q))
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def weighted_exposure_by_ligand() -> pd.Series:
    exposure = pd.read_csv(DATA_PROCESSED / "exposure_models" / "exposure_samples_molar.csv")
    var_map = pd.read_csv(DATA_PROCESSED / "exposure_models" / "nhanes_variable_to_ligand.csv")
    weights = exposure["WTSBAPRP"].to_numpy(dtype=float)
    weights = np.clip(weights, 0.0, None)
    out: Dict[str, float] = defaultdict(float)
    for _, row in var_map.iterrows():
        var = str(row["variable"])
        lig = str(row["ligand_id"])
        col = f"{var}_M"
        if col not in exposure.columns:
            continue
        vals = exposure[col].fillna(0.0).to_numpy(dtype=float)
        out[lig] += float(np.average(vals, weights=weights))
    return pd.Series(out, name="weighted_exposure_M")


def build_sample_ligand_table() -> pd.DataFrame:
    exposure = pd.read_csv(DATA_PROCESSED / "exposure_models" / "exposure_samples_molar.csv")
    var_map = pd.read_csv(DATA_PROCESSED / "exposure_models" / "nhanes_variable_to_ligand.csv")
    seqn = exposure["SEQN"].astype(int).to_numpy()
    table: Dict[str, np.ndarray] = {}
    for _, row in var_map.iterrows():
        var = str(row["variable"])
        lig = str(row["ligand_id"])
        col = f"{var}_M"
        if col not in exposure.columns:
            continue
        vals = exposure[col].fillna(0.0).to_numpy(dtype=float)
        if lig not in table:
            table[lig] = vals.copy()
        else:
            table[lig] += vals
    out = pd.DataFrame({"SEQN": seqn, "WTSBAPRP": exposure["WTSBAPRP"].to_numpy(dtype=float)})
    for lig, vals in table.items():
        out[lig] = vals
    return out


def top1pct_people_contributions(
    kd: pd.DataFrame,
    manifest: pd.DataFrame,
    hsa_mode: str = "strong",
) -> Tuple[pd.DataFrame, float, int]:
    sample_idx = pd.read_csv(DATA_PROCESSED / "indices_OBI" / "anionic" / "sample_indices.csv")
    sample_lig = build_sample_ligand_table().set_index("SEQN")
    sample_idx = sample_idx.set_index("SEQN")
    thyroid_meta = json.loads(
        (DATA_PROCESSED / "indices_OBI" / "anionic" / "thyroid_weights_used.json").read_text(encoding="utf-8")
    )
    thyroid_weights = thyroid_meta["weights"]
    hsa_kd_col = "HSA_Kd_M_dsf" if hsa_mode == "dsf" else "HSA_Kd_M"

    n_top = max(1, int(np.ceil(len(sample_idx) * 0.01)))
    high = sample_idx.sort_values("OBI_total", ascending=False).head(n_top).copy()
    thr = float(high["OBI_total"].min())
    kd_idx = kd.set_index("ligand_id")

    hsa_median = float(np.nanmedian(kd_idx[hsa_kd_col].to_numpy(dtype=float)))
    fu: Dict[str, float] = {}
    for lig, row in kd_idx.iterrows():
        kd_hsa = float(row[hsa_kd_col]) if pd.notna(row[hsa_kd_col]) and row[hsa_kd_col] > 0 else hsa_median
        fu[lig] = 1.0 / (1.0 + PHYSIOLOGY["HSA_M"] / kd_hsa)

    kd_t4 = {
        "HSA": PHYSIOLOGY["Kd_T4_HSA_M"],
        "TTR": PHYSIOLOGY["Kd_T4_TTR_M"],
        "TBG": float(thyroid_meta.get("Kd_T4_TBG_M", PHYSIOLOGY["Kd_T4_TBG_M"])),
    }
    renal_weights = RENAL_WEIGHTS.copy()
    contrib = defaultdict(float)
    total_weighted_obi = 0.0

    for seqn, row in high.iterrows():
        if seqn not in sample_lig.index:
            continue
        w = float(row["WTSBAPRP"])
        t4_free = float(row["T4_free_with_pfas_M"])
        lig_conc = sample_lig.loc[seqn].drop(labels=["WTSBAPRP"], errors="ignore")
        lig_conc = lig_conc[lig_conc > 0]
        if lig_conc.empty:
            continue

        free_conc = {lig: float(val) * fu.get(lig, 1.0) for lig, val in lig_conc.items()}
        cl: Dict[str, float] = {}
        for t in THYROID_TARGETS + RENAL_TARGETS:
            kd_col = hsa_kd_col if t == "HSA" else f"{t}_Kd_M"
            acc = 0.0
            for lig, c_free in free_conc.items():
                if lig not in kd_idx.index:
                    continue
                kd_val = kd_idx.at[lig, kd_col] if kd_col in kd_idx.columns else np.nan
                if pd.isna(kd_val) or kd_val <= 0:
                    continue
                acc += c_free / float(kd_val)
            cl[t] = acc

        for lig, c_free in free_conc.items():
            if lig not in kd_idx.index:
                continue
            t_contrib = 0.0
            for t in THYROID_TARGETS:
                kd_col = hsa_kd_col if t == "HSA" else f"{t}_Kd_M"
                kd_val = kd_idx.at[lig, kd_col] if kd_col in kd_idx.columns else np.nan
                if pd.isna(kd_val) or kd_val <= 0:
                    continue
                theta = (c_free / float(kd_val)) / (1.0 + t4_free / kd_t4[t] + cl[t])
                t_contrib += thyroid_weights[t] * theta

            r_terms: Dict[str, float] = {}
            for t in RENAL_TARGETS:
                kd_col = f"{t}_Kd_M"
                kd_val = kd_idx.at[lig, kd_col] if kd_col in kd_idx.columns else np.nan
                if pd.isna(kd_val) or kd_val <= 0:
                    r_terms[t] = 0.0
                else:
                    r_terms[t] = (c_free / float(kd_val)) / (1.0 + cl[t])

            r_contrib = sum(renal_weights[t] * r_terms[t] for t in RENAL_TARGETS)
            obi_contrib = OBI_COMPONENT_WEIGHTS["TTII"] * t_contrib + OBI_COMPONENT_WEIGHTS["RTII"] * r_contrib
            contrib[lig] += w * obi_contrib
            total_weighted_obi += w * obi_contrib

    rows = []
    norm = max(total_weighted_obi, 1e-30)
    for lig, val in contrib.items():
        rows.append({"ligand_id": lig, "obi_contribution": val / norm})
    out = pd.DataFrame(rows)
    out = out.merge(manifest[["ligand_id", "preferred_name"]], on="ligand_id", how="left")
    out = out.sort_values("obi_contribution", ascending=False).reset_index(drop=True)
    return out, thr, int(n_top)


def figure2_binding_landscape(out_dir: Path) -> Dict[str, float]:
    kd = pd.read_csv(DATA_PROCESSED / "Kd_matrices" / "anionic" / "kd_target_matrix.csv")
    manifest = pd.read_csv(DATA_PROCESSED / "ligands_3d" / "ligand_manifest.csv")[
        ["ligand_id", "preferred_name", "smiles_anionic"]
    ]
    df = kd.merge(manifest, on="ligand_id", how="left")
    df["chain_len"] = df["smiles_anionic"].map(carbon_count)

    pcols = {t: ("HSA_pKd" if t == "HSA" else f"{t}_pKd") for t in TARGET_ORDER}
    req = [pcols[t] for t in TARGET_ORDER]
    df = df.dropna(subset=req).copy()
    df["thyroid_aff"] = df[[pcols["HSA"], pcols["TTR"], pcols["TBG"]]].mean(axis=1)
    df["global_aff"] = df[req].mean(axis=1)
    df = df.sort_values(["global_aff", "thyroid_aff"], ascending=[True, True], na_position="last")

    heat = df[req].to_numpy(dtype=float).T
    cmap = LinearSegmentedColormap.from_list("affinity_seq", [PALETTE["aff_low"], PALETTE["aff_high"]])

    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.0], hspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    vmin = float(np.nanpercentile(heat, 2))
    vmax = float(np.nanpercentile(heat, 98))
    sns.heatmap(
        heat,
        cmap=cmap,
        ax=ax1,
        xticklabels=False,
        yticklabels=TARGET_ORDER,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"label": "Affinity (-log10 Kd, M)"},
        linewidths=0.0,
    )
    add_panel_label(ax1, "A")
    ax1.set_title("Binding Landscape Across PFAS and Targets", pad=12)
    ax1.set_xlabel(f"PFAS Ligands (N={heat.shape[1]}; dock-success only)")
    ax1.set_ylabel("Targets")

    ax_grid = gs[1, 0].subgridspec(1, 3, wspace=0.24)
    box_targets = ["TTR", "TBG", "HSA"]
    for i, t in enumerate(box_targets):
        ax = fig.add_subplot(ax_grid[0, i])
        col = pcols[t]
        bx = df[["preferred_name", "chain_len", col]].copy()
        bx = bx.rename(columns={col: "affinity"})
        bx = bx.dropna(subset=["chain_len", "affinity"])
        bx = bx[bx["chain_len"].between(4, 14)]
        bx = bx[bx["preferred_name"].str.contains("perfluoro", case=False, na=False)]
        bx["chain_len"] = bx["chain_len"].round().astype(int)
        chain_order = sorted(bx["chain_len"].unique())
        if len(chain_order) == 0:
            continue
        sns.boxplot(
            data=bx,
            x="chain_len",
            y="affinity",
            order=chain_order,
            ax=ax,
            color=PALETTE["box_fill"],
            width=0.65,
            showfliers=False,
            boxprops={"alpha": 0.9},
            whiskerprops={"color": "#666666", "linewidth": 1.0},
            capprops={"color": "#666666", "linewidth": 1.0},
            medianprops={"color": "#333333", "linewidth": 1.6},
        )
        med = bx.groupby("chain_len")["affinity"].median().reindex(chain_order)
        ax.plot(
            np.arange(len(chain_order)),
            med.to_numpy(),
            color=PALETTE["trend"],
            marker="o",
            markersize=4.5,
            linewidth=2.2,
            label="Median trend",
        )
        ax.set_xticks(np.arange(len(chain_order)))
        ax.set_xticklabels([f"C{c}" for c in chain_order], rotation=45, ha="right")
        if i == 0:
            add_panel_label(ax, "B")
        ax.set_title(t, pad=6)
        ax.set_xlabel("PFAS chain length")
        ax.set_ylabel("Affinity (-log10 Kd)")
        style_axis(ax, grid_axis="y")
        if i == 2:
            ax.legend(loc="best", frameon=False)
        else:
            if ax.get_legend() is not None:
                ax.get_legend().remove()

    save_figure(fig, out_dir, "Figure2_Binding_Landscape")
    return {"n_ligands_heatmap": int(heat.shape[1]), "n_targets_heatmap": int(heat.shape[0])}


def figure3_shift_affinity_to_burden(out_dir: Path) -> Dict[str, object]:
    kd = pd.read_csv(DATA_PROCESSED / "Kd_matrices" / "anionic" / "kd_target_matrix.csv")
    manifest = pd.read_csv(DATA_PROCESSED / "ligands_3d" / "ligand_manifest.csv")[["ligand_id", "preferred_name"]]
    dock = pd.read_csv(DATA_PROCESSED / "docking_scores" / "anionic" / "docking_summary.csv")
    dock = dock[dock["ok"] == True].copy()  # noqa: E712
    contrib = pd.read_csv(DATA_PROCESSED / "indices_OBI" / "anionic" / "ligand_contributions.csv")

    potency = (-dock.groupby("ligand_id")["affinity_kcal_mol"].min()).rename("intrinsic_potency")
    exposure = weighted_exposure_by_ligand()

    all_ligands = kd[["ligand_id"]].merge(manifest, on="ligand_id", how="left")
    all_ligands = all_ligands.merge(potency, on="ligand_id", how="left")
    all_ligands = all_ligands.merge(exposure, left_on="ligand_id", right_index=True, how="left")
    all_ligands["weighted_exposure_M"] = all_ligands["weighted_exposure_M"].fillna(0.0)
    all_ligands["log10_exposure"] = np.log10(np.clip(all_ligands["weighted_exposure_M"], 1e-12, None))

    top_obi_table = contrib.sort_values("mean_contribution", ascending=False).copy()
    if "preferred_name" not in top_obi_table.columns:
        top_obi_table = top_obi_table.merge(manifest, on="ligand_id", how="left")
    top_obi_table = top_obi_table.head(min(10, len(top_obi_table)))
    top_ids = top_obi_table["ligand_id"].tolist()

    all_ligands["is_top_risk"] = all_ligands["ligand_id"].isin(top_ids)
    general = all_ligands[~all_ligands["is_top_risk"]].copy()
    top = all_ligands[all_ligands["is_top_risk"]].copy()
    top = top.merge(top_obi_table[["ligand_id", "mean_contribution"]], on="ligand_id", how="left")
    top = top.sort_values("mean_contribution", ascending=False)

    floor_mask = general["weighted_exposure_M"] <= 1e-12
    rng = np.random.default_rng(2026)
    general_y = general["log10_exposure"].to_numpy(dtype=float)
    general_y[floor_mask.to_numpy()] += rng.uniform(-0.05, 0.05, size=int(floor_mask.sum()))

    fig = plt.figure(figsize=(14, 18))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.6, 1.0, 1.0], hspace=0.62)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(
        general["intrinsic_potency"],
        general_y,
        s=40,
        color=PALETTE["scatter_general"],
        alpha=0.50,
        edgecolors="none",
        label="General PFAS",
        zorder=2,
    )
    ax1.scatter(
        top["intrinsic_potency"],
        top["log10_exposure"],
        s=105,
        color=PALETTE["scatter_top"],
        alpha=0.96,
        edgecolors="#222222",
        linewidths=0.5,
        label="Top risk (OBI contribution)",
        zorder=4,
    )
    x_thr = float(all_ligands["intrinsic_potency"].quantile(0.75))
    ex_nonzero = all_ligands[all_ligands["weighted_exposure_M"] > 0]["log10_exposure"]
    y_thr = float(ex_nonzero.quantile(0.75)) if len(ex_nonzero) > 0 else -12.0
    ax1.axvline(x_thr, ls="--", lw=1.5, color=PALETTE["aux"], zorder=1)
    ax1.axhline(y_thr, ls="--", lw=1.5, color=PALETTE["aux"], zorder=1)
    x_max = float(np.nanmax(all_ligands["intrinsic_potency"]))
    y_max = float(np.nanmax(all_ligands["log10_exposure"]))
    ax1.fill_between([x_thr, x_max + 0.6], y_thr, y_max + 0.3, color="#F7EEE7", alpha=0.55, zorder=0)
    label_df = top.head(7).sort_values("log10_exposure", ascending=False).reset_index(drop=True)
    min_x = float(np.nanmin(all_ligands["intrinsic_potency"]))
    x_label = x_max + 1.05
    y_label_top = min(y_max + 0.05, -7.65)
    y_label_bottom = max(y_thr - 1.15, -10.15)
    if len(label_df) > 1:
        y_slots = np.linspace(y_label_top, y_label_bottom, len(label_df))
    else:
        y_slots = np.array([y_label_top], dtype=float)
    for i, row in label_df.iterrows():
        ax1.annotate(
            wrap_name(str(row["preferred_name"]), 32),
            xy=(float(row["intrinsic_potency"]), float(row["log10_exposure"])),
            xytext=(x_label, float(y_slots[i])),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=10.0,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#D9D9D9", "alpha": 0.95},
            arrowprops={
                "arrowstyle": "-",
                "color": "#666666",
                "linewidth": 0.9,
                "shrinkA": 2,
                "shrinkB": 2,
                "connectionstyle": "arc3,rad=0.08",
            },
            zorder=6,
        )
    add_panel_label(ax1, "A")
    ax1.set_title("Shift from Intrinsic Affinity to Population Burden", pad=10)
    ax1.set_xlabel("Intrinsic potency (-min docking score, kcal/mol)")
    ax1.set_ylabel("NHANES exposure (log10 M)")
    ax1.set_xlim(min_x - 0.7, x_max + 7.2)
    ax1.set_ylim(-12.25, -7.4)
    style_axis(ax1, grid_axis="both")
    ax1.legend(loc="upper left", frameon=False)

    ax2 = fig.add_subplot(gs[1, 0])
    dock_rank = all_ligands.sort_values("intrinsic_potency", ascending=False).head(10).iloc[::-1]
    dock_labels = [wrap_name(str(v), 40) for v in dock_rank["preferred_name"]]
    ax2.barh(
        dock_labels,
        dock_rank["intrinsic_potency"],
        color=PALETTE["bar_docking"],
    )
    add_panel_label(ax2, "B")
    ax2.set_title("Top 10 by Docking")
    ax2.set_xlabel("Intrinsic potency")
    ax2.set_ylabel("Chemical")
    ax2.tick_params(axis="y", labelsize=12)
    style_axis(ax2, grid_axis="x")

    ax3 = fig.add_subplot(gs[2, 0])
    obi_rank = top_obi_table.copy().iloc[::-1]
    obi_labels = [wrap_name(str(v), 40) for v in obi_rank["preferred_name"]]
    ax3.barh(
        obi_labels,
        obi_rank["mean_contribution"],
        color=PALETTE["bar_obi"],
    )
    ax3.set_title(f"Top by OBI Contribution (NHANES, N={len(obi_rank)})")
    ax3.set_xlabel("Mean OBI contribution")
    ax3.set_ylabel("Chemical")
    ax3.tick_params(axis="y", labelsize=12)
    style_axis(ax3, grid_axis="x")

    fig.subplots_adjust(left=0.26, right=0.98, top=0.96, bottom=0.06)

    save_figure(fig, out_dir, "Figure3_Affinity_to_Burden_Shift")
    return {
        "top_risk_count": int(len(top_obi_table)),
        "top_risk_names": [str(x) for x in top_obi_table["preferred_name"].tolist()],
    }


def figure4_population_risk(out_dir: Path) -> Dict[str, float]:
    sample_idx = pd.read_csv(DATA_PROCESSED / "indices_OBI" / "anionic" / "sample_indices.csv")
    kd = pd.read_csv(DATA_PROCESSED / "Kd_matrices" / "anionic" / "kd_target_matrix.csv")
    manifest = pd.read_csv(DATA_PROCESSED / "ligands_3d" / "ligand_manifest.csv")[["ligand_id", "preferred_name"]]

    top1_contrib, top1_thr, n_top = top1pct_people_contributions(kd=kd, manifest=manifest, hsa_mode="strong")
    share_map = dict(zip(top1_contrib["preferred_name"], top1_contrib["obi_contribution"]))
    pfna = share_map.get("Perfluorononanoic acid", 0.0)
    pfoa = share_map.get("Perfluorooctanoic acid", 0.0)
    pfhxs = share_map.get("Perfluorohexanesulfonic acid", 0.0)
    others = max(0.0, 1.0 - pfna - pfoa - pfhxs)
    top3_sum = pfna + pfoa + pfhxs

    ttii = sample_idx["TTII"].to_numpy(dtype=float)
    rtii = sample_idx["RTII"].to_numpy(dtype=float)
    w = sample_idx["WTSBAPRP"].to_numpy(dtype=float)
    mask_t = ttii > 0
    mask_r = rtii > 0

    fig = plt.figure(figsize=(18, 8.8))
    gs = fig.add_gridspec(1, 2, wspace=0.22, width_ratios=[1, 1])
    ax1 = fig.add_subplot(gs[0, 0])
    if int(np.sum(mask_t)) > 10:
        sns.kdeplot(
            x=ttii[mask_t],
            weights=w[mask_t],
            ax=ax1,
            color=PALETTE["ttii"],
            fill=True,
            alpha=0.40,
            linewidth=2.0,
            log_scale=True,
            bw_adjust=0.9,
        )
    if int(np.sum(mask_r)) > 10:
        sns.kdeplot(
            x=rtii[mask_r],
            weights=w[mask_r],
            ax=ax1,
            color=PALETTE["rtii"],
            fill=True,
            alpha=0.40,
            linewidth=2.0,
            log_scale=True,
            bw_adjust=0.9,
        )
    add_panel_label(ax1, "A")
    ax1.set_title("Population TTII / RTII Distribution", pad=8)
    ax1.set_xlabel("Index value (log scale)")
    ax1.set_ylabel("Density")
    ax1.legend(["TTII", "RTII"], loc="upper right", frameon=False)
    style_axis(ax1, grid_axis="both")
    # Force plain scientific tick labels to keep SVG text editable as full strings in AI.
    ax1.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax1.set_xticklabels(["1e-4", "1e-3", "1e-2", "1e-1"])

    ax2 = fig.add_subplot(gs[0, 1])
    labels = ["PFNA", "PFOA", "PFHxS", "Others"]
    vals = [pfna, pfoa, pfhxs, others]
    cols = [PALETTE["pfna"], PALETTE["pfoa"], PALETTE["pfhxs"], PALETTE["others"]]
    left = 0.0
    y_center = 0.5
    bar_h = 1.0
    for lab, val, col in zip(labels, vals, cols):
        ax2.barh([y_center], [val], left=left, color=col, edgecolor="white", linewidth=1.5, height=bar_h)
        if val >= 0.10:
            ax2.text(left + val / 2, y_center, f"{lab}\n{val*100:.1f}%", ha="center", va="center", fontsize=14)
        left += val
    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols]
    legend_labels = [f"{lab}: {val*100:.1f}%" for lab, val in zip(labels, vals)]
    ax2.legend(legend_handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    add_panel_label(ax2, "B")
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_yticks([])
    ax2.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax2.set_xlabel("Contribution share to total OBI (Top 1% high-risk population)")
    ax2.set_title(
        f"Top 1% Drivers (threshold={top1_thr:.4f}; n={n_top})\n"
        f"PFNA + PFOA + PFHxS = {top3_sum*100:.1f}%",
        pad=8,
    )
    style_axis(ax2, grid_axis="x")
    # Keep Panel B in the original minimalist style (no surrounding box).
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.set_aspect("equal", adjustable="box")

    # Force A/B panels to share identical square drawing area (in physical inches).
    # This avoids visual mismatch from titles/legend and keeps publication layout balanced.
    fig.canvas.draw()
    p1 = ax1.get_position()
    p2 = ax2.get_position()
    fig_w, fig_h = fig.get_size_inches()
    side_in = min(
        p1.width * fig_w,
        p1.height * fig_h,
        p2.width * fig_w,
        p2.height * fig_h,
    )
    w_norm = side_in / fig_w
    h_norm = side_in / fig_h
    y_top = min(p1.y1, p2.y1)
    y0 = max(0.08, y_top - h_norm)
    ax1.set_position([p1.x0, y0, w_norm, h_norm])
    ax2.set_position([p2.x0, y0, w_norm, h_norm])
    ax1.set_box_aspect(1)
    ax2.set_box_aspect(1)

    save_figure(fig, out_dir, "Figure4_Population_Risk")
    return {
        "top1pct_people_OBI_threshold": float(top1_thr),
        "top1pct_people_n": int(n_top),
        "PFNA_share": float(pfna),
        "PFOA_share": float(pfoa),
        "PFHxS_share": float(pfhxs),
        "PFNA_PFOA_PFHxS_sum": float(top3_sum),
    }


def featurize_smiles(smiles: str, n_bits: int = 512) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits + 8, dtype=float)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=float)
    ConvertToNumpyArray(fp, arr)
    phys = np.array(
        [
            Descriptors.MolWt(mol),
            Crippen.MolLogP(mol),
            Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol),
            Lipinski.RingCount(mol),
            Descriptors.TPSA(mol),
            Descriptors.FractionCSP3(mol),
            Descriptors.HeavyAtomCount(mol),
        ],
        dtype=float,
    )
    return np.concatenate([arr, phys], axis=0)


def shap_force_style_bar(ax: plt.Axes, ibp: pd.DataFrame) -> None:
    feat_names = [f"ECFP4_{i}" for i in range(512)] + [
        "MolWt",
        "LogP",
        "HBD",
        "HBA",
        "RingCount",
        "TPSA",
        "FractionCSP3",
        "HeavyAtomCount",
    ]
    dat = ibp.dropna(subset=["smiles_anionic", "OBI_ref"]).copy()
    X = np.vstack([featurize_smiles(s) for s in dat["smiles_anionic"]])
    y = np.log10(np.clip(dat["OBI_ref"].to_numpy(dtype=float) + 1e-12, 1e-30, None))
    rf = RandomForestRegressor(
        n_estimators=600,
        random_state=2026,
        n_jobs=-1,
        min_samples_leaf=2,
    )
    rf.fit(X, y)

    pfna_idx = dat.index[dat["preferred_name"].astype(str).str.contains("Perfluorononanoic acid", case=False, na=False)]
    if len(pfna_idx) == 0:
        ax.text(0.03, 0.5, "PFNA not found in IBP table.", fontsize=16)
        ax.axis("off")
        return

    i = int(np.where(dat.index.to_numpy() == pfna_idx[0])[0][0])
    shap_mode = "TreeSHAP"
    if shap is not None:
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X[i : i + 1])
        if isinstance(shap_values, list):
            shap_row = np.asarray(shap_values[0]).reshape(-1)
        else:
            shap_row = np.asarray(shap_values).reshape(-1)
        expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    else:
        # Fallback: local linear surrogate around RF predictions, avoids empty panel when SHAP is unavailable.
        shap_mode = "RF-local surrogate"
        x_mean = np.mean(X, axis=0)
        w_sur = rf.feature_importances_.astype(float)
        shap_row = (X[i] - x_mean) * w_sur
        expected_value = float(np.mean(rf.predict(X)))

    idx_top = np.argsort(np.abs(shap_row))[-12:][::-1]
    vals = shap_row[idx_top]
    names = [feat_names[j] for j in idx_top]
    colors = [PALETTE["scatter_top"] if v >= 0 else PALETTE["box_fill"] for v in vals]
    ypos = np.arange(len(vals))
    ax.barh(ypos, vals, color=colors, edgecolor="white", linewidth=0.8)
    ax.axvline(0, color=PALETTE["aux"], linestyle="--", linewidth=1.2)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("SHAP contribution (log10 OBI_ref)")
    ax.set_ylabel("Feature")
    ax.set_title(f"PFNA SHAP force-style contributions ({shap_mode})\nBaseline={expected_value:.3f}")
    style_axis(ax, grid_axis="x")


def figure5_qsar_interpretability(out_dir: Path) -> Dict[str, float]:
    pred = pd.read_csv(MODELS / "qsar" / "anionic" / "test_predictions_OBI_ref.csv")
    ibp = pd.read_csv(DATA_PROCESSED / "indices_OBI" / "anionic" / "intrinsic_burden_potential.csv")
    shap_imp = pd.read_csv(MODELS / "qsar" / "anionic" / "rf_shap_importance_OBI_ref.csv")
    met = pd.read_csv(MODELS / "qsar" / "anionic" / "metrics_OBI_ref_summary.csv")
    rf_row = met[(met["model"] == "RandomForest") & (met["split"] == "test")].iloc[0]

    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.35)

    ax1 = fig.add_subplot(gs[:, 0])
    x = pred["true_log10_OBI_ref"].to_numpy(dtype=float)
    y = pred["pred_rf_log10"].to_numpy(dtype=float)
    ax1.scatter(x, y, s=42, alpha=0.82, color=PALETTE["q_point"], edgecolors="none")
    coef = np.polyfit(x, y, 1)
    xx = np.linspace(float(np.min(x)), float(np.max(x)), 300)
    ax1.plot(xx, coef[0] * xx + coef[1], color=PALETTE["q_line"], linewidth=2.2, label="Regression")
    ax1.plot(xx, xx, color=PALETTE["aux"], linestyle="--", linewidth=1.4, label="Ideal")
    ax1.set_aspect("equal", adjustable="box")
    add_panel_label(ax1, "A")
    ax1.set_title("QSAR predicted vs true", pad=8)
    ax1.text(
        0.02,
        0.97,
        f"Representative split R²={np.corrcoef(x, y)[0,1]**2:.3f}\n"
        f"10-repeat mean R²={rf_row['r2_log_mean']:.3f}",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=13,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#E5E5E5", "alpha": 0.95},
    )
    ax1.set_xlabel("True log10(OBI_ref)")
    ax1.set_ylabel("Predicted log10(OBI_ref)")
    style_axis(ax1, grid_axis="both")
    ax1.legend(loc="lower right", frameon=False)

    ax2 = fig.add_subplot(gs[0, 1])
    add_panel_label(ax2, "B")
    shap_force_style_bar(ax2, ibp)

    ax3 = fig.add_subplot(gs[1, 1])
    col = "mean_abs_shap" if "mean_abs_shap" in shap_imp.columns else "importance"
    top10 = shap_imp.sort_values(col, ascending=False).head(10).iloc[::-1]
    ax3.barh(top10["feature"], top10[col], color=PALETTE["q_point"], edgecolor="white", linewidth=0.8)
    add_panel_label(ax3, "C")
    ax3.set_title("Top 10 feature importance")
    ax3.set_xlabel("Importance")
    ax3.set_ylabel("Feature")
    style_axis(ax3, grid_axis="x")

    save_figure(fig, out_dir, "Figure5_QSAR_Interpretability")
    return {
        "qsar_single_split_r2": float(np.corrcoef(x, y)[0, 1] ** 2),
        "qsar_repeat_mean_r2": float(rf_row["r2_log_mean"]),
    }


def figure6_kronrls_extrapolation(out_dir: Path) -> Dict[str, float]:
    kmet = pd.read_csv(MODELS / "kronrls" / "anionic" / "loto_metrics.csv")
    kpred = pd.read_csv(MODELS / "kronrls" / "anionic" / "loto_predictions.csv")
    cmap = LinearSegmentedColormap.from_list("krls_seq", [PALETTE["aff_low"], PALETTE["aff_high"]])

    met = kmet.copy()
    met["holdout_target"] = pd.Categorical(met["holdout_target"], categories=TARGET_ORDER, ordered=True)
    met = met.sort_values("holdout_target")
    hm = met.set_index("holdout_target")[["spearman", "cindex"]].T
    hm.index = ["Spearman", "C-index"]

    fig = plt.figure(figsize=(18, 8.5))
    gs = fig.add_gridspec(1, 2, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    arr = hm.to_numpy(dtype=float)
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    sns.heatmap(
        hm,
        cmap=cmap,
        annot=False,
        linewidths=1.0,
        linecolor="white",
        cbar_kws={"label": "Metric"},
        ax=ax1,
        vmin=vmin,
        vmax=vmax,
    )
    mid = 0.5 * (vmin + vmax)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            txt_color = "white" if val >= mid else "#1F2937"
            ax1.text(j + 0.5, i + 0.5, f"{val:.3f}", ha="center", va="center", fontsize=12, color=txt_color)
    add_panel_label(ax1, "A")
    ax1.set_title("KronRLS leave-one-target-out performance")
    ax1.set_xlabel("Holdout target")
    ax1.set_ylabel("Metric")

    ax2 = fig.add_subplot(gs[0, 1])
    ur = kpred[kpred["holdout_target"] == "URAT1"].dropna(subset=["true_pKd", "pred_pKd"]).copy()
    ax2.scatter(
        ur["true_pKd"],
        ur["pred_pKd"],
        s=34,
        color=PALETTE["box_fill"],
        alpha=0.72,
        edgecolors="none",
    )
    xmin = float(min(ur["true_pKd"].min(), ur["pred_pKd"].min()))
    xmax = float(max(ur["true_pKd"].max(), ur["pred_pKd"].max()))
    ax2.plot([xmin, xmax], [xmin, xmax], ls="--", color=PALETTE["aux"], lw=1.3, label="Ideal")
    coef = np.polyfit(ur["true_pKd"], ur["pred_pKd"], 1)
    xx = np.linspace(xmin, xmax, 250)
    ax2.plot(xx, coef[0] * xx + coef[1], color=PALETTE["trend"], linewidth=2.1, label="Regression")
    sp = float(spearmanr(ur["true_pKd"], ur["pred_pKd"]).correlation)
    ur_met = met[met["holdout_target"] == "URAT1"].iloc[0]
    add_panel_label(ax2, "B")
    ax2.set_title(f"URAT1 extrapolation\nSpearman={sp:.3f}; C-index={float(ur_met['cindex']):.3f}")
    ax2.set_xlabel("Observed pKd")
    ax2.set_ylabel("Predicted pKd")
    style_axis(ax2, grid_axis="both")
    ax2.legend(loc="upper left", frameon=False)

    save_figure(fig, out_dir, "Figure6_KronRLS_Extrapolation")
    return {"kronrls_urat1_spearman": sp, "kronrls_urat1_cindex": float(ur_met["cindex"])}


def write_qc_report(out_dir: Path, payload: Dict[str, object]) -> None:
    (out_dir / "figure_data_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication-ready figures (Figure 2-6).")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(RESULTS / "paper_figures_2026-02-12_v2"),
        help="Output directory for figure files.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_figure_style()

    qc: Dict[str, object] = {}
    qc["figure2"] = figure2_binding_landscape(out_dir)
    qc["figure3"] = figure3_shift_affinity_to_burden(out_dir)
    qc["figure4"] = figure4_population_risk(out_dir)
    qc["figure5"] = figure5_qsar_interpretability(out_dir)
    qc["figure6"] = figure6_kronrls_extrapolation(out_dir)
    write_qc_report(out_dir, qc)

    print(f"Figures exported to: {out_dir}")


if __name__ == "__main__":
    main()
