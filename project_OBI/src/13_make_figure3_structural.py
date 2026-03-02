#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from rdkit import Chem
from rdkit.Chem import Draw

from config import DATA_PROCESSED, RESULTS


PALETTE = {
    "general": "#B0C4DE",
    "top_risk": "#C85C5C",
    "aux": "#696969",
    "dock_bar": "#7792A8",
    "obi_bar": "#D98C5F",
    "panel_bg": "#FAFAFA",
}


def set_style() -> None:
    sns.set_theme(style="white", context="talk")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 15,
            "axes.titlesize": 24,
            "axes.labelsize": 18,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 12,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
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


def save_all(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=1200, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{stem}.pdf", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{stem}.svg", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    for sp in ["top", "right", "bottom", "left"]:
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#333333")
        ax.spines[sp].set_linewidth(1.0)
    ax.grid(False)


def mol_image(smiles: str, size: tuple[int, int] = (1000, 620)) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        arr = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
        return arr
    try:
        Chem.rdDepictor.Compute2DCoords(mol)
    except Exception:
        pass
    opts = Draw.MolDrawOptions()
    opts.bondLineWidth = 2.8
    opts.minFontSize = 14
    opts.maxFontSize = 34
    img = Draw.MolToImage(mol, size=size, options=opts)
    return np.asarray(img)


def weighted_exposure_by_ligand() -> pd.Series:
    exposure = pd.read_csv(DATA_PROCESSED / "exposure_models" / "exposure_samples_molar.csv")
    var_map = pd.read_csv(DATA_PROCESSED / "exposure_models" / "nhanes_variable_to_ligand.csv")
    weights = exposure["WTSBAPRP"].to_numpy(dtype=float)
    weights = np.clip(weights, 0.0, None)
    out: Dict[str, float] = {}
    for _, row in var_map.iterrows():
        var = str(row["variable"])
        lig = str(row["ligand_id"])
        col = f"{var}_M"
        if col not in exposure.columns:
            continue
        vals = exposure[col].fillna(0.0).to_numpy(dtype=float)
        out[lig] = out.get(lig, 0.0) + float(np.average(vals, weights=weights))
    return pd.Series(out, name="weighted_exposure_M")


def load_figure3_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    kd = pd.read_csv(DATA_PROCESSED / "Kd_matrices" / "anionic" / "kd_target_matrix.csv")
    manifest = pd.read_csv(DATA_PROCESSED / "ligands_3d" / "ligand_manifest.csv")[
        ["ligand_id", "preferred_name", "smiles_anionic"]
    ]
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

    top_obi = contrib.sort_values("mean_contribution", ascending=False).copy()
    if "smiles_anionic" not in top_obi.columns:
        top_obi = top_obi.merge(manifest, on="ligand_id", how="left")
    top_obi = top_obi.sort_values("mean_contribution", ascending=False).reset_index(drop=True)

    return all_ligands, top_obi, manifest


def draw_structure_strip(ax: plt.Axes, smiles_list: List[str], rank_list: List[int], zoom: float) -> None:
    n = len(smiles_list)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.5, n - 0.5)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor(PALETTE["panel_bg"])
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i, (smi, rk) in enumerate(zip(smiles_list, rank_list)):
        img = mol_image(smi)
        ab = AnnotationBbox(
            OffsetImage(img, zoom=zoom),
            (0.58, i),
            xycoords="data",
            frameon=True,
            pad=0.20,
            bboxprops={"edgecolor": "#C9C9C9", "facecolor": "white", "linewidth": 0.9},
        )
        ax.add_artist(ab)
        ax.text(
            0.08,
            i,
            f"#{rk}",
            va="center",
            ha="left",
            fontsize=13,
            fontweight="bold",
            color="#2D3748",
        )


def make_figure3A(out_dir: Path, all_ligands: pd.DataFrame, top_obi: pd.DataFrame) -> None:
    top = all_ligands[all_ligands["ligand_id"].isin(top_obi.head(7)["ligand_id"])].copy()
    top = top.merge(top_obi[["ligand_id", "mean_contribution"]], on="ligand_id", how="left")
    top = top.sort_values("mean_contribution", ascending=False).reset_index(drop=True)
    top["rank"] = np.arange(1, len(top) + 1)
    general = all_ligands[~all_ligands["ligand_id"].isin(top["ligand_id"])].copy()

    floor_mask = general["weighted_exposure_M"] <= 1e-12
    rng = np.random.default_rng(2026)
    y_general = general["log10_exposure"].to_numpy(dtype=float)
    y_general[floor_mask.to_numpy()] += rng.uniform(-0.05, 0.05, size=int(floor_mask.sum()))

    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.3, 1.7], wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    ax_struct = fig.add_subplot(gs[0, 1])

    ax.scatter(
        general["intrinsic_potency"],
        y_general,
        s=34,
        color=PALETTE["general"],
        alpha=0.50,
        edgecolors="none",
        label="General PFAS",
        zorder=1,
    )
    ax.scatter(
        top["intrinsic_potency"],
        top["log10_exposure"],
        s=150,
        color=PALETTE["top_risk"],
        alpha=0.96,
        edgecolors="#2D2D2D",
        linewidths=0.6,
        label="Top risk",
        zorder=3,
    )

    placed_labels: List[tuple[float, float]] = []
    for _, row in top.sort_values("log10_exposure", ascending=False).iterrows():
        x = float(row["intrinsic_potency"])
        y = float(row["log10_exposure"])
        tx, ty = x, y
        for k in range(1, 8):
            clash = any(abs(tx - px) < 0.28 and abs(ty - py) < 0.07 for px, py in placed_labels)
            if not clash:
                break
            tx = x + 0.06 * k
            ty = y + (0.05 if k % 2 == 1 else -0.05)
        placed_labels.append((tx, ty))
        ax.text(
            tx,
            ty,
            str(int(row["rank"])),
            ha="center",
            va="center",
            fontsize=11,
            color="white",
            fontweight="bold",
            zorder=4,
        )

    x_thr = float(all_ligands["intrinsic_potency"].quantile(0.75))
    ex_nonzero = all_ligands[all_ligands["weighted_exposure_M"] > 0]["log10_exposure"]
    y_thr = float(ex_nonzero.quantile(0.75)) if len(ex_nonzero) > 0 else -12.0
    ax.axvline(x_thr, ls="--", lw=1.4, color=PALETTE["aux"], zorder=0)
    ax.axhline(y_thr, ls="--", lw=1.4, color=PALETTE["aux"], zorder=0)

    style_axis(ax, grid_axis="both")
    ax.set_title("Figure 3A. Affinity x Exposure Risk Map (Structure-coded)", pad=10)
    ax.set_xlabel("Intrinsic potency (-min docking score, kcal/mol)")
    ax.set_ylabel("NHANES exposure (log10 M)")
    ax.set_ylim(-12.25, -7.3)
    ax.set_xlim(float(np.nanmin(all_ligands["intrinsic_potency"])) - 0.5, float(np.nanmax(all_ligands["intrinsic_potency"])) + 0.8)
    ax.legend(loc="upper left", frameon=False)

    # Right structure panel: ranked structure cards, no text labels/lines.
    draw_structure_strip(
        ax_struct,
        smiles_list=top["smiles_anionic"].tolist(),
        rank_list=top["rank"].astype(int).tolist(),
        zoom=0.30,
    )
    ax_struct.set_title("Top-risk structures", fontsize=14, pad=6)

    save_all(fig, out_dir, "Figure3A_Scatter_StructureCoded")


def make_rank_structure_bar(
    out_dir: Path,
    stem: str,
    title: str,
    x_label: str,
    table: pd.DataFrame,
    value_col: str,
    n_top: int,
    bar_color: str,
) -> None:
    dat = table.sort_values(value_col, ascending=False).head(n_top).copy().reset_index(drop=True)
    dat["rank"] = np.arange(1, len(dat) + 1)
    y = np.arange(len(dat))

    fig = plt.figure(figsize=(14, 12 if n_top >= 10 else 10))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.85, 4.15], wspace=0.06)
    ax_struct = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    draw_structure_strip(
        ax_struct,
        smiles_list=dat["smiles_anionic"].tolist(),
        rank_list=dat["rank"].astype(int).tolist(),
        zoom=0.27 if n_top >= 10 else 0.30,
    )
    ax_struct.set_title("Structures", fontsize=14, pad=6)

    alpha_levels = np.linspace(1.0, 0.70, len(dat))
    colors = []
    for a in alpha_levels:
        rgb = matplotlib.colors.to_rgb(bar_color)
        colors.append((rgb[0], rgb[1], rgb[2], float(a)))
    ax_bar.barh(y, dat[value_col].to_numpy(dtype=float), color=colors, edgecolor="white", linewidth=0.8)
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([""] * len(y))
    ax_bar.tick_params(axis="y", length=0)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel(x_label)
    ax_bar.set_ylabel("")
    ax_bar.set_title(title, pad=8)
    style_axis(ax_bar, grid_axis="x")

    max_val = float(np.nanmax(dat[value_col].to_numpy(dtype=float)))
    left_pad = max(0.06 * max_val, 1e-6)
    ax_bar.set_xlim(-left_pad, max_val * 1.06)
    x0, x1 = ax_bar.get_xlim()
    dx = (x1 - x0) if x1 > x0 else 1.0
    x_rank = -left_pad * 0.85
    for yi, rk in zip(y, dat["rank"].astype(int).tolist()):
        ax_bar.text(
            x_rank,
            yi,
            f"#{rk}",
            va="center",
            ha="left",
            fontsize=12,
            color="#1F2937",
            fontweight="bold",
        )
    for yi, val in zip(y, dat[value_col].to_numpy(dtype=float)):
        x_val = val + 0.008 * max_val
        ax_bar.text(x_val, yi, f"{val:.3g}", va="center", ha="left", fontsize=11, color="#2A2A2A")

    save_all(fig, out_dir, stem)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Figure 3 into three separate structure-based subfigures.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(RESULTS / "paper_figures_2026-02-12_f3_struct"),
        help="Output folder.",
    )
    args = parser.parse_args()

    set_style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_ligands, top_obi, _manifest = load_figure3_data()
    make_figure3A(out_dir, all_ligands, top_obi)

    make_rank_structure_bar(
        out_dir=out_dir,
        stem="Figure3B_DockingTop10_StructureRanks",
        title="Figure 3B. Top 10 by Docking (Structure-ranked)",
        x_label="Intrinsic potency",
        table=all_ligands.dropna(subset=["smiles_anionic", "intrinsic_potency"]).copy(),
        value_col="intrinsic_potency",
        n_top=10,
        bar_color=PALETTE["dock_bar"],
    )

    make_rank_structure_bar(
        out_dir=out_dir,
        stem="Figure3C_OBIContribution_StructureRanks",
        title=f"Figure 3C. Top by OBI Contribution (NHANES, N={min(7, len(top_obi))})",
        x_label="Mean OBI contribution",
        table=top_obi.dropna(subset=["smiles_anionic", "mean_contribution"]).copy(),
        value_col="mean_contribution",
        n_top=min(7, len(top_obi)),
        bar_color=PALETTE["obi_bar"],
    )

    payload = {
        "figure3A_top_risk_count": int(min(7, len(top_obi))),
        "figure3B_docking_top_n": 10,
        "figure3C_obi_top_n": int(min(7, len(top_obi))),
    }
    (out_dir / "Figure3_structural_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported to: {out_dir}")


if __name__ == "__main__":
    main()
