#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw

from config import DATA_PROCESSED, RESULTS


PALETTE = {
    "general": "#A7BCD6",
    "top": "#C85C5C",
    "iso": "#8A8A8A",
    "bar": "#C85C5C",
    "card_bg": "#FAFAFA",
    "card_edge": "#CFCFCF",
    "sulfonate": (0.83, 0.39, 0.39),
    "carboxylate": (0.33, 0.58, 0.78),
}

ALIAS_MAP = {
    "Perfluorooctanesulfonic acid": "PFOS",
    "Perfluorooctanoic acid": "PFOA",
    "Perfluorononanoic acid": "PFNA",
    "Perfluorohexanesulfonic acid": "PFHxS",
    "Perfluorodecanoic acid": "PFDA",
    "Perfluoroundecanoic acid": "PFUnDA",
    "2-(N-methylperfluorooctane sulfonamido)acetic acid": "MeFOSAA",
}

STRUCT_IMG_SIZE = (2600, 1600)  # high-res card raster, keep all cards identical


def set_style() -> None:
    sns.set_theme(style="white", context="talk")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "axes.titlesize": 22,
            "axes.labelsize": 18,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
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
    # PNG: print/presentation master raster.
    fig.savefig(out_dir / f"{stem}.png", dpi=1200, bbox_inches="tight", pad_inches=0.02)
    # PDF/SVG: keep editable text for AI/Illustrator; high dpi controls embedded raster (RDKit cards).
    fig.savefig(out_dir / f"{stem}.pdf", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{stem}.svg", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    for sp in ["top", "right", "bottom", "left"]:
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#333333")
        ax.spines[sp].set_linewidth(1.0)
    ax.grid(False)


def weighted_exposure_by_ligand() -> pd.Series:
    exposure = pd.read_csv(DATA_PROCESSED / "exposure_models" / "exposure_samples_molar.csv")
    var_map = pd.read_csv(DATA_PROCESSED / "exposure_models" / "nhanes_variable_to_ligand.csv")
    weights = np.clip(exposure["WTSBAPRP"].to_numpy(dtype=float), 0.0, None)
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


def carbon_count(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return np.nan
    return float(sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6))


def alias_name(name: str) -> str:
    if not isinstance(name, str):
        return "NA"
    if name in ALIAS_MAP:
        return ALIAS_MAP[name]
    low = name.lower()
    if "sulfon" in low and "oct" in low:
        return "PFOS-like"
    if "octanoic" in low:
        return "PFOA-like"
    return name[:18] + ("..." if len(name) > 18 else "")


def detect_group_atoms(mol: Chem.Mol) -> Tuple[List[int], Tuple[float, float, float]]:
    patt_s = [
        Chem.MolFromSmarts("S(=O)(=O)[O-]"),
        Chem.MolFromSmarts("S(=O)(=O)O"),
    ]
    patt_c = [
        Chem.MolFromSmarts("C(=O)[O-]"),
        Chem.MolFromSmarts("C(=O)O"),
    ]
    for p in patt_s:
        if p is None:
            continue
        m = mol.GetSubstructMatch(p)
        if m:
            return list(m), PALETTE["sulfonate"]
    for p in patt_c:
        if p is None:
            continue
        m = mol.GetSubstructMatch(p)
        if m:
            return list(m), PALETTE["carboxylate"]
    return [], (0.75, 0.75, 0.75)


def structure_image(smiles: str, size: Tuple[int, int] = STRUCT_IMG_SIZE) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    try:
        Chem.rdDepictor.Compute2DCoords(mol)
    except Exception:
        pass
    hi_atoms, hi_color = detect_group_atoms(mol)
    atom_color_map = {int(i): hi_color for i in hi_atoms}
    opts = Draw.MolDrawOptions()
    opts.bondLineWidth = 2.5
    opts.minFontSize = 14
    opts.maxFontSize = 34
    # Keep a safe margin at draw stage to avoid any edge clipping in the card.
    opts.padding = 0.08
    opts.fixedBondLength = 28.0
    img = Draw.MolToImage(
        mol,
        size=size,
        fitImage=True,
        options=opts,
        highlightAtoms=hi_atoms if len(hi_atoms) else None,
        highlightAtomColors=atom_color_map if len(atom_color_map) else None,
    )
    arr = np.asarray(img)
    # Crop white margins, then place on a fixed-size canvas via contain-scaling.
    # This prevents geometric distortion and prevents atoms/bonds from crossing borders.
    if arr.ndim == 3:
        rgb = arr[:, :, :3]
        mask = (rgb < 248).any(axis=2)
        if mask.any():
            ys, xs = np.where(mask)
            pad = 30
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
            arr = arr[y0:y1, x0:x1]
    crop = Image.fromarray(arr).convert("RGB")
    target_w, target_h = int(size[0]), int(size[1])
    max_w = int(target_w * 0.92)
    max_h = int(target_h * 0.84)
    scale = min(max_w / max(1, crop.width), max_h / max(1, crop.height))
    new_w = max(1, int(round(crop.width * scale)))
    new_h = max(1, int(round(crop.height * scale)))
    placed = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    ox = (target_w - new_w) // 2
    oy = (target_h - new_h) // 2
    canvas.paste(placed, (ox, oy))
    return np.asarray(canvas)


def build_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    kd = pd.read_csv(DATA_PROCESSED / "Kd_matrices" / "anionic" / "kd_target_matrix.csv")
    manifest = pd.read_csv(DATA_PROCESSED / "ligands_3d" / "ligand_manifest.csv")[
        ["ligand_id", "preferred_name", "smiles_anionic"]
    ]
    contrib = pd.read_csv(DATA_PROCESSED / "indices_OBI" / "anionic" / "ligand_contributions.csv")
    dock = pd.read_csv(DATA_PROCESSED / "docking_scores" / "anionic" / "docking_summary.csv")
    dock = dock[dock["ok"] == True].copy()  # noqa: E712

    potency = (-dock.groupby("ligand_id")["affinity_kcal_mol"].min()).rename("intrinsic_potency")
    exposure = weighted_exposure_by_ligand()

    all_ligands = kd[["ligand_id"]].merge(manifest, on="ligand_id", how="left")
    all_ligands = all_ligands.merge(potency, on="ligand_id", how="left")
    all_ligands = all_ligands.merge(exposure, left_on="ligand_id", right_index=True, how="left")
    all_ligands["weighted_exposure_M"] = all_ligands["weighted_exposure_M"].fillna(0.0)
    all_ligands["log10_exposure"] = np.log10(np.clip(all_ligands["weighted_exposure_M"], 1e-12, None))
    all_ligands["chain_len"] = all_ligands["smiles_anionic"].map(carbon_count)

    dock_rank_df = all_ligands[["ligand_id", "intrinsic_potency"]].sort_values("intrinsic_potency", ascending=False).copy()
    dock_rank_df["docking_rank"] = np.arange(1, len(dock_rank_df) + 1)

    top = contrib.sort_values("mean_contribution", ascending=False).head(7).copy()
    if "preferred_name" not in top.columns:
        top = top.merge(manifest[["ligand_id", "preferred_name"]], on="ligand_id", how="left")
    if "smiles_anionic" not in top.columns:
        top = top.merge(manifest[["ligand_id", "smiles_anionic"]], on="ligand_id", how="left")
    top = top.merge(dock_rank_df[["ligand_id", "docking_rank"]], on="ligand_id", how="left")
    top = top.merge(all_ligands[["ligand_id", "intrinsic_potency", "log10_exposure", "weighted_exposure_M"]], on="ligand_id", how="left")
    top["risk_rank"] = np.arange(1, len(top) + 1)
    top["alias"] = top["preferred_name"].map(alias_name)
    return all_ligands, top


def draw_iso_contours(ax: plt.Axes, all_ligands: pd.DataFrame) -> None:
    x = all_ligands["intrinsic_potency"].to_numpy(dtype=float)
    e = np.clip(all_ligands["weighted_exposure_M"].to_numpy(dtype=float), 1e-16, None)
    risk = x * e
    # Use exposure-bearing ligands for iso-risk levels; avoid zero-exposure floor artifacts.
    mask = e > 1e-12
    if np.sum(mask) < 3:
        mask = e > 0
    if np.sum(mask) < 3:
        return
    levels = np.quantile(risk[mask], [0.30, 0.60, 0.85])
    x_grid = np.linspace(max(1.0, np.nanmin(x)), np.nanmax(x) * 1.03, 350)
    y_min, y_max = ax.get_ylim()
    for i, c in enumerate(levels, start=1):
        y = np.log10(np.clip(c / x_grid, 1e-16, None))
        ax.plot(x_grid, y, ls="--", lw=1.0, color=PALETTE["iso"], alpha=0.9, zorder=0)
        yy = float(np.log10(np.clip(c / x_grid[-1], 1e-16, None)))
        if y_min <= yy <= y_max:
            ax.text(
                x_grid[-1] - 0.2,
                yy,
                f"Iso-R{i}",
                fontsize=10,
                color=PALETTE["iso"],
                va="center",
                ha="right",
                clip_on=True,
            )


def make_alt_figure(out_dir: Path, all_ligands: pd.DataFrame, top: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(20, 11))
    fig.suptitle(
        "The Binding Landscape & Rogues' Gallery",
        x=0.5,
        y=0.99,
        ha="center",
        va="top",
        fontsize=34,
        fontweight="semibold",
    )
    fig.subplots_adjust(top=0.93)
    # 4 columns: left panel, colorbar, spacer, right panel.
    # Use a dedicated spacer column to create a clearly larger A/B separation.
    gs = fig.add_gridspec(1, 4, width_ratios=[1.50, 0.07, 0.22, 1.05], wspace=0.03)

    # Left panel
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    floor_mask = all_ligands["weighted_exposure_M"] <= 1e-12
    rng = np.random.default_rng(2026)
    y = all_ligands["log10_exposure"].to_numpy(dtype=float)
    y[floor_mask.to_numpy()] += rng.uniform(-0.04, 0.04, size=int(floor_mask.sum()))

    sc = ax.scatter(
        all_ligands["intrinsic_potency"],
        y,
        c=all_ligands["chain_len"],
        cmap="plasma",
        s=32,
        alpha=0.70,
        edgecolors="none",
        zorder=1,
    )
    ax.scatter(
        top["intrinsic_potency"],
        top["log10_exposure"],
        s=180,
        color=PALETTE["top"],
        edgecolors="#2F2F2F",
        linewidths=0.8,
        zorder=3,
    )
    ax.set_ylim(-12.25, -7.25)
    for _, row in top.iterrows():
        ax.text(
            float(row["intrinsic_potency"]),
            float(row["log10_exposure"]),
            str(int(row["risk_rank"])),
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="white",
            zorder=4,
        )

    draw_iso_contours(ax, all_ligands)
    style_axis(ax, grid_axis="both")
    ax.set_title("")
    ax.set_xlabel("Intrinsic potency (-min docking score, kcal/mol)")
    ax.set_ylabel("NHANES exposure (log10 mol/L)")
    ax.text(
        0.02,
        0.92,
        "Top-risk compounds are numbered; details shown in right panel.",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#DDDDDD"},
    )
    ax.scatter([], [], color=PALETTE["general"], s=60, label="General PFAS")
    ax.scatter([], [], color=PALETTE["top"], s=100, label="Top risk points")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.995),
        frameon=True,
        framealpha=0.95,
        borderpad=0.25,
        handletextpad=0.4,
        labelspacing=0.25,
    )
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("Chain length (carbon count)", fontsize=12, labelpad=8)
    cbar.ax.tick_params(labelsize=10, pad=2)

    # Right panel as risk profile cards
    rg = gs[0, 3].subgridspec(
        len(top) + 1,
        4,
        height_ratios=[0.50] + [1.0] * len(top),
        width_ratios=[0.62, 1.70, 2.25, 2.05],
        hspace=0.16,
        wspace=0.10,
    )

    headers = ["Rank", "Structure", "Chemical / Risk Shift", "Contribution"]
    header_axes = []
    for j, txt in enumerate(headers):
        axh = fig.add_subplot(rg[0, j])
        axh.axis("off")
        axh.text(0.5, 0.55, txt, ha="center", va="center", fontsize=12, fontweight="bold")
        header_axes.append(axh)

    vmax = float(top["mean_contribution"].max()) * 1.10
    for i, row in top.iterrows():
        # Rank
        ax_r = fig.add_subplot(rg[i + 1, 0])
        ax_r.axis("off")
        ax_r.text(0.5, 0.5, f"#{int(row['risk_rank'])}", ha="center", va="center", fontsize=13, fontweight="bold")

        # Structure
        ax_s = fig.add_subplot(rg[i + 1, 1])
        ax_s.set_facecolor(PALETTE["card_bg"])
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_edgecolor(PALETTE["card_edge"])
            sp.set_linewidth(0.9)
        img = structure_image(str(row["smiles_anionic"]), size=STRUCT_IMG_SIZE)
        ax_s.set_box_aspect(STRUCT_IMG_SIZE[1] / STRUCT_IMG_SIZE[0])
        ax_s.imshow(img, interpolation="nearest")
        ax_s.set_aspect("equal")

        # Name + key insight
        ax_t = fig.add_subplot(rg[i + 1, 2])
        ax_t.axis("off")
        ax_t.set_xlim(0, 1)
        ax_t.set_ylim(0, 1)
        ax_t.text(0.0, 0.72, str(row["alias"]), fontsize=13, fontweight="bold", ha="left", va="center", clip_on=True)
        ax_t.text(
            0.0,
            0.34,
            f"Dock #{int(row['docking_rank'])} -> Risk #{int(row['risk_rank'])}",
            fontsize=11.0,
            color="#3B3B3B",
            ha="left",
            va="center",
            clip_on=True,
        )

        # Contribution bar
        ax_b = fig.add_subplot(rg[i + 1, 3])
        ax_b.barh([0], [float(row["mean_contribution"])], color=PALETTE["bar"], height=0.55)
        ax_b.set_xlim(0, vmax)
        ax_b.set_ylim(-0.6, 0.6)
        ax_b.set_yticks([])
        if i < len(top) - 1:
            ax_b.set_xticks([])
        else:
            ax_b.set_xlabel("Mean OBI contribution")
        for sp in ["top", "right", "left"]:
            ax_b.spines[sp].set_visible(False)
        ax_b.grid(False)
        val = float(row["mean_contribution"])
        tx = val + vmax * 0.018
        ha = "left"
        if tx > vmax * 0.96:
            tx = val - vmax * 0.02
            ha = "right"
        ax_b.text(
            tx,
            0,
            f"{val:.4f}",
            va="center",
            ha=ha,
            fontsize=10.5,
        )

    # Panel labels (A/B), auto-anchored with exact 6 pt offsets in both x/y.
    left_pos = ax.get_position()
    right_x0 = min(a.get_position().x0 for a in header_axes)
    right_y1 = max(a.get_position().y1 for a in header_axes)
    panel_gap_x = (6.0 / 72.0) / fig.get_size_inches()[0]
    panel_gap_y = (6.0 / 72.0) / fig.get_size_inches()[1]
    fig.text(
        max(0.005, left_pos.x0 - panel_gap_x),
        min(0.965, left_pos.y1 + panel_gap_y),
        "A",
        fontsize=24,
        fontweight="bold",
        ha="right",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
    )
    fig.text(
        max(0.005, right_x0 - panel_gap_x),
        min(0.965, right_y1 + panel_gap_y),
        "B",
        fontsize=24,
        fontweight="bold",
        ha="right",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
    )

    save_all(fig, out_dir, "Figure3_Alt_Landscape_RoguesGallery")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build alternative Figure 3: Landscape + Rogues' Gallery.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(RESULTS / "paper_figures_2026-02-12_f3_alt_gallery"),
    )
    args = parser.parse_args()

    set_style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ligands, top = build_data()
    make_alt_figure(out_dir, all_ligands, top)

    summary = {
        "top_n": int(len(top)),
        "top_alias": top["alias"].tolist(),
        "docking_ranks": [int(x) for x in top["docking_rank"].tolist()],
        "risk_ranks": [int(x) for x in top["risk_rank"].tolist()],
    }
    (out_dir / "Figure3_alt_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Exported to: {out_dir}")


if __name__ == "__main__":
    main()
