#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, MODELS, OBI_COMPONENT_WEIGHTS, PHYSIOLOGY, RENAL_WEIGHTS, RESULTS


THYROID_TARGETS = ["TBG", "TTR", "HSA"]
RENAL_TARGETS = ["OAT1", "OAT4", "URAT1"]

ABBREV_BY_DTXSID = {
    "DTXSID8031863": "PFNA",
    "DTXSID8031865": "PFOA",
    "DTXSID3031864": "PFOS",
    "DTXSID7040150": "PFHxS",
    "DTXSID3031860": "PFDA",
    "DTXSID10624392": "MeFOSAA",
    "DTXSID8047553": "PFUnDA",
}


def build_sample_ligand_table() -> pd.DataFrame:
    exposure = pd.read_csv(DATA_PROCESSED / "exposure_models" / "exposure_samples_molar.csv")
    var_map = pd.read_csv(DATA_PROCESSED / "exposure_models" / "nhanes_variable_to_ligand.csv")

    seqn = exposure["SEQN"].astype(int).to_numpy()
    out: Dict[str, np.ndarray] = {}
    for _, row in var_map.iterrows():
        lig = str(row["ligand_id"])
        col = f"{row['variable']}_M"
        if col not in exposure.columns:
            continue
        vals = exposure[col].fillna(0.0).to_numpy(dtype=float)
        out[lig] = out.get(lig, 0.0) + vals

    df = pd.DataFrame({"SEQN": seqn, "WTSBAPRP": exposure["WTSBAPRP"].to_numpy(dtype=float)})
    for lig, vals in out.items():
        df[lig] = vals
    return df


def weighted_bootstrap_ci(
    values: np.ndarray,
    weights: np.ndarray,
    n_boot: int = 3000,
    seed: int = 2026,
) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    weights = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    if len(values) == 0:
        return float("nan"), float("nan")
    if np.sum(weights) <= 0:
        q = np.percentile(values, [2.5, 97.5])
        return float(q[0]), float(q[1])
    p = weights / np.sum(weights)
    n = len(values)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.choice(n, size=n, replace=True, p=p)
        boot[i] = float(np.mean(values[idx]))
    q = np.percentile(boot, [2.5, 97.5])
    return float(q[0]), float(q[1])


def compute_top1_driver_stats(
    kd: pd.DataFrame,
    manifest: pd.DataFrame,
    n_boot: int = 3000,
) -> Tuple[pd.DataFrame, float, int]:
    sample_idx = pd.read_csv(DATA_PROCESSED / "indices_OBI" / "anionic" / "sample_indices.csv").set_index("SEQN")
    sample_lig = build_sample_ligand_table().set_index("SEQN")
    thyroid_meta = json.loads(
        (DATA_PROCESSED / "indices_OBI" / "anionic" / "thyroid_weights_used.json").read_text(encoding="utf-8")
    )
    thyroid_weights = thyroid_meta["weights"]

    n_top = max(1, int(np.ceil(len(sample_idx) * 0.01)))
    high = sample_idx.sort_values("OBI_total", ascending=False).head(n_top).copy()
    threshold = float(high["OBI_total"].min())
    seqn_order = high.index.to_list()
    weights_top = high["WTSBAPRP"].to_numpy(dtype=float)

    kd_idx = kd.set_index("ligand_id")
    hsa_col = "HSA_Kd_M"
    hsa_median = float(np.nanmedian(kd_idx[hsa_col].to_numpy(dtype=float)))
    fu: Dict[str, float] = {}
    for lig, row in kd_idx.iterrows():
        kd_hsa = float(row[hsa_col]) if pd.notna(row[hsa_col]) and row[hsa_col] > 0 else hsa_median
        fu[lig] = 1.0 / (1.0 + PHYSIOLOGY["HSA_M"] / kd_hsa)

    kd_t4 = {
        "HSA": PHYSIOLOGY["Kd_T4_HSA_M"],
        "TTR": PHYSIOLOGY["Kd_T4_TTR_M"],
        "TBG": float(thyroid_meta.get("Kd_T4_TBG_M", PHYSIOLOGY["Kd_T4_TBG_M"])),
    }

    obi_by_lig: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_top, dtype=float))
    ttii_by_lig: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_top, dtype=float))
    weighted_sum_by_lig: Dict[str, float] = defaultdict(float)
    total_weighted = 0.0

    for i, seqn in enumerate(seqn_order):
        if seqn not in sample_lig.index:
            continue
        row = high.loc[seqn]
        w = float(row["WTSBAPRP"])
        t4_free = float(row["T4_free_with_pfas_M"])

        lig_conc = sample_lig.loc[seqn].drop(labels=["WTSBAPRP"], errors="ignore")
        lig_conc = lig_conc[lig_conc > 0]
        if lig_conc.empty:
            continue

        free_conc = {lig: float(val) * fu.get(lig, 1.0) for lig, val in lig_conc.items()}

        cl: Dict[str, float] = {}
        for t in THYROID_TARGETS + RENAL_TARGETS:
            kd_col = hsa_col if t == "HSA" else f"{t}_Kd_M"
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
                kd_col = hsa_col if t == "HSA" else f"{t}_Kd_M"
                kd_val = kd_idx.at[lig, kd_col] if kd_col in kd_idx.columns else np.nan
                if pd.isna(kd_val) or kd_val <= 0:
                    continue
                theta = (c_free / float(kd_val)) / (1.0 + t4_free / kd_t4[t] + cl[t])
                t_contrib += thyroid_weights[t] * theta

            r_contrib = 0.0
            for t in RENAL_TARGETS:
                kd_col = f"{t}_Kd_M"
                kd_val = kd_idx.at[lig, kd_col] if kd_col in kd_idx.columns else np.nan
                if pd.isna(kd_val) or kd_val <= 0:
                    continue
                term = (c_free / float(kd_val)) / (1.0 + cl[t])
                r_contrib += RENAL_WEIGHTS[t] * term

            obi = OBI_COMPONENT_WEIGHTS["TTII"] * t_contrib + OBI_COMPONENT_WEIGHTS["RTII"] * r_contrib
            obi_by_lig[lig][i] = obi
            ttii_by_lig[lig][i] = t_contrib
            weighted_sum_by_lig[lig] += w * obi
            total_weighted += w * obi

    rows: List[Dict[str, object]] = []
    norm = max(total_weighted, 1e-30)
    for lig, arr in obi_by_lig.items():
        if weighted_sum_by_lig[lig] <= 0:
            continue
        t_arr = ttii_by_lig[lig]
        obi_mean = float(np.average(arr, weights=weights_top))
        ttii_mean = float(np.average(t_arr, weights=weights_top))
        obi_ci = weighted_bootstrap_ci(arr, weights_top, n_boot=n_boot, seed=2026 + abs(hash(lig)) % 1000)
        ttii_ci = weighted_bootstrap_ci(t_arr, weights_top, n_boot=n_boot, seed=4026 + abs(hash(lig)) % 1000)
        rows.append(
            {
                "ligand_id": lig,
                "OBI_mean_top1": obi_mean,
                "OBI_ci_low_top1": obi_ci[0],
                "OBI_ci_high_top1": obi_ci[1],
                "TTII_mean_top1": ttii_mean,
                "TTII_ci_low_top1": ttii_ci[0],
                "TTII_ci_high_top1": ttii_ci[1],
                "Contribution_pct_top1": 100.0 * weighted_sum_by_lig[lig] / norm,
            }
        )

    out = pd.DataFrame(rows).sort_values("Contribution_pct_top1", ascending=False).reset_index(drop=True)
    out["Risk_rank"] = np.arange(1, len(out) + 1)
    out = out.merge(manifest[["ligand_id", "DTXSID", "preferred_name"]], on="ligand_id", how="left")
    return out, threshold, n_top


def format_mean_ci(mean: float, low: float, high: float, sci: bool = False) -> str:
    if sci:
        return f"{mean:.2e} [{low:.2e}, {high:.2e}]"
    return f"{mean:.6f} [{low:.6f}, {high:.6f}]"


def bold_p_if_sig(p: float) -> str:
    txt = f"{p:.3f}"
    return f"**{txt}**" if p < 0.05 else txt


def build_table1(out_dir: Path, n_boot: int = 3000) -> Tuple[pd.DataFrame, Dict[str, float]]:
    kd = pd.read_csv(DATA_PROCESSED / "Kd_matrices" / "anionic" / "kd_target_matrix.csv")
    manifest = pd.read_csv(DATA_PROCESSED / "ligands_3d" / "ligand_manifest.csv")
    drivers, thr, n_top = compute_top1_driver_stats(kd, manifest, n_boot=n_boot)

    dock = pd.read_csv(DATA_PROCESSED / "docking_scores" / "anionic" / "docking_summary.csv")
    dock = dock[dock["ok"] == 1].copy()
    gmin = dock.groupby("ligand_id")["affinity_kcal_mol"].min().rename("Docking_affinity_global_kcal_mol")
    # Rank: more negative docking score = stronger affinity (rank 1 strongest)
    g_rank = gmin.rank(method="min", ascending=True).astype(int).rename("Docking_rank_global")
    ttr = dock[dock["target"] == "TTR"].groupby("ligand_id")["affinity_kcal_mol"].min().rename("Docking_affinity_TTR_kcal_mol")
    hsa = dock[dock["target"] == "HSA"].groupby("ligand_id")["affinity_kcal_mol"].min().rename("Docking_affinity_HSA_kcal_mol")

    df = drivers.merge(gmin, left_on="ligand_id", right_index=True, how="left")
    df = df.merge(g_rank, left_on="ligand_id", right_index=True, how="left")
    df = df.merge(ttr, left_on="ligand_id", right_index=True, how="left")
    df = df.merge(hsa, left_on="ligand_id", right_index=True, how="left")
    df["Chemical_abbrev"] = df["DTXSID"].map(ABBREV_BY_DTXSID).fillna("")
    df["Chemical_name_abbrev"] = df.apply(
        lambda r: f"{r['preferred_name']} ({r['Chemical_abbrev']})" if r["Chemical_abbrev"] else str(r["preferred_name"]),
        axis=1,
    )
    df["Rank_shift"] = df["Docking_rank_global"] - df["Risk_rank"]

    df = df[
        [
            "Risk_rank",
            "Chemical_name_abbrev",
            "Chemical_abbrev",
            "preferred_name",
            "ligand_id",
            "DTXSID",
            "OBI_mean_top1",
            "OBI_ci_low_top1",
            "OBI_ci_high_top1",
            "TTII_mean_top1",
            "TTII_ci_low_top1",
            "TTII_ci_high_top1",
            "Contribution_pct_top1",
            "Docking_affinity_TTR_kcal_mol",
            "Docking_affinity_HSA_kcal_mol",
            "Docking_rank_global",
            "Rank_shift",
        ]
    ].sort_values("Risk_rank")

    out_csv = out_dir / "Table1_Risk_Drivers_RankShift.csv"
    df.to_csv(out_csv, index=False)

    md_rows = []
    for _, r in df.iterrows():
        md_rows.append(
            {
                "Risk Rank": int(r["Risk_rank"]),
                "Chemical Name (abbr)": r["Chemical_name_abbrev"],
                "Chemical ID": r["ligand_id"],
                "Biological Burden (OBI, mean [95% CI])": format_mean_ci(
                    r["OBI_mean_top1"], r["OBI_ci_low_top1"], r["OBI_ci_high_top1"], sci=True
                ),
                "TTII (mean [95% CI])": format_mean_ci(
                    r["TTII_mean_top1"], r["TTII_ci_low_top1"], r["TTII_ci_high_top1"], sci=True
                ),
                "Contrib. to Top1% OBI (%)": f"{r['Contribution_pct_top1']:.1f}",
                "Docking Affinity (TTR, kcal/mol)": f"{r['Docking_affinity_TTR_kcal_mol']:.3f}",
                "Docking Rank": int(r["Docking_rank_global"]),
                "Rank Shift (Dock-Risk)": f"{int(r['Rank_shift']):+d}",
            }
        )
    md_df = pd.DataFrame(md_rows)
    table_md = md_df.to_markdown(index=False)
    notes = (
        f"Top 1% high-risk threshold (OBI_total): {thr:.4f}; n={n_top}. "
        "Contribution(%) is normalized within Top 1% group. "
        "Positive rank shift indicates risk underestimation by docking alone."
    )
    (out_dir / "Table1_Risk_Drivers_RankShift.md").write_text(
        "# Table 1. Risk Drivers & Rank Shift\n\n" + notes + "\n\n" + table_md + "\n",
        encoding="utf-8",
    )

    meta = {"top1_threshold": thr, "top1_n": n_top}
    return df, meta


def build_table2(out_dir: Path) -> pd.DataFrame:
    qsar = pd.read_csv(MODELS / "qsar" / "anionic" / "metrics_OBI_ref_summary.csv")
    qsar_rep = pd.read_csv(MODELS / "qsar" / "anionic" / "metrics_OBI_ref_repeats.csv")
    qsar_pred = pd.read_csv(MODELS / "qsar" / "anionic" / "test_predictions_OBI_ref.csv")
    rf = qsar[(qsar["model"] == "RandomForest") & (qsar["split"] == "test")].iloc[0]
    qsar_n_test = int(qsar_pred["ligand_id"].nunique())
    qsar_n_repeats = int(qsar_rep["repeat"].nunique())

    loto = pd.read_csv(MODELS / "kronrls" / "anionic" / "loto_metrics.csv")
    urat = loto[loto["holdout_target"] == "URAT1"].iloc[0]

    val = json.loads((DATA_PROCESSED / "validation" / "anionic" / "validation_metrics.json").read_text(encoding="utf-8"))

    rows = [
        {
            "Panel": "A",
            "Module": "QSAR (OBI_ref)",
            "Subset": f"Scaffold split, test ({qsar_n_repeats} repeats)",
            "N": qsar_n_test,
            "Primary Metric": f"R2_log = {rf['r2_log_mean']:.3f} ± {rf['r2_log_std']:.3f}",
            "Secondary Metric": f"RMSE_log = {rf['rmse_log_mean']:.3f} ± {rf['rmse_log_std']:.3f}",
            "Tertiary Metric": f"MAE_log = {rf['mae_log_mean']:.3f} ± {rf['mae_log_std']:.3f}",
            "Notes": f"N is test compounds per split; {qsar_n_repeats} random splits",
        },
        {
            "Panel": "A",
            "Module": "KronRLS (LOTO)",
            "Subset": "Mean across 8 targets",
            "N": int(loto.shape[0]),
            "Primary Metric": f"Spearman rho = {loto['spearman'].mean():.3f}",
            "Secondary Metric": f"C-index = {loto['cindex'].mean():.3f}",
            "Tertiary Metric": "Leave-one-target-out extrapolation",
            "Notes": "Cross-target transferability",
        },
        {
            "Panel": "A",
            "Module": "KronRLS (LOTO)",
            "Subset": "URAT1 holdout",
            "N": int(urat["n_eval"]),
            "Primary Metric": f"Spearman rho = {urat['spearman']:.3f}",
            "Secondary Metric": f"C-index = {urat['cindex']:.3f}",
            "Tertiary Metric": f"RMSE = {urat['rmse']:.3f}",
            "Notes": "Hardest renal target",
        },
    ]

    for subset in ["all_enzymes", "human_only"]:
        s = val[subset]
        rows.append(
            {
                "Panel": "B",
                "Module": "External validation (OBI_ref vs EPA activity)",
                "Subset": subset,
                "N": int(s["n_matched"]),
                "Primary Metric": f"Spearman rho = {s['OBI_ref_spearman_activity_rho']:.3f} (p={bold_p_if_sig(s['OBI_ref_spearman_activity_p'])})",
                "Secondary Metric": f"ROC AUC active30 = {s['OBI_ref_roc_auc_active30']:.3f}; PR AUC active30 = {s['OBI_ref_pr_auc_active30']:.3f}",
                "Tertiary Metric": f"pACC30 rho = {s['OBI_ref_spearman_pacc30_rho']:.3f} (p={bold_p_if_sig(s['OBI_ref_spearman_pacc30_p'])}, n={int(s['OBI_ref_n_pacc30'])})",
                "Notes": "Active30 reported per robustness strategy",
            }
        )

    df = pd.DataFrame(rows)
    out_csv = out_dir / "Table2_Integrated_Model_Performance_Validation.csv"
    df.to_csv(out_csv, index=False)

    (out_dir / "Table2_Integrated_Model_Performance_Validation.md").write_text(
        "# Table 2. Integrated Model Performance & External Validation\n\n"
        + "Note: External classification uses Active30 metrics (ROC/PR AUC) to avoid unstable near-random Active20 behavior.\n\n"
        + df.to_markdown(index=False)
        + "\n",
        encoding="utf-8",
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Table 1 and Table 2 from pipeline outputs.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(RESULTS / "paper_tables_2026-02-12"),
    )
    parser.add_argument("--bootstrap", type=int, default=3000, help="Bootstrap iterations for Table 1 CI.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t1, meta = build_table1(out_dir, n_boot=args.bootstrap)
    t2 = build_table2(out_dir)

    summary = {
        "table1_rows": int(t1.shape[0]),
        "table2_rows": int(t2.shape[0]),
        "table1_top1_threshold": float(meta["top1_threshold"]),
        "table1_top1_n": int(meta["top1_n"]),
    }
    (out_dir / "tables_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Exported: {out_dir}")


if __name__ == "__main__":
    main()
