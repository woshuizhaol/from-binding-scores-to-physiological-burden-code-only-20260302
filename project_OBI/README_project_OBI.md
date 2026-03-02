# From Binding Scores to Physiological Burden

Reproducible pipeline implementing:

1. PFAS ligand preparation (`neutral` + `anionic`)
2. Protein receptor preparation and docking box generation
3. Large-scale docking with Vina
4. `ΔG -> Kd` conversion and calibration using experimental constraints
5. NHANES exposure modeling
6. OBI family indices (`TTII`, `RTII`, `OBI_total`) and top-driver decomposition
7. QSAR for intrinsic burden potential (`OBI_ref`)
8. Kron-RLS style target extrapolation
9. External validation against EPA thyroid screening dataset

## Run

```bash
source .venv/bin/activate
bash run_pipeline.sh anionic
```

Optional environment variables:

- `WORKERS` (default `24`)
- `EXHAUST` (default `8`, Vina exhaustiveness)

## Output structure

- `data_processed/ligands_3d/`: ligand manifest, SDF/PDBQT
- `data_processed/receptors_prepared/`: cleaned receptors and docking boxes
- `data_processed/docking_scores/<state>/`: site-level docking logs and summary
- `data_processed/Kd_matrices/<state>/`: site and target-level Kd matrix
- `data_processed/exposure_models/`: NHANES concentration distributions
- `data_processed/indices_OBI/<state>/`: TTII/RTII/OBI and driver list
- `models/qsar/<state>/`: QSAR metrics and feature importance
- `models/kronrls/<state>/`: LOTO extrapolation metrics and predictions
- `data_processed/validation/<state>/`: external validation metrics
- `results/reports/`: markdown summary report

