# From Binding Scores to Physiological Burden (Code Only)

This repository contains code only (no raw data, no processed data, no result artifacts).

## Included
- `project_OBI/src/` : all pipeline scripts (`01`-`14`)
- `project_OBI/run_pipeline.sh` : main pipeline entry script
- `project_OBI/README_project_OBI.md` : original project readme snapshot

## Not Included
- Raw datasets (`.sdf`, `.xpt`, `.xlsx`, etc.)
- Intermediate/processed outputs (`data_processed/`, `models/`, `results/`)
- Any local execution cache or environment files

## Pipeline Overview
1. Ligand preparation
2. Receptor/box preparation
3. Docking
4. Score-to-Kd calibration
5. NHANES exposure processing
6. TTII/RTII/OBI computation
7. QSAR modeling
8. KronRLS extrapolation
9. External validation
10. Report generation
11. Redocking
12. Audit checks
13. Paper figure generation
14. Paper table generation

## Run (after preparing your own data)
```bash
cd project_OBI
bash run_pipeline.sh anionic
```

## Notes
- This is a code-only publication companion repository.
- Data paths and target configuration are defined in `project_OBI/src/config.py`.
