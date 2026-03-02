# From Binding Scores to Physiological Burden

This repository provides the analysis pipeline and scripts used in the study.

## Included
- `project_OBI/src/` : all pipeline scripts (`01`-`14`)
- `project_OBI/run_pipeline.sh` : main pipeline entry script
- `project_OBI/README_project_OBI.md` : original project readme snapshot

## Data Preparation
- Place required input files under `project_OBI/data_raw/` according to `project_OBI/src/config.py`.
- Run outputs are generated under `project_OBI/data_processed/`, `project_OBI/models/`, and `project_OBI/results/`.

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
- Data paths and target configuration are defined in `project_OBI/src/config.py`.
