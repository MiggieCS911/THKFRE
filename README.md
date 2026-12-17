# TH-KFRE-VJ: 2-year Kidney Failure Risk Equation in a Thai CKD cohort

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23552962.svg)](https://doi.org/10.5281/zenodo.23552962)

Analysis code for the validation of the published 2-year Kidney Failure Risk Equations (KFRE;
4-variable, 6-variable and pooled) and the updating of the 4-variable equation at a 2-year horizon in patients with CKD stage 3-5 (non-dialysis),
Faculty of Medicine Vajira Hospital, Bangkok.

Study plan (written before the analysis): `docs/THKFRE_research_plan.md`. Reporting follows TRIPOD+AI.

## Data
Patient-level data are not included in this repository. Place the raw extract at
`../data/validation_dataset_ThaiKFRE.xlsx` (one folder above the repository), or point to it with
an environment variable:
```bash
export THKFRE_DATA=/path/to/validation_dataset_ThaiKFRE.xlsx
```
De-identified data are available from the corresponding author on reasonable request with
approval of the institutional review board.

## TH-KFRE-VJ v1.0
```
LP   = -0.2201 x (age/10 - 7.036) + 0.2467 x (male - 0.5642)
       - 0.5567 x (eGFR/5 - 7.222) + 0.4510 x (ln UACR[mg/g] - 5.137)     (published 4-variable KFRE)
2-year risk of kidney failure = 1 - 0.99464 ^ exp(1.343 x LP)
```
Use with eGFR from the 2009 CKD-EPI creatinine equation (the equation used to derive TH-KFRE-VJ),
eGFR < 60 mL/min/1.73 m2 and a measured UACR in mg/g (enter results below the detection
limit as 1 mg/g). Worked example: a 60-year-old man with eGFR 20 and UACR 1000 mg/g has
LP = 2.928 and a 2-year risk of 24.0% (27.1% with the published non-North American KFRE).

## Online calculator
`docs/index.html`, published at https://miggiecs911.github.io/THKFRE/. It gives the 2-year risk from
the published KFRE (North American and non-North American) and TH-KFRE-VJ. When eGFR is calculated
from serum creatinine, the calculator uses the 2009 CKD-EPI equation. `tests/test_calculator.js`
checks it against the Python implementation.

## How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_core.py          # 10 quick checks (~5 s)
python tests/test_finegray.py      # Python Cox / Fine-Gray vs R (needs the data file)
python run_all.py                  # whole analysis, ~20 min on 2 cores (bootstrap is the slow step)
python run_all.py --quick          # smoke test with 50 bootstrap resamples (not the published numbers)
```
Every script writes its numbers to `outputs/logs/`, tables to `outputs/tables/`,
figures to `outputs/figures/` and the manuscript to `outputs/manuscript/`.

## Scripts
| Script | Purpose | Status |
|---|---|---|
| `run_all.py` | Runs every step in order, logs run times | done |
| `01_clean_data.py` | Apply cleaning rules, freeze cohort, de-identify | done |
| `02_validate_original.py` | External validation of published KFRE (NA and non-NA) | done |
| `03_update_models.py` | Updating ladder: recalibration, Cox and Fine-Gray refit, LR tests | done |
| `04_bootstrap_validation.py` | Bootstrap optimism correction (1,000x); also a temporal validation 2021->2022, which is not reported in the revised manuscript | done |
| `05_clinical_utility.py` | Threshold performance, reclassification, decision curves (TH-KFRE-VJ v1.0 vs published KFRE) | done |
| `06_subgroups_sensitivity.py` | Subgroups (age, sex, eGFR, UACR) and sensitivity analyses | done |
| `09_revision_R1.py` | Peer review round 1: calibration-in-the-large, pooled CKD-PC 4-variable equation (Table S4) | done |
| `10_revision_R2.py` | Peer review round 1 (file name from the original numbering): confidence intervals for cumulative incidence and Table 2, alternative eGFR equations (Table S5), Thai guideline and eGFR criteria (Table S6, Figure 4) | done |
| `11_revision_R2.py` | Peer review round 2: all published 2-year equations (4-variable North American, non-North American and pooled; 6-variable North American, non-North American and pooled) with CKD-EPI 2009 and 2021 eGFR (Table 2, Table S1), thresholds 5/10/20/40% for every equation (Tables 4 and S3), decision curves, data checks (index eGFR, follow-up). Needs the R2.1 data extract (diabetes, hypertension); bootstrap is resumable | done |
| `07_figures.py` | Figures 1-5 for BMC Nephrology (85/170 mm, 300 dpi, embedded fonts); needs the output of `10_revision_R2.py` | done |
| `08_tables.py` | Tables 1-4 and Additional file 1 (Tables S1-S4) as Word tables | done |
| `manuscript/build_manuscript.py` | Manuscript draft, numbers pulled from outputs (added to the public repository after publication) | private |
| `manuscript/build_tripod_checklist.py` | TRIPOD+AI checklist (added after publication) | private |

## Verification
- `tests/test_finegray.py` reproduces R `coxph` (Cox) and `survival::finegray` + `coxph`
  (Fine-Gray) coefficients (max difference < 1e-6). The Fine-Gray model is implemented in
  `thkfre/finegray.py` because no standard Python package provides it.
- `tests/test_core.py` checks the KFRE equation against the risks in the hospital file, the
  non-North American baseline against Tangri 2016, the TH-KFRE-VJ equation, and the statistical
  functions on simulated data (Aalen-Johansen = Kaplan-Meier without competing events,
  Fine-Gray = Cox without competing events, Harrell C extremes, unit calibration slope).
- Reproducibility (16 Oct 2026): a clean run from the raw data reproduced every table, log,
  Word document and figure pixel-for-pixel (Python 3.13, 22 min on 2 cores). On a second
  machine (Python 3.10, different package versions) steps 01-03, 05 and 06 agreed with the
  reference outputs to within 5e-13, and steps 04 (short bootstrap), 07, 08 and the
  manuscript scripts ran without error.

All analysis choices (paths, horizon, seeds, cleaning rules, KFRE coefficients)
are in `thkfre/config.py`.

## Outputs included in this repository
Aggregate results only: `outputs/tables/*.csv` (performance, coefficients, calibration groups,
decision curves, subgroups; no patient-level rows), `outputs/figures/` and `outputs/logs/`.
Patient-level files (`outputs/derived/`) are excluded by `.gitignore`.

## Version history
- **1.2.0 (17 December 2026)**: second revision (BMC Nephrology). Added `11_revision_R2.py`: validation
  of every published 2-year equation (4-variable and 6-variable, North American, non-North American and
  pooled, with baseline survivals from Tangri et al. JAMA 2016, eAppendix 2), with eGFR from CKD-EPI
  2009 and 2021, and threshold analysis at 5%, 10%, 20% and 40%. The 8-variable equation was not
  evaluated (serum albumin missing for 81% of patients). The full refit (models M3a/M3b in
  `03_update_models.py` and `04_bootstrap_validation.py`) is still computed but is no longer reported;
  updating is reported as two steps (baseline risk; baseline risk and slope). TH-KFRE-VJ and the
  calculator are unchanged. Added `.gitignore`.
- **1.1.0 (3 December 2026)**: revision after peer review (BMC Nephrology). The equation is renamed
  TH-KFRE-VJ (KFRE recalibrated in Thai patients at Vajira Hospital); its coefficients are unchanged.
  Added `09_revision_R1.py` and `10_revision_R2.py`; Figure 1 redrawn with all exclusions before the
  eligibility step; Figure 4 adds the Thai guideline criteria; the calculator now calculates eGFR with
  the 2009 CKD-EPI equation (version 1.0 used the 2021 equation, which is not the equation used to
  derive TH-KFRE-VJ). Internal data and table labels still read "TH-KFRE".
- **1.0.0 (16 October 2026)**: version accompanying the original submission.

## Citation and licence
Please cite the accompanying paper (see `CITATION.cff`). The DOI badge above always resolves to the latest archived version on Zenodo. Code released under the MIT licence.
