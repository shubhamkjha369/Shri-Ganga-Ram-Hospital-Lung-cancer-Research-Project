# SGRH Lung Cancer Immunotherapy (ICI) Research & Clinical Decision Support System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://sgrh-lung-cancer-predictor.streamlit.app/)
[![Docker Container](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)]
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Format: Strict Excel](https://img.shields.io/badge/Format-Strict_Excel_.xlsx-217346?logo=microsoftexcel&logoColor=white)](#strict-data-deliverable-policy)

Comprehensive translational oncology research and production AI clinical decision support system analyzing multi-omic biomarkers, clinical dynamics, and therapeutic outcomes for advanced non-small cell lung cancer (NSCLC) patients treated with Immune Checkpoint Inhibitor (ICI) therapy at Sir Ganga Ram Hospital (SGRH).

---

## Table of Contents
- [Project Overview](#project-overview)
- [System Architecture & Production Web App](#system-architecture--production-web-app)
- [Quick Start: Local & Docker Deployment](#quick-start-local--docker-deployment)
- [Repository Structure](#repository-structure)
- [Key Translational Research Findings](#key-translational-research-findings)
  - [1. Statistical Hypothesis Testing & Separation Analysis](#1-statistical-hypothesis-testing--separation-analysis)
  - [2. Survival Analysis (Kaplan-Meier & Cox Proportional Hazards)](#2-survival-analysis-kaplan-meier--cox-proportional-hazards)
  - [3. Predictive Machine Learning Benchmark (p >> n Regime)](#3-predictive-machine-learning-benchmark-p--n-regime)
  - [4. Permutation Significance Testing (1,000 Shuffles)](#4-permutation-significance-testing-1000-shuffles)
  - [5. SHAP Interpretability & Multi-Omic Interaction Signatures](#5-shap-interpretability--multi-omic-interaction-signatures)
- [Extreme Adversarial Stress Testing & Pipeline Hardening](#extreme-adversarial-stress-testing--pipeline-hardening)
- [Strict Data Deliverable Policy](#strict-data-deliverable-policy)
- [Citation & Reproducibility](#citation--reproducibility)

---

## Project Overview

- **Cohort:** 64 advanced lung cancer patients ($N = 64$) receiving anti-PD-1 monoclonal antibodies (**Nivolumab**: 59.4%, **Pembrolizumab**: 40.6%) at Sir Ganga Ram Hospital.
- **Primary Endpoint:** RECIST 1.1 Objective Therapeutic Response ($R = 34$ Responders [53.1%], $NR = 30$ Non-Responders [46.9%]).
- **Secondary Endpoints:** Progression-Free Survival (PFS), Overall Survival (OS), Recurrence status, Vital status.
- **Multi-Omics Assays:**
  - **Circulating Proteomics:** 92-plex Immuno-Oncology panel (Olink Target 96 IO, NPX $log_2$ scale) + 5 PCA components explaining 72.3% variance.
  - **Small-Molecule Metabolomics:** 5 targeted markers (mass spectrometry peak areas, $log_2$; exploratory quadratic `sample_id` residuals `_detrended` excluded from leakage-hardened prediction) + fold-local PCA components.
  - **Hematological Kinetics:** Baseline Complete Blood Counts (CBC), Neutrophil-to-Lymphocyte Ratios (NLR), derived NLR (dNLR), Monocyte-to-Lymphocyte Ratio (MLR), and Systemic Immune-Inflammation Index (SII); on-treatment CBC/NLR changes retained for landmark KM exploration only and purged from baseline prediction.
  - **Tumor Genomics & Pathology:** Tissue PD-L1 IHC TPS (discrete strata `0%`, `30%`, `60%`), Tumor Mutational Burden (TMB mut/Mb), Microsatellite Instability (MSI), TP53 mutation, and Desmocollin-3.
- **Dimensionality & Hardening Regimes:** Evaluates the leakage-hardened pre-treatment fold-local matrix (`p = 95`: 81 direct baseline features + 14 fold-local pathway/PCA scores) and `Pre-81 Direct` (`p = 81`), and distills the strictly baseline **6-analyte sparse panel** (`PD-L1 IHC TPS`, `4-Hydroxy-butanone`, `Sphingosine 1-Phosphate`, `Gentisic Acid`, Olink `TNF`, `TMB`) alongside **6-covariate baseline Cox models** (`4-HB + PD-L1 + TMB + Stage IV + Age + baseNLR`) deployed in [`app.py`](app.py) and [`pipeline.py`](pipeline.py) (`v2.0.0-hardened-6panel`).

---

## System Architecture & Production Web App

The project features a **containerized Streamlit clinical decision support system** ([`app.py`](app.py), [`pipeline.py`](pipeline.py)) designed with a clean, medical light theme (cyan/teal/slate palette) for oncologists and molecular tumor boards:

```mermaid
flowchart LR
    A["Uploaded Cohort (.xlsx/.csv) or Manual N=1 Baseline Entry"] --> B["Clinical Ingestion, Raw-to-log2 & Audit"]
    B --> C["6-Analyte Baseline Matrix Alignment & Imputation"]
    B --> D["6-Covariate Baseline Cox Alignment (4-HB, PD-L1, TMB, Stage IV, Age, baseNLR)"]
    C --> E["6-Analyte Champion Consensus (v2.0.0-hardened-6panel)"]
    E --> G1["ElasticNet Logistic (l1=0.05, C=2.0)"]
    E --> G2["Sparse Random Forest (k=6)"]
    C --> H["Exact 6-Analyte Linear SHAP Attribution"]
    H --> H1["SGRH Reference Training Background (N=64)"]
    D --> I["Baseline-Only Cox Survival Projections"]
    I --> I1["Individual S(t) Curve (0-730 Days)"]
    I --> I2["Personalized Median PFS / OS & 6m/12m Survival"]
```

### Key Application Capabilities
1. **Automated Clinical Ingestion & Audit:** Robust fuzzy header mapping, automatic column collision deduplication, BMI recalculation, raw-to-log2 peak-area handling, interactive single-patient (`N=1`) baseline entry, and temporal survival inversion repair ($PFS = \min(PFS, OS)$).
2. **Dual-Model 6-Analyte Consensus Triage:** Evaluates the strictly pre-treatment **6-Analyte ElasticNet Logistic Regression** and **6-Analyte Sparse Random Forest** to generate calibrated response probabilities and risk tiering (*High Confidence Responder*, *Guarded / Intermediate*, *High Risk Non-Responder*).
3. **Exact Linear SHAP Biological Explainability:** Patient-specific attributions across the 6 baseline panel analytes powered by `shap.LinearExplainer` and a pre-computed reference cohort background ([`models/shap_background.joblib`](models/shap_background.joblib)), ensuring exact explanations even for an isolated single patient ($N=1$).
4. **Baseline-Only Individualized Cox Survival Modeling:** Dynamic calculation of patient-specific continuous survival curves $S(t)$ from Day 0 to Day 730, 6-month/12-month survival probabilities, and expected median PFS/OS days using strictly pre-treatment covariates (`4-HB + PD-L1 + TMB + Stage IV + Age + baseNLR`).
5. **Within-PD-L1 & Exploratory Multi-Omic Profiling:** Interactive Within-PD-L1 `log2(4-HB)` stratification (highlighting the intermediate PD-L1 `1-49%` / `30%` stratum), TMB $\times$ PD-L1 quadrants, demographics, histology distribution, and exploratory Olink Proteomics PCA projections (explicitly disconnected from inference).
6. **One-Click Clinical Decision Export:** Instant export of the full clinical decision matrix strictly as an Excel workbook (`.xlsx`).

---

## Quick Start: Local & Docker Deployment

### Option A: Run Locally with Python

```powershell
# 1. Clone repository
git clone https://github.com/shubhamkjha369/Shri-Ganga-Ram-Hospital-Lung-cancer-Research-Project.git
cd Shri-Ganga-Ram-Hospital-Lung-cancer-Research-Project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit Clinical Decision Support App
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### Option B: Deploy with Docker & Docker Compose

```bash
# Build and run with Docker Compose
docker compose up --build -d

# Or build with standard Docker CLI
docker build -t sgrh-immunopredict:latest .
docker run -d -p 8501:8501 --name sgrh_app sgrh-immunopredict:latest
```
Access the application at `http://localhost:8501` (healthcheck endpoint at `http://localhost:8501/_stcore/health`).

---

## Repository Structure

```
SGRH-Lung Cancer/
├── .dockerignore                                      # Docker build exclusions
├── .gitignore                                         # Git tracking ignore rules
├── Dockerfile                                         # Multi-stage Python 3.11-slim container definition
├── LICENSE                                            # MIT Open Source License
├── README.md                                          # Master documentation and research report
├── app.py                                             # Streamlit interactive clinical decision support app
├── docker-compose.yml                                 # Docker Compose orchestration service
├── pipeline.py                                        # Production clinical inference, SHAP & survival engine
├── requirements.txt                                   # Locked Python dependencies
│
├── data/
│   ├── raw/
│   │   └── ICI.xlsx                                   # Original immutable clinical cohort (N=64, 146 cols)
│   └── processed/
│       ├── ICI_cleaned.xlsx                           # Standardized cohort with randomized rows (180 cols)
│       ├── ICI_featured.xlsx                          # Complete multi-omic engineered dataset (239 features)
│       ├── ICI_modeling_ready.xlsx                    # Upstream 117-col superset (before Pre-81/Pre-95/k=6 purge)
│       ├── data_dictionary.json                       # Comprehensive feature dictionary and ontologies
│       ├── ml_benchmark_results.xlsx                  # 6-classifier repeated CV benchmark & permutation test
│       ├── sensitivity_audit_results.xlsx             # MS batch, subgroup, PD-L1-free & clinical-confounder audits
│       ├── shap_feature_importance.xlsx               # Global SHAP importance and interaction synergies
│       └── statistical_and_survival_models.xlsx       # Multivariate logistic, KM curves, and baseline Cox PH models
│
├── models/                                            # Serialized production assets
│   ├── cox_os.joblib                                  # Baseline-only 6-covariate Cox PH model for OS (C=0.7924)
│   ├── cox_pfs.joblib                                 # Baseline-only 6-covariate Cox PH model for PFS (C=0.7921)
│   ├── elasticnet_model.joblib                        # Champion 6-analyte baseline ElasticNet classifier (5x5 Nested CV AUC=0.9906)
│   ├── hardening_delta_log.csv                          # Transparent pre- vs post-hardening metric delta log
│   ├── km_os_nr.joblib / km_os_r.joblib               # Kaplan-Meier survival estimators for OS
│   ├── km_pfs_nr.joblib / km_pfs_r.joblib             # Kaplan-Meier survival estimators for PFS
│   ├── model_metadata.json                            # Hardened 6-analyte baseline deployment metadata & OOF metrics (v2.0.0)
│   ├── pca_prot_scaler.joblib / pca_prot.joblib       # Exploratory 5-component Olink PCA (visualization only, excluded from ML/Cox)
│   ├── randomforest_model.joblib                      # Runner-up 6-analyte baseline Sparse Random Forest (5x5 Nested CV AUC=0.9831)
│   ├── scaler.joblib                                  # StandardScaler fitted on the 6 baseline panel analytes
│   ├── shap_background.joblib                         # 6-analyte training cohort SHAP background matrix (N=64)
│   ├── sparse_assay_benchmark_results.csv             # Dynamic 6-marker panel benchmark & LOOCV results
│   ├── sparse_assay_calibration_dca.csv               # Pooled nested OOF calibration slopes & DCA net benefit
│   ├── sparse_assay_feature_weights.csv               # Linear SHAP, ElasticNet weights & RF Gini importances
│   ├── sparse_assay_metadata.json                     # Hardened panel metadata (p_phys=49->6, nested & 50-split counts)
│   ├── sparse_assay_multisplit_50.csv                 # 50-split repeated 80/20 stress test vs PD-L1+TMB & ablations
│   ├── sparse_assay_multisplit_freq.csv               # Selection frequency across 50 independent discovery splits
│   ├── sparse_assay_multisplit_raw.csv                # Per-split holdout metrics across 50 partitions
│   ├── sparse_assay_nested_cv.csv                     # True inner-tuned end-to-end 5x5 repeated nested CV metrics (25 outer folds)
│   ├── sparse_assay_nested_oof.csv                    # Pooled 255 outer-fold OOF predicted probabilities
│   ├── sparse_assay_pareto_curve.csv                  # RFE-Pareto frontier metrics across k=2..18
│   └── sparse_assay_permutation_results.csv           # 1,000-shuffle permutation validation summary
│
├── notebooks/                                         # Executed, reproducible scientific workflows
│   ├── 01_exploratory_data_analysis.ipynb             # Multi-omic EDA, demographics, histology distributions
│   ├── 02_data_cleaning_and_ml_preparation.ipynb      # Cleaning, BMI recalculation, and row randomization
│   ├── 03_feature_engineering_and_selection.ipynb     # On-treatment kinetics, OHE, IO pathway signatures, PCA
│   ├── 04_machine_learning_and_survival_modeling.ipynb# Statistical modeling, survival analysis, ML benchmark & SHAP
│   ├── 05_sparse_feature_assay_and_validation.ipynb   # Zero-hardcoding 3-stage RFE-Pareto dynamic panel selection
│   └── 06_4_hydroxy_butanone_tobacco_carcinogen_analysis.ipynb # 4-HB tobacco/carcinogen confounding audit
│
└── tests/                                             # Automated Pytest regression & adversarial QA suite
    ├── conftest.py                                    # Session pipeline & N=64 / N=1 clinical fixtures
    ├── test_artifacts_and_contracts.py                # 6-analyte model/Cox/CSV integrity & leakage checks
    ├── test_leakage_and_invariance.py                 # Poisoned-column, N=1-vs-batch & permutation invariance
    ├── test_scientific_and_math_invariants.py         # Exact Linear SHAP additivity, monotonicity & Cox axioms
    ├── test_adversarial_edge_cases.py                 # Messy strings, NaN log2/raw fallback, 0-row & NLR guards
    └── test_app_ui_smoke.py                           # Headless Streamlit AppTest (Cohort N=64 & Manual N=1)
```

---

## Key Translational Research Findings

### 1. Statistical Hypothesis Testing & Separation Analysis
- **Standard Pathology Benchmark (Model 1):** In non-parametric univariate tests ($N=64$), tissue PD-L1 TPS ($p = 6.27 \times 10^{-12}$) and TMB ($p = 6.95 \times 10^{-6}$) strongly separate responders from non-responders. Under unpenalized multivariable logistic regression (`PD-L1 TPS + TMB`, $\text{Pseudo-}R^2 = 0.8236$, $\text{AIC} = 21.60$), discrete PD-L1 separation induces diverging MLE slopes (`PD-L1_z`: $\text{OR} = 1.70 \times 10^9, p = 0.9989$; `TMB_z`: $\text{OR} = 6.70, p = 0.1006$).
- **Legacy Pre-Hardening Comparison (Superseded):** The superseded legacy 116-feature Model 3 (which incorporated quadratic `sample_id` `_detrended` residuals and on-treatment `nlr_ratio_change`) exhibited artificial $\text{Pseudo-}R^2 = 1.0000$ separation; all inference models now enforce strictly pre-treatment baseline inputs with zero post-treatment or batch-detrending leakage.
- **Quasi-Complete Separation Phenomenon:** In small cohorts ($N=64$), combining discrete extreme PD-L1 strata with strong circulating biomarkers perfectly separates responders from non-responders, causing unregularized MLE logistic regression to display diverging coefficients and massive standard errors. Consequently, **regularized logistic regression (ElasticNet with $L_1/L_2$ shrinkage)** is scientifically mandatory to prevent coefficient inflation and ensure calibrated probabilities.

### 2. Survival Analysis (Kaplan-Meier & Cox Proportional Hazards)
- **Progression-Free Survival (PFS):** Responders achieved a median PFS of **270 days** vs **53 days** in Non-Responders (Log-rank $\chi^2 = 78.26, p = 9.02 \times 10^{-19}$; 6-month PFS rate: **85.3%**).
- **Overall Survival (OS):** Responders achieved a median OS of **583 days** vs **127 days** in Non-Responders (Log-rank $\chi^2 = 75.34, p = 3.96 \times 10^{-18}$; 6-month OS rate: **100.0%** vs **13.3%**).
- **PD-L1 Stratification:** High PD-L1 ($\ge 50\%$) patients strongly separated both PFS ($p = 1.81 \times 10^{-14}$) and OS ($p = 1.85 \times 10^{-15}$).
- **On-Treatment NLR Dynamics:** On-treatment NLR trajectory stratified Overall Survival ($p = 0.0200$).
- **Within-PD-L1 = 30% Stratum Resolution:** Baseline PD-L1 `0%` (`n=26`) was uniformly non-responding (`0/26`) and `60%` (`n=19`) uniformly responding (`19/19`), concentrating diagnostic ambiguity at intermediate PD-L1 `30%` (`n=19`: `15 R / 4 NR`). Within PD-L1 `30%`, circulating $\log_2(\text{4-HB})$ separated all four non-responders (`AUC = 1.000, p = 5.16e-4`), joined by gentisic acid (`AUC = 0.917, p = 0.0093`) and TNF (`AUC = 0.850, p = 0.0366`).
- **Baseline Multivariable Cox & Schoenfeld PH Audit:** Purging post-treatment `response_binary` and fitting baseline covariates (`4-HB + PD-L1 + TMB + Stage IV + Age + baseNLR`) improved concordance to **0.7921** (PFS) and **0.7924** (OS), with `log2(4-HB)` independently predicting PFS (`HR = 1.981, p = 3.72e-4`, Schoenfeld `p = 0.6951`) and OS (`HR = 1.845, p = 8.34e-4`, Schoenfeld `p = 0.4760`). Multivariable PD-L1 (`p = 0.0263 / 0.0372`) and TMB (`p = 0.0053 / 0.0353`) showed non-proportional hazards over follow-up.

### 3. Leakage-Hardened Predictive ML Benchmark, Nested CV, DCA & 50-Split Stress Test
Evaluated across **`PreTreatment_95_FoldLocal`** (`p = 95`, fold-local pathway/PCA), **`PreTreatment_81_Direct`** (`p = 81`), true inner-tuned **5×5 repeated nested CV (25 outer folds)**, **pooled OOF calibration & DCA**, **50 repeated 80/20 splits**, strictly baseline **3-stage RFE–Pareto selection (`49 -> 18 -> 6`)**, and the **sensitivity/confounding audits** in [`scripts/run_sensitivity_audits.py`](scripts/run_sensitivity_audits.py) ([`data/processed/sensitivity_audit_results.xlsx`](data/processed/sensitivity_audit_results.xlsx)):

| Model / Regime | Scope | ROC-AUC | Acc / MCC | Brier Score | Key Hardening Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Pre-95 Fold-Local EN** | $5 \times 5$ CV ($p=95$) | **1.0000** | 0.980 / 0.964 | 0.0282 (test 0.0094) | OOF Cal Slope = `17.813` (over-compressed logits) |
| **Pre-95 Fold-Local Sparse RF** | $5 \times 5$ CV ($p=95$) | 0.9939 | 0.981 / 0.964 | 0.0537 (test 0.0268) | Honest `-0.0044` CV AUC drop vs legacy `116` (`0.9983`) |
| **Dynamic 6-Marker EN** | Seed-42 ($k=6$) | **1.0000** | **1.000 / 1.000** | **0.0042** (LOOCV **0.0036** / test **0.0020**) | LOOCV `100.0%`, $p_{\text{perm}} = 0.000999$ |
| **True E2E 5×5 Nested CV (EN)** | 25 outer folds (5×5, inner tuned) | 0.9906 | --- / 0.927 | 0.0296 | Median $k=6.0$ `[4,7]`; OOF **Cal Slope = `1.379`**, **NB@50% = `0.490`** |
| **50-Split Dynamic 3-Stage EN**| 50 $\times$ 80/20 holdouts | **1.0000** | **98.5% / 0.971** | **0.0150** | Honest realism (`100% -> 98.5%` Acc; `+7.69%` over `PD-L1+TMB`) |
| **50-Split Clinical PD-L1 + TMB**| 50 $\times$ 80/20 holdouts | 0.9890 | 90.8% / 0.831 | 0.0608 | Standard-of-care baseline; OOF **NB@50% = `0.447`** |
| **50-Split Non-Metab Ablation** | 50 splits (`44` non-MS phys) | 0.9714 | 89.5% / 0.802 | 0.0708 | Removing all 5 MS metabolites degrades Acc `-8.92%` |

*(Full before-vs-after audit detailing every improved and degraded metric is logged in [`models/hardening_delta_log.csv`](models/hardening_delta_log.csv).)*

### 4. Permutation Significance Testing (1,000 Shuffles)
Matched 5-fold `permutation_test_score` (1,000 label shuffles on $N_{\text{train}}=51$):
- **`PreTreatment_95_FoldLocal` ElasticNet:** observed `1.0000`, null mean $0.4993 \pm 0.1133$, max `0.8703`, **$p_{\text{perm}} = 0.000999$**.
- **`PreTreatment_81_Direct` ElasticNet:** observed `0.9917`, null mean $0.5001 \pm 0.1140$, max `0.8863`, **$p_{\text{perm}} = 0.000999$**.
- **Dynamic 6-Marker ElasticNet / Sparse RF:** observed `1.0000`, null means $0.4942 \pm 0.1166$ / $0.5034 \pm 0.1113$, **$p_{\text{perm}} = 0.000999$**.

### 5. Clean Pre-81 SHAP Interpretability & 50-Split Selection Stability
- **Rank #1 Global SHAP Driver (`Pre-81 Direct`):** Circulating **4-Hydroxy-butanone ($\log_2$)** (`|SHAP| = 0.6788, r = -0.7605`), selected in **50/50 (100%)** independent 80/20 splits alongside PD-L1 TPS (**50/50**), followed by S1P (**49/50, 98%**), gentisic acid (**43/50, 86%**), TMB (**41/50, 82%**), and TNF (**28/50, 56%**).

### 6. Sensitivity & Confounding Audits (`scripts/run_sensitivity_audits.py`)
- **MS Acquisition Block Audit:** Sequential IDs show parallel within-response jumps (`B1: 1–10 NR` vs `B2: 11–30 NR`; `B3: 31–45 R` vs `B4: 46–64 R`) for 4-HB (`+1.430` and `+1.437` $\log_2$), S1P (`-8.559` and `-7.756` $\log_2$), gentisic acid (`+3.297` / `+4.048`), glutathione (`+4.866` / `+3.199`), and thiourea (`-2.787` / `-2.575`; all $p \le 1.99\times 10^{-5}$). Within inferred paired batches (`Batch A`: `1–10` vs `31–45`; `Batch B`: `11–30` vs `46–64`), 4-HB and S1P both reach `AUC = 1.000` ($p \le 3.59 \times 10^{-5}$). Naive 5-metabolite TIC-sum scaling fails (`4-HB AUC = 0.489`).
- **Clinical Subgroup & Survival Sensitivity:** `log2(4-HB)` separates responders across nivolumab (`AUC = 0.884`), pembrolizumab (`0.947`), stage III (`0.915`), stage IV (`0.910`), age $<65$ (`0.921`), and age $\ge 65$ (`0.928`; all $p \le 5.52 \times 10^{-4}$). Expanded confounder Cox (`+Drug, MSS, WtLoss, DSC3, TP53`) yields `4-HB` **PFS `HR = 2.042, p = 2.44e-4` (`C = 0.7988`)** and **OS `HR = 2.222, p = 2.73e-4` (`C = 0.8038`)**, resolving TMB/PD-L1 PH deviations ($p \ge 0.050$). PD-L1-stratified Cox gives unadjusted `4-HB` PFS `HR = 1.555, p = 0.041` / OS `HR = 1.495, p = 0.058` (and Batch A/B-centered PFS `HR = 4.838, p = 1.04e-3` / OS `HR = 3.834, p = 2.84e-3`, all PH $p \ge 0.306$).
- **PD-L1-Free & Within-30% LOOCV:** Withholding discrete PD-L1 (`0/30/60%`) preserves `94.0%` 50-split dynamic accuracy (`AUC = 0.989`, picking 4-HB and S1P in `50/50` splits) and `98.3%` with the 5-analyte blood+TMB core, whereas clinical imbalances alone (`Age+Drug+Stage IV`) reach `69.4%`. Within intermediate PD-L1 `30%` ($n=19$: `15 R / 4 NR`), strict LOOCV yields `AUC = 0.567` (`MCC = 0.000`) for TMB vs `0.933` for 4-HB and `0.983` (`Brier = 0.0438`) for the 5-analyte blood+TMB ElasticNet.

---

## Extreme Adversarial Stress Testing & Pipeline Hardening

The clinical pipeline ([`pipeline.py`](pipeline.py)) and UI ([`app.py`](app.py)) are verified by an automated 20-test `pytest` suite (`tests/`, covering scientific/math invariants, leakage/invariance, artifact contracts, UI smoke checks, and adversarial edge cases) alongside the 12 core clinical stress scenarios below:

| Test Scenario | Stress Condition | Pre-Audit Finding | Post-Hardening Status |
| :--- | :--- | :---: | :---: |
| **Test 1: Full Cohort Nominal** | All 64 patients, complete modalities | PASSED | **PASSED** |
| **Test 2: Single Patient Triage** | Isolated single patient ($N=1$) | PASSED | **PASSED** |
| **Test 3: Missing Proteomics** | Complete absence of 92 Olink proteins | PASSED | **PASSED** (Median fallback) |
| **Test 4: Missing Metabolomics** | Complete absence of 5 mass spec metabolites | PASSED | **PASSED** (Median fallback) |
| **Test 5: Missing Genomics** | Missing PD-L1 TPS, TMB, TP53 | PASSED | **PASSED** (Clinical default fallback) |
| **Test 6: Hematological Zero-Div** | Lymphocytes=0%, Neutrophils=100%, pre-NLR=0 | FAILED (2D DataFrame type collision) | **PASSED** (1D Series extraction & $\epsilon$-smoothing) |
| **Test 7: Extreme Outliers** | Age=150, Height=20cm, Weight=500kg, TPS=9999%| FAILED (Header collision crash) | **PASSED** (Domain clipping: Age $[18, 105]$, TPS $[0, 100]$) |
| **Test 8: Survival Inversion** | $\text{PFS} = 1000\text{d}, \text{OS} = 50\text{d}$ | FAILED (Duplicate mapping) | **PASSED** ($\text{PFS}_{\text{harm}} = \min(\text{PFS}, \text{OS})$) |
| **Test 9: Unseen Strings** | Sex='Unknown', NonVeg='1`', Stage='Stage 2B' | FAILED (`'DataFrame' object has no attribute 'str'`) | **PASSED** (Case-insensitive regex mapping) |
| **Test 10: Non-Numeric Strings**| TPS='<1%', TMB='High (>10)', TLC='10,500' | FAILED (Parsing crash) | **PASSED** (Regex number extraction) |
| **Test 11: SHAP N=1 Stability** | Explainer reference background on $N=1$ | CRITICAL BUG (All SHAP values collapsed to 0) | **PASSED** (Reference training cohort baseline) |
| **Test 12: Continuous Cox Curves**| Patient-specific survival curve calculation | OPPORTUNITY (Static 2-tier lookup) | **PASSED** (Continuous $S(t)$ curves & personalized medians) |

---

## Strict Data Deliverable Policy

1. **Structured Excel (`.xlsx`) Research Deliverables:** All cohort datasets and master statistical/ML/SHAP/sensitivity workbooks under `data/processed/` are delivered strictly as `.xlsx` workbooks (`models/` retains compact `.csv`/`.json` audit logs alongside `.joblib` estimators).
2. **Zero Target Leakage:** Survival durations (`os_days_raw`, `pfs_days_harmonized`), survival events (`death_event`, `recurrence_event`), and sample IDs (`sample_id`) were purged from the predictive matrix, eliminating artificial performance inflation.
3. **Immutable Raw Data:** Raw cohort data (`data/raw/ICI.xlsx`) is permanently preserved and read-only.
4. **Version-Controlled Backups:** Historical project milestones are preserved in dedicated immutable snapshots (`backups/v001` through `backups/v066_before_factcheck_fixes`, SHA-256 verified).

---

## Citation & Reproducibility

To cite this project or reproduce the findings:

```bibtex
@article{SGRH_LungCancer_ICI_2026,
  title={Multi-Omic Biomarker Signatures and Clinical AI Decision Support for Immunotherapy Response and Survival in Advanced Lung Cancer},
  author={Translational Oncology Research Team},
  institution={Sir Ganga Ram Hospital (SGRH), New Delhi},
  year={2026},
  url={https://github.com/shubhamkjha369/Shri-Ganga-Ram-Hospital-Lung-cancer-Research-Project}
}
```

For questions, issues, or collaborations, open an issue on the [GitHub Repository](https://github.com/shubhamkjha369/Shri-Ganga-Ram-Hospital-Lung-cancer-Research-Project.git).
