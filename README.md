# Cross-Silo Federated Learning for Diabetes Risk Prediction Across Multi-Ethnic Cohorts: Auditing Predictive Utility, Algorithmic Fairness, and Explanation Faithfulness

An exhaustive empirical investigation on NHANES 2011–2018 (20,413 adults). This repository provides a leak-free, reproducible benchmark evaluating:
1. Whether deep multimodal co-attention transformers improve discrimination over tuned gradient-boosted decision trees.
2. What cross-silo federated training costs and gains across non-IID demographic heterogeneity ($\alpha \in \{0.1, 0.5, 100\}$).
3. Whether training-time algorithmic fairness methods (adversary, reweighing, fair aggregation) reduce ethnic error disparities compared to post-hoc calibration.
4. Whether intrinsic attention weights constitute faithful and stable explanations when audited against Shapley values.
5. What client-level differential privacy costs and whether tabular denoising diffusion models help data-scarce minority clinics.
6. Clinical decision translation via Decision Curve Analysis (DCA), Net Benefit, and ADA Risk Score comparisons.

The data are public (US National Center for Health Statistics). An explicit programmatic guard excludes all post-diagnostic glycemic markers (HbA1c, fasting glucose, insulin, and medications) to prevent label leakage.

---

## Quick Start & Reproduction

### 1. Google Colab (one self-contained notebook)
Open [`thesis_colab.ipynb`](thesis_colab.ipynb) in Colab.
* Set `MODE = "QUICK"` for a rapid verification audit (1-2 hours).
* Set `MODE = "FULL"` for exact paper reproduction with all seeds and rounds.
* Mounts Google Drive to persist results across session disconnects.
* Runs the same `src/` pipeline as the local script below; uses a GPU automatically when the Colab runtime has one.

### 2. Local / script execution (`gpu_runner.py`)
`gpu_runner.py` is the canonical entry point: it reproduces every table and figure in the paper from raw data, and runs on GPU automatically when `torch.cuda.is_available()` (falls back to CPU otherwise).
```bash
# 1. Setup environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run everything (data -> experiment grids -> tables/figures), in order
python gpu_runner.py all

# ...or run specific stages, e.g. just the experiment grids:
python gpu_runner.py data,central,modality,fair_central,fed,dp,fedprox_mu
# ...or just the analysis/report stages, once the grids above have produced results/runs/:
python gpu_runner.py cohort,central_report,fair_report,fed_report,privacy_report,xai,synth,clinical

# 3. Execute Flower federated framework cross-check (independent of gpu_runner.py)
python -m src.flower_check 0 25

# 4. Compile IEEE/Journal LaTeX manuscript to PDF
cd paper && tectonic main.tex
```
Every stage is resumable: re-running an experiment grid only executes jobs whose result file does not already exist under `results/runs/<stage>/`.

---

## Repository Architecture

| Directory / File | Description |
|---|---|
| `gpu_runner.py` | Canonical, GPU-aware entry point: data ingestion, every experiment grid, and every table/figure the paper cites. |
| `src/data.py` & `src/prep.py` | SAS cohort ingestion, leakage guard assertions, and Dirichlet non-IID client partitioning. |
| `src/models.py` & `src/train.py` | Model architectures and centralized / cross-silo federated training loops (FedAvg, FedProx, fairness-weighted). |
| `src/experiments.py` & `src/run_experiments.py` | Job definitions and the resumable parallel runner behind every experiment grid. |
| `src/clinical.py` | ADA risk score, Decision Curve Analysis (DCA), and subgroup calibration. |
| `src/xai.py` | Attention attributions, Kernel SHAP, TreeSHAP, deletion comprehensiveness, and seed stability tests. |
| `src/synth.py` | Tabular denoising diffusion model for minority-silo data augmentation. |
| `src/privacy.py` | Client-level DP accounting (Renyi-DP epsilon) and membership-inference audit. |
| `src/flower_check.py` | Independent cross-check of the in-process federated engine against the Flower framework. |
| `thesis_colab.ipynb` | The one self-contained Colab notebook, mirroring the `gpu_runner.py` pipeline. |
| `paper/` | Manuscript, split into two buildable versions, each a single self-contained PDF ending at References, no Appendix or supplementary file: `conference/main.tex` (trimmed IEEE conference paper, ~8 pages; keeps only the essential tables and figures, each placed inline in the subsection that discusses it -- the cohort table in Setup, the architecture diagram in Methods, and the central/federated/fairness result tables plus the federation-heterogeneity and fairness-tradeoff figures in Results -- with every other finding stated as plain prose with its real numbers instead of a table or figure) and `journal/main.tex` (full-length journal version with every table and figure, nothing trimmed, 12 pages), each with its own `sections/` for version-specific content and compiled `main.pdf`. `paper/sections/` holds the sections shared by both (abstract, intro, related work, conclusion, and the architecture figure `fig_architecture.tex`). `paper/refs.bib` and `paper/paper.md` are shared at the top level. |
| `results/tables/`, `results/figures/`, `results/runs/` | Every table/figure the paper cites, and the raw per-job outputs they are built from. |
| `docs/DATA.md`, `docs/DECISIONS.md` | Data dictionary and the dated log of methodological decisions and why they were made. |

---

## Environment & Requirements
* Python 3.12, PyTorch, scikit-learn, SciPy, Flower (flwr), SHAP, nbformat, Matplotlib.
* CPU-only reproducible benchmarks (fixed random seeds for every model and split). Exact dependencies locked in `requirements-lock.txt`.

## License
MIT License. NHANES data are in the public domain courtesy of the US National Center for Health Statistics (NCHS / CDC).
