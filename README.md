# EEG-Based Depression Detection from Four Low-Cost Electrodes

Muhammad Hamza (team lead), Abdul Basit Jatoi, Mahrukh Abbasi · Supervisor: Prof. Dr. Imtiaz Ali Korejo
BS Computer Science final-year project, University of Sindh, Jamshoro

**Question:** can resting-state EEG band power, measured at only the four electrode positions of a low-cost Muse-style headset, distinguish people with high and low depressive symptoms?

## Data
**OpenNeuro [ds003478](https://openneuro.org/datasets/ds003478)** (Cavanagh, University of Arizona): resting EEG of 122 college students, 64 channels, 500 Hz, one recording system for everyone. License: CC0.
- Groups: **high BDI (≥ 13, n = 45)** vs **low BDI (≤ 7, n = 71)**, from the Beck Depression Inventory
- Only the eyes-closed minutes; 4.1-s epochs; band power (delta, theta, alpha, beta, gamma) per channel
- 116 participants and 4,721 clean epochs after artefact rejection (> 500 µV peak-to-peak)

## Results (subject-wise 5-fold cross-validation, repeated)

| Setup | Best model | Balanced accuracy | AUC | Permutation p |
|---|---|---|---|---|
| **4 channels (F7, T3, F8, T4)**, relative power | Logistic regression | **66.9%** | **0.71** | 0.005 |
| 19 channels (10–20 system), absolute power | kNN | 63.7% | 0.72 | 0.02 |
| *Same models with a leaky random epoch split* | *kNN / SVM* | *up to 92%* | | |

- The signal is **real but modest**: clearly above chance, far below the 90%+ often reported.
- A **leaky split inflates accuracy by up to ~30 percentage points**.
- Four channels perform about as well as 19. In the 4-channel model, opposite weights on left vs right frontal alpha (F7 vs F8) echo the frontal alpha asymmetry known from depression research.
- At participant level, the 4-channel model detects 62% of high-BDI participants (sensitivity) with 75% specificity.

![Leaky vs subject-wise accuracy](results/fig_leaky_vs_subjectwise.png)

## Files
| File | What it is |
|---|---|
| `project_report.pdf` | 3-page project report: method, results and discussion |
| `eeg_depression_detection.ipynb` | Full analysis: data, group comparison, 5 models, leaky vs subject-wise evaluation, permutation test |
| `data/ds003478_eyes_closed_bandpower.csv` | Extracted band-power features (116 participants) |
| `scripts/extract_features_browser.js` | Feature extraction from the raw OpenNeuro EEGLAB files |
| `results/` | Figures and the full results table |
| `requirements.txt` | Python packages needed to run the notebook |

## How to run
```bash
pip install -r requirements.txt
jupyter notebook eeg_depression_detection.ipynb
```
The notebook reads `data/ds003478_eyes_closed_bandpower.csv` and runs in about 10–15 minutes on a laptop.

## Limitations
One dataset; groups defined by BDI questionnaire scores (only some participants clinically interviewed); band-power features only; no independent external test set.

## Data citation
Cavanagh, J. F. *EEG: Depression rest.* OpenNeuro, ds003478, v1.1.0. https://doi.org/10.18112/openneuro.ds003478.v1.1.0
