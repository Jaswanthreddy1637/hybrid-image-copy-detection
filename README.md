# Hybrid Image Copy Detection

**A Lightweight Hybrid 3,196-D Descriptor for Robust Image Copy Detection and Retrieval**  
*(Undergraduate Honors Research — Dodda Jaswanth Reddy, IIIT Sri City)*

This repository implements a leakage-safe, fast perceptual hashing and retrieval pipeline combining **self-supervised Convolutional Autoencoder global features** with **strictly orthonormal local multi-moment descriptors (Meixner, Krawtchouk, and Tchebichef)** indexed via **FAISS (`IndexFlatIP`)**.

---

## Architecture Overview

Each $224 \times 224$ input image is mapped into an L2-normalized **3,196-dimensional** descriptor:

1. **Global Semantic Branch (256-D):**  
   A 4-block Convolutional Autoencoder (`proposed_method/v3_train_encoder.py`) trained strictly on **936 clean UCID training originals** (6 epochs, validation MSE `0.02815`) extracts high-level scene semantics in `28.94 ms/img`.
2. **Local Structural Branch (2,940-D):**  
   The grayscale image is partitioned into a $7 \times 7$ grid of **49 non-overlapping $32 \times 32$ blocks**. Using precomputed singleton orthonormal bases (`||T^T T - I||_inf <= 4.77e-8`) and vectorized 3D tensor matrix multiplication (`np.matmul`), **20 coefficients** each of **Meixner, Krawtchouk, and Tchebichef** moments are extracted per block (`49 × 60 = 2,940` features in `1.48 ms/img`).
3. **Equal-Energy Branch Balancing (`V3-Bal`) & Sub-Millisecond Retrieval (FAISS):**  
   Naive concatenation leaves the 256-D global latent vector with norm `0.0870` vs. `0.9953` for the 2,940-D local vector. Equal-energy branch normalization (`[g/||g||_2; l/||l||_2] / sqrt(2)`, zero extra extraction cost) restores balanced global--local synergy inside `faiss.IndexFlatIP` (`0.0128 ms/query`).

---

## Leakage-Safe Evaluation Protocol (UCID-100,350)

To prevent data leakage, the **1,338 UCID original identities** (100,350 total images = 1,338 originals + 99,012 manipulated copies across 10 attack classes) are partitioned strictly by original identity in `dataset_split_manifest.json` (Seed 42):

| Partition | Identities | Purpose |
| :--- | :---: | :--- |
| **Train (70%)** | 936 | Autoencoder representation learning (clean originals only) |
| **Validation (10%)** | 134 | Epoch monitoring + decision threshold tuning (`τ* = 0.54` vs. baseline `τ* = 33.0`) |
| **Held-Out Test (20%)** | 268 | Strictly unseen evaluation: **19,832 positive copy queries** & **35,778 distinct-original negative pairs** |

---

## Verified V3 Results vs. Baseline Reimplementation

> *Baseline comparison numbers come from our local reimplementation (`base_paper/base_method.py`) of Yu et al., ACM TOMM 2024 evaluated under the exact same identity-disjoint UCID protocol.*

### 1. Standard UCID Benchmark — Strict 5.33M Negative-Pair Evaluation (19,832 Test Queries)

Evaluated on **19,832 positive copy pairs** and **5,330,922 negative pairs** (5,295,144 attacked-copy vs. wrong-original pairs + 35,778 clean-vs-clean pairs) from [`proposed_method/v3_strict_evaluation_report.json`](proposed_method/v3_strict_evaluation_report.json):

| Metric | Proposed V3 ($\tau = 0.54$) | Proposed V3 ($\tau = 0.70$, strict) | Baseline Reimpl. ($\tau = 33.0$) | Baseline ($\tau = 60.0$, paper default) |
| :--- | :---: | :---: | :---: | :---: |
| **Detection Recall (TPR)** | **97.03%** | 93.18% | 89.99% | 98.27% |
| **Detection Precision** | **99.97%** | **100.00%** | 95.05% | 14.44% |
| **Detection F1-Score** | **98.47%** | 96.47% | 92.45% | 25.18% |
| **False Positive Rate (FPR)** | **0.00011%** (6 FPs) | **0.00000%** (0 FPs) | 0.01744% (930 FPs) | 2.16580% (115,457 FPs) |
| **ROC-AUC** | **0.999982** | **0.999982** | 0.998435 | 0.998435 |
| **Equal Error Rate (EER)** | **0.1663%** | **0.1663%** | 1.8565% | 1.8565% |
| **Top-1 Retrieval (268 / 1,338 gallery)** | **99.98% / 99.94%** | — | 98.63% / 96.98% | — |
| **Mean Extraction Latency** | **30.49 ms/img** (32.80 img/s) | **30.49 ms/img** | 897.50 ms/img (1.11 img/s) | 897.50 ms/img |

### 2. Hard 18-Attack & Combined 28-Attack Held-Out Benchmark (`24,656` Queries)

Evaluated both frozen V3 and the Base Paper reimplementation on the 268 held-out test IDs (`4,824` hard queries across `ucid_advanced_manipulated`, [`advanced_attacks/v3_vs_base_advanced_report.json`](advanced_attacks/v3_vs_base_advanced_report.json)):

| Benchmark Scope | Metric | Proposed V3 Raw ($\tau = 0.54$) | Proposed V3-Bal ($\tau = 0.70$) | Baseline Reimpl. ($\tau = 33.0$) |
| :--- | :--- | :---: | :---: | :---: |
| **Hard 18-Attack Suite** (`4,824` queries) | Detection Recall / F1 | 37.85% / 54.80% | **41.23%** / **57.94%** | 32.61% / 48.79% |
| **Hard 18-Attack Suite** (`4,824` queries) | Top-1 Retrieval / MRR | 54.75% / 0.5813 | 67.14% / 0.7068 | **67.93%** / **0.7324** |
| **Combined 28-Attack Suite** (`24,656` queries) | **Combined Detection Recall** | 85.45% | **87.71%** | 78.76% |
| **Combined 28-Attack Suite** (`24,656` queries) | **Combined Top-1 Retrieval** | 91.13% | **93.57%** | 92.63% |

- **Complementary Trade-Off Revealed:** `V3-Bal` achieves **99.25%–100.00% recall** on `TEXT`, `BANNER`, `MOS5`, `COLOR`, `SEPIA`, and `MBLUR`, plus **95.90%** on `MOS15` (vs. 0.00% baseline), while running **29.44× faster**. Conversely, the baseline's VGG16+3D-DWT+t-SVD retains higher recall on unaligned crops/flips/warps (`CROP20`, `PERSPECTIVE`, `HF`, `ROT15`), where fixed $7\times 7$ Cartesian blocks lose alignment.
- **Storage Trade-Off:** The 3,196-D descriptor uses ~57× more raw vector storage than the 56-D baseline (`1.195 GiB` vs. `21.44 MiB` for 100,350 float32 vectors).

### 3. Severe-Intensity UCID & Zero-Shot INRIA Copydays + Oxford Flowers-102 Benchmarks

Following the multi-scheme ROC and Precision--Recall copy detection framework of Yu et al. (*ACM TOMM* 2024), we evaluated **8 schemes** under identical leakage-safe protocols across:
- **Severe-Intensity 10-Attack UCID (`1,466,898` negative pairs, `5,360` queries):** [`external_benchmark/ucid_severe_report.json`](external_benchmark/ucid_severe_report.json) & [`external_benchmark/sota_and_pr_report.json`](external_benchmark/sota_and_pr_report.json)
- **Zero-Shot INRIA Copydays Combined + 1,000 / 8,189 Oxford Flowers-102 (`2,748,390` to `33.5M` negative pairs, `1,799` queries):** [`external_benchmark/external_copydays_flowers_report.json`](external_benchmark/external_copydays_flowers_report.json)

| Scheme | Extract (ms) | Severe UCID AUC / PRAUC / Top-1 | Zero-Shot Copydays+1k Flowers AUC / PRAUC / Top-1 |
| :--- | :---: | :---: | :---: |
| **`DCT-pHash` (64-bit)** | `1.37` | `0.9962` / `0.9661` / `96.27%` | `0.9604` / `0.8595` / `86.27%` |
| **`Yu et al.` Local Reimpl. (56-D)** | `897.50` | `0.8567` / `0.4108` / `53.82%` | `0.9555` / `0.4298` / `58.09%` |
| **`VGG16-GAP` (512-D)** | `136.71` | `0.9727` / `0.7900` / `89.78%` | `0.9896` / `0.6281` / `94.77%` |
| **`Proposed-Global` (Conv-AE, 256-D)** | `28.94` | `0.9660` / `0.7056` / `74.59%` | `0.9520` / `0.6545` / `72.65%` |
| **`Proposed-Local` (Moments, 2,940-D)** | `1.48` | `0.9941` / `0.9628` / `96.72%` | `0.9671` / `0.8477` / `87.49%` |
| **`Proposed V3` (Raw Concat., 3,196-D)** | **`30.49`** | `0.9941` / `0.9628` / `96.72%` | `0.9672` / `0.8479` / `87.49%` (`86.49%` @ 8,346-gal) |
| **`Proposed V3-Bal` (Equal-Energy, 3,196-D)** | **`30.49`** | **`0.9993`** / **`0.9789`** / **`98.82%`** | `0.9776` / **`0.8732`** / `90.22%` (**`89.33%`** @ 8,346-gal) |
| **`VGG16-GAP + Triple Moments`** | `142.95` | **`0.9999`** / **`0.9955`** / **`99.83%`** | **`0.9921`** / **`0.9033`** / **`94.83%`** |

- Across `33,525,766` Oxford Flowers-102 distractor pairs (`8,189` unseen flower images), V3 maintains realistic cross-domain precision of `96.59%` (`51` FPs at $\tau=0.54$) to `98.07%` (`28` FPs at $\tau=0.70$).
- On Standard UCID (`5.33M` negative pairs), `Proposed V3-Bal` achieves `0.999998` ROC-AUC, `0.04%` EER, `0.9996` PRAUC, `98.96%` Opt P/R, and `100.00% / 99.98%` Top-1 ($G=268 / 1,338$). Full V3-Bal metrics are logged in [`external_benchmark/v3_bal_complete_report.json`](external_benchmark/v3_bal_complete_report.json).

![Detection Metrics](presentation/charts/detection_metrics.png)
![Noise Robustness](presentation/charts/noise_robustness.png)
![Extraction Speed Comparison](presentation/charts/speed_comparison.png)
![Component Ablation](presentation/charts/ablation_chart.png)

---

## Repository Structure

```text
├── dataset_split_manifest.json              # Disjoint 70/10/20 UCID identity split (Seed 42)
├── requirements.txt                         # Python dependencies
├── proposed_method/
│   ├── proposed_method.py                   # Core hybrid extractor, orthonormal bases & FAISS engine
│   ├── verify_orthonormality.py             # Proof of ||T^T T - I||_inf precision
│   ├── v3_train_encoder.py                  # Autoencoder training on 936 clean train IDs
│   ├── v3_generate_descriptors.py           # Batched 3,196-D descriptor generation
│   ├── v3_evaluate.py                       # Held-out detection & FAISS retrieval evaluation
│   ├── v3_evaluate_ablation.py              # Block-strided component ablation study
│   ├── v3_measure_speed.py                  # 90-trial live extraction latency benchmark
│   ├── v3_evaluation_report.json            # Official V3 detection & retrieval results
│   ├── v3_ablation_results.json             # Official V3 ablation results
│   ├── v3_speed_benchmark.json              # Official 90-trial speed benchmark results
│   └── v3_revised_academic_summary.md       # Audited thesis report
├── base_paper/                              # Local reimplementation of Yu et al., ACM TOMM 2024
├── advanced_attacks/                        # 18-attack, 25,422-image exploratory stress-test suite
├── external_benchmark/                      # Severe UCID, Copydays+Flowers & 8-scheme PR/ROC evals
├── paper/                                   # IEEEtran manuscript (main.tex) + vector PDF/PNG figures
└── presentation/                            # Defense slides (.pptx), charts & speaker script
```

---

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Verify moment basis orthonormality
python proposed_method/verify_orthonormality.py

# 2. Train leakage-free V3 Autoencoder (requires UCID dataset path configured)
python proposed_method/v3_train_encoder.py

# 3. Extract 3,196-D descriptors & run held-out evaluation
python proposed_method/v3_generate_descriptors.py
python proposed_method/v3_evaluate.py
python proposed_method/v3_evaluate_ablation.py
python proposed_method/v3_measure_speed.py
```

---

## Reference

Baseline method reimplemented for comparative evaluation:  
Mengzhu Yu, Zhenjun Tang, Xiaoping Liang, Xianquan Zhang, Zhixin Li, and Xinpeng Zhang, *"Robust Hashing with Deep Features and Meixner Moments for Image Copy Detection,"* ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM), 20(12), Article 384, 2024. DOI: `10.1145/3696669`
