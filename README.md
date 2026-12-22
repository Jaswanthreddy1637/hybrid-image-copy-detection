# Hybrid Image Copy Detection

**A Lightweight Hybrid 3,196-D Descriptor for Robust Image Copy Detection and Retrieval**  
*(Undergraduate Honors Research — Dodda Jaswanth Reddy, IIIT Sri City)*

This repository implements a leakage-safe, fast perceptual hashing and retrieval pipeline combining **self-supervised Convolutional Autoencoder global features** with **strictly orthonormal local multi-moment descriptors (Meixner, Krawtchouk, and Tchebichef)** indexed via **FAISS (`IndexFlatIP`)**.

---

## Architecture Overview

Each $224 \times 224$ input image is mapped into an L2-normalized **3,196-dimensional** descriptor:

1. **Global Semantic Branch (256-D):**  
   A 4-block Convolutional Autoencoder (`proposed_method/v3_train_encoder.py`) trained strictly on **936 clean UCID training originals** (6 epochs, validation MSE `0.0281`) extracts high-level scene semantics in a single forward pass.
2. **Local Structural Branch (2,940-D):**  
   The grayscale image is partitioned into a $7 \times 7$ grid of **49 non-overlapping $32 \times 32$ blocks**. Using precomputed singleton orthonormal bases (`||T^T T - I||_inf <= 4.77e-8`) and vectorized 3D tensor matrix multiplication (`np.matmul`), **20 coefficients** each of **Meixner, Krawtchouk, and Tchebichef** moments are extracted per block (`49 × 60 = 2,940` features).
3. **Sub-Millisecond Retrieval (FAISS):**  
   L2-normalized descriptors are indexed in `faiss.IndexFlatIP` so exact Cosine Similarity reduces to hardware-accelerated inner products.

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

| Benchmark Scope | Metric | Proposed V3 ($\tau = 0.54$) | Baseline Reimpl. ($\tau = 33.0$) |
| :--- | :--- | :---: | :---: |
| **Hard 18-Attack Suite** (`4,824` queries) | Detection Recall / F1 | **37.85%** / **54.80%** | 32.61% / 48.79% |
| **Hard 18-Attack Suite** (`4,824` queries) | Top-1 Retrieval / MRR | 54.75% / 0.5813 | **67.93%** / **0.7324** |
| **Combined 28-Attack Suite** (`24,656` queries) | **Combined Detection Recall** | **85.45%** | 78.76% |
| **Combined 28-Attack Suite** (`24,656` queries) | **Combined Top-1 Retrieval** | 91.13% | **92.63%** |

- **Complementary Trade-Off Revealed:** V3 achieves **100.00% recall** on `BANNER` (vs. 11.57% baseline), `SEPIA` (vs. 0.37%), `MBLUR` (vs. 0.75%), `COLOR` (vs. 16.04%), `MOS5` (vs. 30.22%), `TEXT` (vs. 79.85%), and **66.79%** on `MOS15` (vs. 0.00%), while running **29.44× faster**. Conversely, the baseline's VGG16+3D-DWT+t-SVD generalizes better on spatial crops/flips/warps (`CROP20`, `PERSPECTIVE`, `HF`, `SHEAR`), where V3's fixed $7\times 7$ Cartesian blocks lose alignment.
- **Storage Trade-Off:** The 3,196-D descriptor uses ~57× more raw vector storage than the 56-D baseline (`1.195 GiB` vs. `21.44 MiB` for 100,350 float32 vectors).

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
