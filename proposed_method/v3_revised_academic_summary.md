# Revised Academic Summary: Leakage-Safe Final Evaluation of Image Copy Detection (V3)

**Author:** Undergraduate Honors Thesis / Research Publication Protocol  
**Date:** November 23, 2026  
**Execution Scope:** Strictly contained within `Honors/MyWork` (Preserving V1, V2, and V3 descriptor databases, benchmarks, and previous evaluation JSONs)  
**Reference Baseline:** Published work of *Yu, Tang et al.* (*ACM TOMM 2024*), implemented in `MyWork/base_paper`

---

## 1. Dataset Partition Manifest and Corrected Sample Counts

To prevent data leakage across model representation learning, threshold tuning, and testing, the 1,338 original image identities from the UCID dataset (75 total images per identity: 1 clean original + 74 manipulated copies = 100,350 total images) were partitioned strictly by **Original Image Identity** using fixed random seed `42`:

- **Split Manifest File:** [`MyWork/dataset_split_manifest.json`](file:///C:/Users/jaswa/Downloads/Honors/MyWork/dataset_split_manifest.json)
  - **Autoencoder Representation Training Set:** Exactly **936 clean original images** (1 unaltered image per training ID). The 70,200 manipulated copies belonging to these IDs were *not* used in training the autoencoder representation.
  - **Autoencoder Representation Validation Set:** Exactly **134 clean original images** (1 unaltered image per validation ID). The 10,050 manipulated copies belonging to these IDs were *not* used in representation validation.
  - **Decision Threshold ($\tau^*$) Tuning Set:** The 134 validation identities were evaluated on:
    - **9,916 positive copy pairs** ($134 \text{ originals} \times 74 \text{ manipulated copies}$)
    - **8,911 negative unrelated pairs** ($\binom{134}{2} = 8,911$ pairwise comparisons between distinct validation originals).
  - **Held-Out Test Set:** Exactly **268 original image identities**, strictly excluded from representation training and threshold tuning:
    - **Reference Gallery:** 268 clean original images.
    - **Query Copy Set:** 19,832 attacked copies ($268 \text{ identities} \times 74 \text{ attack copies}$).
    - **Negative Evaluation Pairs:** 35,778 unrelated image pairs ($\binom{268}{2} = 35,778$ pairwise comparisons between distinct test originals).
  - **Disjoint Check:** Zero identity overlap across training, validation, and test partitions ($0$ shared IDs).

---

## 2. Deliverables and Output File Manifest

| Deliverable Description | Output Path | Format / Dimensions | Evidence Status |
| :--- | :--- | :--- | :--- |
| **Split Manifest** | `MyWork/dataset_split_manifest.json` | JSON, 1,338 identities | Verified disjoint (0 overlap) |
| **Trained V3 Autoencoder** | `MyWork/proposed_method/encoder_model_v3.h5` | HDF5, 256 latent dim | Trained on 936 clean images |
| **Training History** | `MyWork/proposed_method/v3_training_history.json` | JSON, 6 epochs | `val_loss`: 0.0281, `val_mae`: 0.1293 |
| **V3 Descriptors** | `MyWork/proposed_method/proposed_method_hashes_v3.csv` | CSV, 100,350 rows $\times$ 3,197 cols | Verified: 0 nulls, 0 duplicate IDs |
| **Ablation Study Results** | `MyWork/proposed_method/v3_ablation_results.json` | JSON, 6 configurations | Block-strided moment isolation |
| **Detection & Retrieval Report** | `MyWork/proposed_method/v3_final_evaluation_report.json` | JSON, full test & val metrics | Frozen $\tau^*$, 19,832 queries (timing superseded) |
| **Measured Speed Benchmark** | `MyWork/proposed_method/v3_speed_benchmark_measured.json` | JSON, 30 fixed images $\times$ 3 repeats | Live `time.perf_counter()`, 90 trials/method |
| **Revised Academic Summary** | `MyWork/proposed_method/v3_revised_academic_summary.md` | Markdown documentation | Complete audited report |

---

## 3. Moment Basis Orthonormality Verification

The discrete polynomial moment bases were precomputed under the strict orthonormal mode (`mode='strict_orthonormal'`):
- **Meixner Basis ($T_{\text{meixner}}$)**: Size $32 \times 15$. Gram-Schmidt orthonormalization on generalized Laguerre polynomial basis: $\|T^T T - I\|_{\infty} = 4.77 \times 10^{-8}$.
- **Krawtchouk Basis ($T_{\text{krawtchouk}}$)**: Size $32 \times 15$. Weighted monomial QR decomposition: $\|T^T T - I\|_{\infty} = 1.11 \times 10^{-16}$.
- **Tchebichef Basis ($T_{\text{tchebichef}}$)**: Size $32 \times 15$. Discrete polynomial QR decomposition: $\|T^T T - I\|_{\infty} = 4.44 \times 10^{-16}$.

Mutual orthogonality holds across all basis columns.

---

## 4. Corrected Moment Family Ablation Study (Held-Out Test Data)

The descriptor feature layout is block-interleaved across 49 spatial blocks ($7 \times 7$ grid of $32 \times 32$ pixels). For each block $b \in [0, 48]$, 20 Meixner, 20 Krawtchouk, and 20 Tchebichef coefficients are extracted. The corrected ablation gathered exactly 20 coefficients per block across all 49 blocks (980 dimensions per family) on the **268 held-out test identities** (268 gallery originals, 19,832 test queries):

| Configuration | Dimensions | Raw Vector Storage | Top-1 Recall | Top-5 Recall | Top-10 Recall | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Autoencoder Global Alone** | 256 | 1.00 KiB / img (1,024 B) | 99.69% | 99.93% | 99.95% | 0.9980 |
| **Meixner Moments Alone (Isolated)** | 980 | 3.83 KiB / img (3,920 B) | 99.96% | 99.99% | 100.00% | 0.9998 |
| **Krawtchouk Moments Alone (Isolated)** | 980 | 3.83 KiB / img (3,920 B) | 99.83% | 99.93% | 99.95% | 0.9988 |
| **Tchebichef Moments Alone (Isolated)** | 980 | 3.83 KiB / img (3,920 B) | 99.97% | 100.00% | 100.00% | 0.9999 |
| **Triple Moments Combined** | 2,940 | 11.48 KiB / img (11,760 B) | 99.98% | 99.99% | 100.00% | 0.9999 |
| **Full Proposed Framework (AE + 3 Moments)** | **3,196** | **12.48 KiB / img (12,784 B)** | **99.98%** | **99.99%** | **100.00%** | **0.9999** |

---

## 5. Paired-Copy Detection Evaluation

### 5.1 Validation Threshold Selection
Tuned strictly on the 134 validation IDs ($9,916$ positive copy pairs vs. $8,911$ negative original pairs) to maximize F1-score:
- **Proposed V3:** $\tau^*_{\text{proposed}} = 0.54$ (Cosine Similarity $\ge 0.54 \implies$ Copy; Validation F1: 98.37%, FPR: 0.0000%)
- **Base Paper:** $\tau^*_{\text{base}} = 33.0$ (L2 Distance $\le 33.0 \implies$ Copy; Validation F1: 94.68%, FPR: 0.0000%)

### 5.2 Held-Out Test Detection Performance
Evaluated at frozen $\tau^*$ on the 268 held-out test identities ($19,832$ positive copy pairs and $35,778$ negative unrelated image pairs):

| Detection Metric | Proposed Method (V3) | Base Paper (*ACM TOMM 2024*) | Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Decision Rule** | $\text{sim}(u, v) \ge 0.54$ | $\|h_1 - h_2\|_2 \le 33.0$ | Fair validation tuning |
| **True Positives (TP)** | **19,242** | 17,846 | +1,396 detected copies |
| **False Negatives (FN)** | **590** | 1,986 | -1,396 missed copies |
| **False Positives (FP)** | **0** | 9 | -9 false alarms |
| **True Negatives (TN)** | **35,778** | 35,769 | Perfect negative rejection |
| **Detection Recall (%)** | **97.03%** | 89.99% | **+7.04%** |
| **False Positive Rate (FPR)** | **0.0000%** (0 / 35,778 observed) | 0.0252% (9 / 35,778 observed) | Zero observed false alarms |
| **Detection Precision (%)** | **100.00%** | 99.95% | **+0.05%** |
| **Detection F1-Score (%)** | **98.49%** | 94.71% | **+3.78%** |

### 5.3 Per-Attack Detection Recall Breakdown

| Attack Code | Attack Description | Query Count | Proposed V3 Recall | Base Paper Recall | Delta ($\Delta$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SN** | Speckle / Gaussian Noise | 2,680 | **100.00%** | 64.70% | **+35.30%** |
| **SPN** | Salt & Pepper Noise | 2,680 | **100.00%** | 73.17% | **+26.83%** |
| **GC** | Gamma Correction | 1,072 | **100.00%** | 93.10% | **+6.90%** |
| **BA** | Brightness Adjustment | 1,072 | **100.00%** | 84.42% | **+15.58%** |
| **CA** | Contrast Adjustment | 1,072 | **100.00%** | 100.00% | 0.00% |
| **GLF** | Gaussian Lowpass Filter | 2,144 | **100.00%** | 99.53% | **+0.47%** |
| **JC** | JPEG Compression | 2,144 | **100.00%** | 100.00% | 0.00% |
| **IS** | Image Scaling | 1,608 | **100.00%** | 99.75% | **+0.25%** |
| **WE** | Wiener Filtering | 2,680 | **100.00%** | 100.00% | 0.00% |
| **CO** | Image Cropping | 2,680 | 77.99% | **97.54%** | *-19.55%* |

---

## 6. Original-Gallery Retrieval Evaluation

- **Gallery Size:** 268 reference original images  
- **Query Set:** 19,832 attacked copies  
- **Indexing Engines:** FAISS `IndexFlatIP` (Proposed V3) vs. FAISS `IndexFlatL2` (Base Paper)  
- **Hardware Environment:** AMD64 Family 25 Model 124 Stepping 0 (6 physical cores, 12 logical cores), 15.27 GB RAM, Windows 11  

| Retrieval Metric | Proposed Method (V3) | Base Paper (*ACM TOMM 2024*) | Delta |
| :--- | :---: | :---: | :---: |
| **Top-1 Accuracy / Recall** | **99.98%** | 98.63% | **+1.35%** |
| **Top-5 Accuracy / Recall** | **99.99%** | 99.74% | **+0.25%** |
| **Top-10 Accuracy / Recall** | **100.00%** | 99.89% | **+0.11%** |
| **Mean Reciprocal Rank (MRR)** | **0.9999** | 0.9913 | **+0.0086** |
| **Query Search Latency** | 0.0128 ms / query | 0.0013 ms / query | Real-time (<0.02 ms) |

---

## 7. Measured Feature Extraction Speed Benchmark

### 7.1 Protocol and Provenance
Extraction latency was measured on a fixed sample of **30 images** (15 originals, 15 diverse attack copies) $\times$ **3 repeated trials** = **90 measurements per method** using `time.perf_counter()`. Model loading and basis construction were strictly excluded from per-image timing, and both pipelines were primed with 3 warm-up runs:

- **Benchmark Log:** [`MyWork/proposed_method/v3_speed_benchmark_measured.json`](file:///C:/Users/jaswa/Downloads/Honors/MyWork/proposed_method/v3_speed_benchmark_measured.json)
- **Reported Hardware:** AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD (6 physical cores, 12 logical cores), 15.27 GB total RAM, Windows 11 (`Windows-11-10.0.26300-SP0`).
- **Software Stack:** Python 3.13.7, TensorFlow 2.21.0, NumPy 2.4.4, OpenCV 5.0.0, FAISS 1.15.1.
- **Device Utilization Status:** CPU and GPU percentage utilization during extraction were **unreported** by the benchmark script; CPU execution is confirmed by TensorFlow startup messages, but core loads and GPU metrics were not instrumented.

### 7.2 Latency Statistics (Recomputed from 90 Recorded Trials)
The median was computed by sorting all 90 individual measurements and taking the average of the 45th and 46th elements (0-indexed indices 44 and 45):
- **Proposed V3:** Elements at index 44 and 45 are $29.72\text{ ms}$ and $29.75\text{ ms} \implies \text{Median} = \mathbf{29.74\text{ ms}}$ (recorded as $29.73\text{ ms}$ in the JSON summary block).
- **Base Paper:** Elements at index 44 and 45 are $895.92\text{ ms}$ and $902.98\text{ ms} \implies \text{Median} = \mathbf{899.45\text{ ms}}$.

| Method | Mean Latency (ms / img) | Std Dev (ms) | Median Latency (ms) | Throughput (img / s) |
| :--- | :---: | :---: | :---: | :---: |
| **Base Paper (*ACM TOMM 2024*)** | 897.50 ms | 95.92 ms | 899.45 ms | 1.11 img / s |
| **Proposed Method (V3)** | **30.49 ms** | **3.79 ms** | **29.74 ms** | **32.80 img / s** |

- **Measured Speedup Factor:** **$29.44\times$ faster** ($897.50 \text{ ms}$ vs. $30.49 \text{ ms}$ per image based on means; $30.25\times$ based on medians).
- **Audit of Unverified Batched Generation Claim:** An earlier console observation of 57.1 img/s (17.51 ms/image) was noted during the full 100,350 dataset generation run; however, because no standalone benchmark log or persistent artifact file for that batched run exists within `MyWork`, that observation is treated as **unverified**. The official benchmark speedup claim is strictly bounded to the verified 90-trial measurement ($29.44\times$, $30.49\text{ ms}$ vs. $897.50\text{ ms}$).
- **Status of Older Report Timings:** The resource section of [`v3_final_evaluation_report.json`](file:///C:/Users/jaswa/Downloads/Honors/MyWork/proposed_method/v3_final_evaluation_report.json) contains earlier extraction speed entries (`19.8 ms` and `898.41 ms`). That JSON is an earlier evaluation record whose preliminary timing placeholders are **formally superseded** by the dedicated 90-trial benchmark saved in `v3_speed_benchmark_measured.json`.

---

## 8. Storage Footprint Analysis (Consistent Units)

Storage requirements are broken down into on-disk CSV files, raw float-vector representations, and FAISS index sizes. Units are provided in both binary units (IEC: KiB, MiB, GiB; base $1024$) and decimal units (SI: kB, MB, GB; base $1000$), alongside exact byte counts:

| Storage Dimension | Proposed Method (V3) | Base Paper (*ACM TOMM 2024*) | Classification |
| :--- | :---: | :---: | :--- |
| **Feature Vector Dimension** | 3,196 float32 | 56 float32 | Architectural design |
| **Per-Image Raw Vector Size** | 12,784 bytes<br>(**12.48 KiB** / 12.78 kB) | 224 bytes<br>(**0.219 KiB** / 0.224 kB) | Exact ($D \times 4 \text{ bytes}$) |
| **Full 100,350 Dataset (Raw Vectors)** | 1,282,874,400 bytes<br>(**1,223.44 MiB** / **1.195 GiB**)<br>(1,282.87 MB / 1.283 GB) | 22,478,400 bytes<br>(**21.44 MiB** / 0.021 GiB)<br>(22.48 MB / 0.022 GB) | Exact ($N \times D \times 4 \text{ bytes}$) |
| **Descriptor CSV Size on Disk** | 3,936,855,180 bytes<br>(**3,754.48 MiB** / **3.666 GiB**)<br>(3,936.86 MB / 3.937 GB) | 17,215,530 bytes<br>(**16.42 MiB** / 0.016 GiB)<br>(17.22 MB / 0.017 GB) | Measured file size on disk |
| **FAISS Index (268 Gallery Originals)** | 3,426,157 bytes<br>(**3.267 MiB** / 3.426 MB) | 60,077 bytes<br>(**58.67 KiB** / 60.08 kB) | **Calculated Estimate**<br>($268 \times D \times 4 \text{ B} + 45 \text{ B header}$) |
| **FAISS Index (100,350 Dataset)** | 1,282,874,445 bytes<br>(**1,223.44 MiB** / **1.195 GiB**)<br>(1,282.87 MB / 1.283 GB) | 22,478,445 bytes<br>(**21.44 MiB** / 0.021 GiB)<br>(22.48 MB / 0.022 GB) | **Calculated Estimate**<br>($100,350 \times D \times 4 \text{ B} + 45 \text{ B header}$) |

> **Note on Index Sizing:** Because no serialized `.faiss` index files are permanently stored on disk in `MyWork`, the index storage figures are **calculated estimates** based on FAISS flat index memory layout (contiguous float32 array plus standard flat index header overhead of 45 bytes). They are not claimed as pre-existing saved disk measurements.

**Trade-Off Assessment:** Proposed V3 requires $57.1\times$ more storage than the base paper (1.195 GiB vs. 21.44 MiB for the full 100k dataset raw vectors). Because 1.195 GiB fits within workstation RAM, this trade-off is practical given the $29.44\times$ feature extraction speedup and substantially improved noise robustness.

---

## 9. Scientific Limitations and Boundary Conditions

1. **Empirical Nature of Zero False Positives:**  
   The observed false positive rate of **0.0000% (0 / 35,778)** represents empirical performance on the finite set of 35,778 pairwise comparisons between distinct original images in the UCID test split. It is **not** an absolute or mathematical guarantee that false positives cannot occur in arbitrary or open-web image distributions.

2. **Severe Cropping Degradation (`CO`):**  
   Under severe spatial cropping, Proposed V3 achieved **77.99% detection recall**, whereas the base paper achieved **97.54% recall** (a deficit of -19.55%). Because V3 relies on a fixed $7 \times 7$ grid partition of $32 \times 32$ pixel blocks, spatial cropping translates and truncates block boundaries, causing moment coefficients to shift. By contrast, the base paper's multi-resolution 3D DWT + frontal slice t-SVD retains more global energy under cropping. Future iterations should incorporate bounding box normalization or multi-scale spatial pooling to mitigate this degradation.

3. **Scope of Claims:**  
   - Invariance claims apply strictly to the 10 evaluated attack classes on UCID.
   - Robustness to arbitrary large rotations ($90^\circ, 180^\circ$) without pre-alignment is unverified and not claimed.
