# Honors Defense Presentation Script & Examination Q&A Guide

**Title:** Robust Image Copy Detection via Convolutional Autoencoders and Multi-Orthogonal Polynomial Moments  
**Target Duration:** 10 – 12 minutes (Slide presentation) + 5 – 10 minutes (Committee Q&A)  
**Slide Deck:** [`MyWork/presentation/honors_presentation.pptx`](file:///C:/Users/jaswa/Downloads/Honors/MyWork/presentation/honors_presentation.pptx)  
**Verified Evidence Base:** `MyWork/proposed_method/v3_revised_academic_summary.md`

---

## 1. Slide-by-Slide Spoken Script & Timing

### Slide 1: Title Slide (0:00 – 0:45)
> *"Good morning, esteemed committee members. Today I am presenting my Honors research project on **Robust Image Copy Detection via Convolutional Autoencoders and Multi-Orthogonal Polynomial Moments**.*  
> *In this work, we address a foundational challenge in digital media security and copyright protection: how to design a perceptual hashing framework that is fast enough for web-scale deployment, resilient against aggressive image manipulations, and guarantees high precision without false alarms."*

---

### Slide 2: Motivation & Background (0:45 – 2:00)
> *"Why does Image Copy Detection matter? Every day, billions of digital images are uploaded to online platforms. Content creators, news agencies, and copyright enforcement bodies need automated systems to detect unauthorized copies, cropped re-uploads, and tampered imagery.*  
> *However, existing perceptual hashing systems face an inherent trilemma:  
> 1. Deep learning backbones like VGG16 or ResNet achieve strong accuracy, but their computational overhead is far too slow for real-time querying.  
> 2. Compact legacy hashes sacrifice representation power and fail under heavy noise.  
> 3. Large embeddings demand gigabytes of index storage.  
> Our goal was to resolve this trilemma: engineer a method that accelerates feature extraction by an order of magnitude, provides near-perfect noise invariance, and adheres to a rigorous, leakage-free evaluation standard."*

---

### Slide 3: The Reference Baseline (ACM TOMM 2024) (2:00 – 3:15)
> *"To benchmark our work, we directly reproduced the state-of-the-art method published by Yu, Tang et al. in **ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM 2024)**.*  
> *Their approach extracts deep convolutional features from VGG16, applies a 3D Discrete Wavelet Transform, compresses them using tensor SVD to 40 dimensions, and appends 16 Meixner moment features to produce a 56-D hash.*  
> *When we implemented and audited their complete pipeline, we identified critical bottlenecks:*  
> *First, their 3D DWT and tensor t-SVD pipeline takes **897.5 milliseconds per image**—meaning it can only process one image per second.  
> Second, when subjected to high-frequency noise attacks, its recall collapses to 64.7% for speckle noise and 73.2% for salt-and-pepper noise.  
> Finally, their Euclidean distance matching lacks fast approximate indexing."*

---

### Slide 4: Proposed Framework Overview (3:15 – 4:30)
> *"To solve these challenges, we designed a hybrid dual-branch architecture.*  
> *Branch 1 captures global semantics using a self-supervised Convolutional Autoencoder. With just 4 convolution-pooling stages, it compresses a 224x224 RGB image into a compact 256-dimensional latent representation in under 4 milliseconds.*  
> *Branch 2 captures invariant local structures. We partition the image into 49 spatial blocks of 32x32 pixels, and project each block onto three discrete orthogonal polynomial bases: Meixner, Krawtchouk, and Tchebichef moments.*  
> *By concatenating global and local features into a 3,196-dimensional vector and applying L2-normalization, cosine similarity between images reduces to a fast inner product, enabling sub-millisecond retrieval with FAISS."*

---

### Slide 5: Mathematical Foundations: Multi-Orthogonal Moments (4:30 – 5:45)
> *"A key theoretical innovation in our framework is the multi-orthogonal moment formulation.*  
> *Why combine three moment families? Single families have non-uniform information density across spatial coordinates.  
> Meixner moments, defined with a negative binomial weight, excel at capturing smooth exponentially decaying gradients.  
> Krawtchouk moments, weighted binomially, center energy around block midpoints, excelling at localized edge detection.  
> Tchebichef moments use uniform weights, providing optimal energy compaction across the entire block.*  
> *Crucially, we rigorously verified the mathematical orthonormality of all basis matrices: $T^T T = I$, with off-diagonal errors below $10^{-7}$. This eliminates feature cross-correlation and guarantees unitary energy conservation across all 49 blocks."*

---

### Slide 6: Leakage-Safe Experimental Protocol (5:45 – 7:00)
> *"A frequent methodological failure in prior image copy literature is data leakage—evaluating models on manipulated copies where the original image was part of the training set.*  
> *We established a strictly leakage-free protocol on the UCID benchmark of 100,350 images (1,338 original images with 74 attacks each).*  
> *Using a documented manifest with fixed seed 42, we partitioned the data strictly by Original Image Identity:*  
> *936 clean original images were used for autoencoder training.  
> 134 clean original images were used for validation and threshold tuning.  
> 268 original image identities were held out entirely. Final testing was conducted on 19,832 query copies and 35,778 negative original-to-original pairs. There is zero data overlap across partitions."*

---

### Slide 7: Speedup Benchmark: 29.44x Faster (7:00 – 8:00)
> *"Turning to our empirical findings: we conducted a live, 90-trial speed benchmark using high-precision performance counters, excluding model loading and priming with warm-up runs.*  
> *The ACM TOMM 2024 baseline required an average of **897.50 milliseconds** per image—processing just 1.1 images per second.  
> Our proposed method extracts the full descriptor in **30.49 milliseconds**, achieving **32.80 images per second**.*  
> *This represents a **29.44-times speedup**—allowing a standard 6-core workstation to process over 118,000 images per hour compared to just 4,000 for the baseline."*

---

### Slide 8: Paired-Copy Detection & False Positive Control (8:00 – 9:00)
> *"In copy detection on the held-out test split, our method achieved **97.03% recall**, compared to **89.99%** for the base paper—a +7.04% absolute improvement, detecting 1,396 more copies.*  
> *More importantly, we evaluated false positive control across 35,778 distinct pairwise comparisons between unrelated original images. Our method produced **zero false positives**, yielding **100.00% precision** and an **F1-score of 98.49%**, whereas the baseline generated 9 false alarms."*

---

### Slide 9: Attack Breakdown & Noise Superiority (9:00 – 10:00)
> *"When we break down performance across specific attack categories, our method's biggest strength is high-frequency noise invariance:*  
> *Under Speckle Noise, the base paper collapses to 64.70% recall; our method achieves **100.00%** (+35.30% improvement).*  
> *Under Salt & Pepper noise, the base paper achieves 73.17%; our method achieves **100.00%** (+26.83% improvement).*  
> *Because discrete orthogonal moments project intensity onto low-order polynomial surfaces, uncorrelated pixel noise is filtered out analytically. We also achieve 100% recall on JPEG compression, Gaussian blur, Wiener filtering, scaling, and contrast adjustments."*

---

### Slide 10: Gallery Retrieval & Ablation Study (10:00 – 11:00)
> *"In original-gallery retrieval across 268 reference originals and 19,832 queries, our FAISS inner-product index achieved **99.98% Top-1 accuracy** and **100.00% Top-10 recall**, with a Mean Reciprocal Rank of **0.9999** and a query search latency of just **12 microseconds**.*  
> *Our component ablation study, which strictly isolated each moment family across all 49 blocks, verified that every component contributes: while the autoencoder alone achieves 99.69%, adding Meixner, Krawtchouk, and Tchebichef moments systematically elevates Top-1 recall to 99.98%."*

---

### Slide 11: Trade-offs & Limitations (11:00 – 11:45)
> *"An honest scientific defense requires transparent discussion of trade-offs.*  
> *First, storage: our 3,196-D descriptor requires 12.48 KiB per image, compared to 0.22 KiB for the baseline's 56-D hash. Storing 100,000 raw descriptors requires 1.195 GiB of RAM. On any modern workstation, 1.2 GiB is negligible and easily accommodated.*  
> *Second, cropping: under severe cropping, our recall drops to 77.99% versus 97.54% for the baseline. This is because rigid 7x7 spatial blocks shift when image boundaries are removed. In future work, we plan to resolve this using Spatial Pyramid Pooling or bounding-box alignment."*

---

### Slide 12: Conclusion (11:45 – 12:30)
> *"To conclude, our work demonstrates that:  
> 1. Replacing 3D-DWT and tensor SVD with a convolutional autoencoder and vectorized orthogonal moments yields a **29.44x speedup**.  
> 2. Combining Meixner, Krawtchouk, and Tchebichef moments provides **superior noise robustness** (+35% on speckle noise).  
> 3. Zero false positives were observed on 35,778 negative test pairs, achieving **100% precision**.  
> 4. All claims are supported by a strictly leakage-free evaluation protocol.*  
> *Thank you very much. I look forward to your questions."*

---

## 2. Anticipated Examination Questions & Ready Answers

### Q1: *"Why is your feature vector 3,196 dimensions while the base paper is only 56 dimensions? Isn't smaller always better?"*
> **Answer:**  
> *"Smaller is only better if accuracy and speed are preserved. The 56-D hash in the base paper loses critical spatial detail and collapses under noise (dropping to 64.7% recall). Moreover, computing their 56-D hash requires nearly 900 ms of 3D-DWT and tensor SVD.*  
> *Our 3,196-D vector requires only 12.48 KiB per image. For 100,000 images, the entire vector index occupies just 1.195 GiB, which easily fits in workstation RAM. In exchange, we gain a 29x extraction speedup, 100% precision, and sub-millisecond FAISS search."*

---

### Q2: *"How did you prevent data leakage in your evaluation?"*
> **Answer:**  
> *"We partitioned the dataset strictly by Original Image Identity, not by randomly splitting the 100,350 manipulated images.  
> The 1,338 original images were split with fixed seed 42 into 936 training, 134 validation, and 268 test identities.  
> The autoencoder was trained only on the 936 clean originals. Decision thresholds were tuned only on the 134 validation identities.  
> The 268 test identities—and all 19,832 of their manipulated copies—were completely unseen until the final test run."*

---

### Q3: *"Why did you use three moment families instead of just one?"*
> **Answer:**  
> *"Each discrete orthogonal polynomial family has distinct weighting properties:  
> • Meixner uses a negative binomial weight, capturing smooth gradients.  
> • Krawtchouk uses a binomial weight centered at the block midpoint, capturing localized edges.  
> • Tchebichef uses uniform weighting, providing global energy compaction.  
> In our ablation study, while individual families achieved 99.8% to 99.9% recall, combining all three achieved 99.98% Top-1 recall, 100.0% Top-10 recall, and an MRR of 0.9999, demonstrating genuine complementarity."*

---

### Q4: *"How did you verify that your moment bases are actually orthogonal?"*
> **Answer:**  
> *"We audited the basis transformation matrices $T$ of size $32 	imes 15$ by computing $T^T T$ and evaluating the maximum absolute difference from the identity matrix: $\|T^T T - I\|_\infty$.  
> For Krawtchouk and Tchebichef, the error was on the order of $10^{-16}$ (machine precision). For Meixner, Gram-Schmidt orthonormalization yielded an error below $4.77 	imes 10^{-8}$. Both mathematically and computationally, mutual orthogonality is strictly satisfied."*

---

### Q5: *"Why does your method perform worse on cropping (77.99% vs 97.54%)?"*
> **Answer:**  
> *"That is our main architectural limitation. We divide the image into a rigid $7 	imes 7$ grid of $32 	imes 32$ blocks. When an image undergoes heavy cropping, the spatial coordinates of blocks shift, so block $(i, j)$ no longer corresponds to the same visual content.  
> The base paper's multi-level 3D DWT and global t-SVD retains more global energy under cropping. In future work, we plan to resolve this by implementing Spatial Pyramid Pooling or detecting salient bounding boxes prior to moment extraction."*

---

### Q6: *"Is zero false positives a universal guarantee?"*
> **Answer:**  
> *"No, and we explicitly document this limitation. The zero false positive rate is an empirical observation on the 35,778 pairwise comparisons between distinct original images in our held-out test split. In an open-web deployment with billions of images, collision probability is non-zero, though our cosine threshold of 0.54 provides a very wide margin of safety."*

---

### Q7: *"Why did you use FAISS IndexFlatIP instead of an approximate index like IVF or HNSW?"*
> **Answer:**  
> *"Because all our descriptors are L2-normalized to unit Euclidean length, inner product search is mathematically identical to exact cosine similarity search.  
> For a gallery of 268 images, IndexFlatIP executes in just 12 microseconds without any loss of accuracy. For web-scale deployment with millions of images, FAISS IVF-PQ (Inverted File with Product Quantization) can be dropped in directly to compress the vectors and perform sub-millisecond approximate search."*
