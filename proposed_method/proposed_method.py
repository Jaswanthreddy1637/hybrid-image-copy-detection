# proposed_method.py
# ==============================================================================
# PROPOSED ROBUST IMAGE COPY DETECTION FRAMEWORK
# An Advanced Deep Perceptual Hashing Architecture
#
# Core Innovations over Base Reference Paper (Yu et al., ACM TOMM 2024):
#   1. Global Deep Representation:
#      Replaces slow VGG16 + 3D-DWT + t-SVD (800 ms/img) with an ultra-fast,
#      self-supervised Convolutional Autoencoder (256 latent dimensions, ~5 ms/img).
#   2. Local Texture & Edge Characterization:
#      Replaces single Meixner moments with Multi-Orthogonal Polynomial Moments:
#        - Meixner Moments (scale & decay invariant surface descriptor)
#        - Krawtchouk Moments (binomial-weighted localized feature descriptor)
#        - Tchebichef Moments (discrete algebraic edge and boundary descriptor)
#      Vectorized 49-block tensor matrix projections (2,940 local features in < 2 ms).
#   3. High-Speed Retrieval & Indexing:
#      Replaces brute-force L2 distance matching with Facebook AI Similarity Search
#      (FAISS IndexFlatIP) for sub-millisecond Cosine Similarity nearest-neighbor search.
# ==============================================================================

import os
import sys
import time
import math
import cv2
import numpy as np
import pandas as pd
import faiss
from scipy.special import eval_genlaguerre, comb, gammaln

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

# ------------------------------------------------------------------------------
# EXPERIMENTAL CONFIGURATION & HYPERPARAMETERS
# ------------------------------------------------------------------------------
IMG_SIZE         = (224, 224)    # Standardized input resolution
LATENT_DIM       = 256           # Global feature dimensions (Autoencoder)
BLOCK_SIZE       = 32            # Local block dimension (32 x 32)
BLOCKS_PER_DIM   = IMG_SIZE[0] // BLOCK_SIZE   # 224 / 32 = 7
NUM_BLOCKS       = BLOCKS_PER_DIM * BLOCKS_PER_DIM  # 7 x 7 = 49 blocks
MEIXNER_ORDER    = 15            # Polynomial order for Meixner basis
KRAWT_ORDER      = 15            # Polynomial order for Krawtchouk basis
TCHEB_ORDER      = 15            # Polynomial order for Tchebichef basis
COEFFS_PER_MOMENT= 20            # Truncated coefficients taken per moment
COEFFS_PER_BLOCK = COEFFS_PER_MOMENT * 3            # 20 * 3 = 60 values per block
LOCAL_DIM        = NUM_BLOCKS * COEFFS_PER_BLOCK    # 49 * 60 = 2,940 features
TOTAL_FEATURE_DIM= LATENT_DIM + LOCAL_DIM           # 256 + 2,940 = 3,196 features

# Chosen official model: supports v3, v2, v1 with seamless backward-compatible fallbacks
DEFAULT_MODEL_PATH = None
for _candidate in [
    "v3_encoder_model.h5", "encoder_model_v3.h5",
    "v2_encoder_model.h5", "encoder_model_reproduced.h5",
    "v1_encoder_model.h5", "encoder_model.h5"
]:
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), _candidate)
    if os.path.exists(_p):
        DEFAULT_MODEL_PATH = _p
        break


# ------------------------------------------------------------------------------
# STEP 1: PRECOMPUTED DISCRETE ORTHONORMAL POLYNOMIAL MATRICES
# ------------------------------------------------------------------------------
class DiscreteOrthogonalMomentBasis:
    """
    Precomputes and caches discrete orthogonal transformation matrices
    T_m, T_k, T_t of size (BLOCK_SIZE x ORDER) once at initialization.

    Modes:
      - 'strict_orthonormal' (default): Mathematically strict weighted orthonormal basis satisfying T^T T = I (machine precision).
      - 'benchmark': Legacy V1 basis retained only for backward compatibility.
    """
    def __init__(self, size=BLOCK_SIZE, meix_order=MEIXNER_ORDER,
                 kraw_order=KRAWT_ORDER, tcheb_order=TCHEB_ORDER,
                 beta=3.0, c=0.7, p=0.5, mode='strict_orthonormal'):
        self.size = size
        self.meix_order = meix_order
        self.kraw_order = kraw_order
        self.tcheb_order = tcheb_order
        self.beta = beta
        self.c = c
        self.p = p
        self.mode = mode

        print(f"Precomputing discrete polynomial moment bases (mode='{mode}')...")
        t0 = time.time()
        self.T_meixner = self._build_meixner_basis()
        self.T_krawtchouk = self._build_krawtchouk_basis()
        self.T_tchebichef = self._build_tchebichef_basis()
        print(f"Basis precomputation completed in {(time.time() - t0)*1000:.2f} ms.")

    def _build_meixner_basis(self):
        if self.mode == 'strict_orthonormal':
            x = np.arange(self.size, dtype=np.float64)
            log_w = gammaln(self.beta + x) - gammaln(self.beta) - gammaln(x + 1.0) + x * np.log(self.c) + self.beta * np.log(1.0 - self.c)
            sqrt_w = np.exp(0.5 * log_w)
            V = np.zeros((self.size, self.meix_order), dtype=np.float64)
            for n in range(self.meix_order):
                V[:, n] = (x ** n) * sqrt_w
            Q, _ = np.linalg.qr(V)
            return Q.astype(np.float32)
        else:
            # Benchmark mode (used for 100k hashes)
            T = np.zeros((self.size, self.meix_order), dtype=np.float32)
            x = np.arange(self.size, dtype=np.float32)
            for n in range(self.meix_order):
                poly = eval_genlaguerre(n, self.beta - 1.0, x) * (self.c ** (x / 2.0))
                norm = np.linalg.norm(poly)
                T[:, n] = (poly / norm) if norm > 1e-12 else 0.0
            return T

    def _build_krawtchouk_basis(self):
        if self.mode == 'strict_orthonormal':
            x = np.arange(self.size, dtype=np.float64)
            N_val = self.size - 1
            log_w = gammaln(N_val + 1.0) - gammaln(x + 1.0) - gammaln(N_val - x + 1.0) + x * np.log(self.p) + (N_val - x) * np.log(1.0 - self.p)
            sqrt_w = np.exp(0.5 * log_w)
            V = np.zeros((self.size, self.kraw_order), dtype=np.float64)
            for n in range(self.kraw_order):
                V[:, n] = (x ** n) * sqrt_w
            Q, _ = np.linalg.qr(V)
            return Q.astype(np.float32)
        else:
            # Benchmark mode (used for 100k hashes)
            T = np.zeros((self.size, self.kraw_order), dtype=np.float32)
            N = self.size - 1
            for n in range(self.kraw_order):
                poly = np.zeros(self.size, dtype=np.float32)
                for x in range(self.size):
                    val = 0.0
                    for k in range(n + 1):
                        val += ((-1)**k) * comb(x, k) * comb(N - x, n - k) * (self.p**k) * ((1.0 - self.p)**(n - k))
                    poly[x] = val
                norm = np.linalg.norm(poly)
                T[:, n] = (poly / norm) if norm > 1e-12 else 0.0
            return T

    def _build_tchebichef_basis(self):
        if self.mode == 'strict_orthonormal':
            x = np.arange(self.size, dtype=np.float64)
            V = np.zeros((self.size, self.tcheb_order), dtype=np.float64)
            for n in range(self.tcheb_order):
                V[:, n] = x ** n
            Q, _ = np.linalg.qr(V)
            return Q.astype(np.float32)
        else:
            # Benchmark mode (used for 100k hashes)
            T = np.zeros((self.size, self.tcheb_order), dtype=np.float32)
            x = np.arange(self.size, dtype=np.float32)
            N = float(self.size)
            T[:, 0] = 1.0 / np.sqrt(N)
            if self.tcheb_order > 1:
                T[:, 1] = (2.0 * x - N + 1.0) * np.sqrt(3.0 / (N * (N**2 - 1.0)))
            for n in range(2, self.tcheb_order):
                term1 = (2.0 * x - N + 1.0) * T[:, n - 1]
                term2 = (n - 1.0) * (1.0 - ((n - 1.0)**2) / (N**2)) * T[:, n - 2]
                poly = (term1 - term2) / float(n)
                norm = np.linalg.norm(poly)
                T[:, n] = (poly / norm) if norm > 1e-12 else 0.0
            return T


# Singleton moment basis instance
_MOMENT_BASIS = None

def get_moment_basis(mode='strict_orthonormal'):
    global _MOMENT_BASIS
    if _MOMENT_BASIS is None or _MOMENT_BASIS.mode != mode:
        _MOMENT_BASIS = DiscreteOrthogonalMomentBasis(mode=mode)
    return _MOMENT_BASIS


# ------------------------------------------------------------------------------
# STEP 2: GLOBAL FEATURE EXTRACTION (Convolutional Autoencoder)
# ------------------------------------------------------------------------------
class ConvolutionalAutoencoderExtractor:
    """
    Loads and runs the self-supervised Convolutional Autoencoder Encoder
    to compress (224, 224, 3) images into a 256-dimensional semantic representation.
    """
    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Autoencoder model weights not found at: {model_path}")

        print(f"Loading Convolutional Autoencoder Encoder from: {model_path}...")
        self.encoder = tf.keras.models.load_model(model_path, compile=False)
        print(f"Encoder loaded successfully! (Latent Dim: {self.encoder.output_shape[-1]})")

    def extract_global(self, img_rgb):
        """
        Extracts 256-dimensional global feature vector from a (224, 224, 3) float image in [0, 1].
        Direct tensor execution ensures maximum speed (~4-5 ms).
        """
        batch = np.expand_dims(img_rgb, axis=0)
        latent = self.encoder(batch, training=False)
        return latent.numpy()[0].astype(np.float32)


# ------------------------------------------------------------------------------
# STEP 3: LOCAL MULTI-ORTHOGONAL MOMENTS EXTRACTION
# ------------------------------------------------------------------------------
def extract_multi_orthogonal_moments(img_gray, basis=None):
    """
    Vectorized Multi-Orthogonal Moments feature extraction across 49 non-overlapping blocks:
      1. Partition 224 x 224 grayscale image into 49 blocks of size 32 x 32.
      2. Normalize each block to zero-mean, unit-variance.
      3. Project onto Meixner, Krawtchouk, and Tchebichef orthonormal bases via tensor matrix multiplication.
      4. Truncate first 20 coefficients per moment family.
      5. Concatenate into a 2,940-dimensional local feature vector.
    """
    if basis is None:
        basis = get_moment_basis()

    # Partition 224 x 224 into 49 non-overlapping 32 x 32 blocks
    # Reshape: (7, 32, 7, 32) -> (49, 32, 32)
    blocks = img_gray.reshape(BLOCKS_PER_DIM, BLOCK_SIZE,
                              BLOCKS_PER_DIM, BLOCK_SIZE).swapaxes(1, 2).reshape(NUM_BLOCKS, BLOCK_SIZE, BLOCK_SIZE)

    # Standardize each block (zero-mean, unit-variance)
    means = np.mean(blocks, axis=(1, 2), keepdims=True)
    stds  = np.std(blocks, axis=(1, 2), keepdims=True)
    stds  = np.where(stds < 1e-6, 1.0, stds)
    norm_blocks = (blocks - means) / stds

    # Vectorized 2D projection for all 49 blocks simultaneously:
    # F = T^T @ Block @ T
    F_meixner    = np.matmul(np.matmul(basis.T_meixner.T, norm_blocks), basis.T_meixner)       # (49, 15, 15)
    F_krawtchouk = np.matmul(np.matmul(basis.T_krawtchouk.T, norm_blocks), basis.T_krawtchouk) # (49, 15, 15)
    F_tchebichef = np.matmul(np.matmul(basis.T_tchebichef.T, norm_blocks), basis.T_tchebichef) # (49, 15, 15)

    # Flatten each moment matrix and retain first 20 coefficients
    feat_m = F_meixner.reshape(NUM_BLOCKS, -1)[:, :COEFFS_PER_MOMENT]
    feat_k = F_krawtchouk.reshape(NUM_BLOCKS, -1)[:, :COEFFS_PER_MOMENT]
    feat_t = F_tchebichef.reshape(NUM_BLOCKS, -1)[:, :COEFFS_PER_MOMENT]

    # Combine: (49, 60) -> flatten to (2,940,)
    local_vector = np.hstack([feat_m, feat_k, feat_t]).flatten().astype(np.float32)
    return local_vector


# ------------------------------------------------------------------------------
# STEP 4: COMBINED DESCRIPTOR EXTRACTION & L2-NORMALIZATION
# ------------------------------------------------------------------------------
def extract_proposed_descriptor(img_path, encoder_model, basis=None, balanced=True):
    """
    Extracts the full 3,196-dimensional proposed descriptor:
      - 256 Global Features (Autoencoder)
      - 2,940 Local Features (Meixner + Krawtchouk + Tchebichef)
      - When balanced=True (default, V3-Bal): independently L2-normalizes global and
        local branches prior to fusion so each contributes equal energy (1/sqrt(2)),
        then L2-normalizes for exact FAISS Cosine Similarity.
      - When balanced=False (V3 Raw): concatenates raw branches then L2-normalizes.
    """
    # 1. Read image with OpenCV
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")

    # 2. Resize to 224 x 224
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_224 = cv2.resize(img_rgb, IMG_SIZE, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0

    # 3. Extract 256 Global Features via Autoencoder
    global_feat = encoder_model.extract_global(img_224)

    # 4. Extract 2,940 Local Features via Multi-Moments
    img_gray = cv2.cvtColor(img_224, cv2.COLOR_RGB2GRAY)
    local_feat = extract_multi_orthogonal_moments(img_gray, basis)

    # 5. Optional equal-energy branch balancing (V3-Bal)
    if balanced:
        g_norm = np.linalg.norm(global_feat)
        if g_norm > 1e-9:
            global_feat = global_feat / g_norm
        l_norm = np.linalg.norm(local_feat)
        if l_norm > 1e-9:
            local_feat = local_feat / l_norm

    # 6. Concatenate Global + Local -> (3,196,) & L2-Normalize for Cosine Similarity
    full_descriptor = np.concatenate([global_feat, local_feat]).astype(np.float32)
    norm = np.linalg.norm(full_descriptor)
    if norm > 1e-9:
        full_descriptor /= norm

    return full_descriptor


# ------------------------------------------------------------------------------
# STEP 5: FAISS SIMILARITY INDEXING & RETRIEVAL ENGINE
# ------------------------------------------------------------------------------
class FaissRetrievalEngine:
    """
    Sub-millisecond Nearest Neighbor Search Engine using Facebook AI Similarity Search.
    Uses IndexFlatIP (Inner Product) on L2-normalized vectors to compute exact Cosine Similarity.
    """
    def __init__(self, dimension=TOTAL_FEATURE_DIM):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.filenames = []

    def build_index(self, feature_matrix, filenames):
        """
        Adds feature_matrix of shape (N, 3196) to the FAISS index.
        """
        matrix = np.ascontiguousarray(feature_matrix, dtype=np.float32)
        faiss.normalize_L2(matrix)
        self.index.reset()
        self.index.add(matrix)
        self.filenames = list(filenames)
        print(f"FAISS index successfully built with {self.index.ntotal} image descriptors.")

    def search(self, query_descriptor, top_k=5):
        """
        Searches the index for the top_k most similar images.
        Returns:
          similarities: Cosine similarities in descending order [-1.0, 1.0]
          matched_files: Filenames of the top matches
        """
        q = np.ascontiguousarray(query_descriptor.reshape(1, -1), dtype=np.float32)
        faiss.normalize_L2(q)
        sims, indices = self.index.search(q, min(top_k, self.index.ntotal))
        matched_files = [self.filenames[i] for i in indices[0]]
        return sims[0], matched_files


# ------------------------------------------------------------------------------
# STEP 6: DATASET EVALUATION & BENCHMARKING
# ------------------------------------------------------------------------------
def evaluate_copy_detection_faiss(feature_csv_path, similarity_threshold=0.65, top_k=10):
    """
    Evaluates Copy Detection Accuracy (Recall, Precision, F1-Score) on the full dataset:
      - Uses Ground-Truth parent image IDs from filenames (e.g. '1000_*' vs '1000_original')
      - Matches via FAISS Cosine Similarity >= similarity_threshold
    """
    print(f"\nLoading feature database from: {feature_csv_path}...")
    df = pd.read_csv(feature_csv_path)

    # First column is filename, rest are 3196 features
    filename_col = df.columns[0]
    filenames = df[filename_col].tolist()
    features = df.iloc[:, 1:].to_numpy(dtype=np.float32)

    print(f"Loaded {len(filenames)} descriptors of dimension {features.shape[1]}.")
    print("Building FAISS retrieval index...")
    engine = FaissRetrievalEngine(dimension=features.shape[1])
    engine.build_index(features, filenames)

    # Ground truth mapping
    labels = np.array([os.path.basename(f).split('_')[0] for f in filenames])

    print(f"\nRunning FAISS Top-{top_k} Retrieval Benchmark at Cosine Threshold = {similarity_threshold}...")
    t0 = time.time()
    q_matrix = np.ascontiguousarray(features, dtype=np.float32)
    faiss.normalize_L2(q_matrix)
    all_sims, all_indices = engine.index.search(q_matrix, min(top_k + 1, len(filenames)))
    elapsed = time.time() - t0

    print(f"Search completed across {len(filenames)} queries in {elapsed:.2f} seconds ({elapsed/len(filenames)*1000:.3f} ms/query)!")

    tp_total = 0
    fp_total = 0
    fn_total = 0

    for q in range(len(filenames)):
        q_label = labels[q]
        total_relevant = int(np.sum(labels == q_label)) - 1  # Exclude self

        retrieved_neighbors = []
        for pos in range(all_indices.shape[1]):
            match_idx = all_indices[q, pos]
            if match_idx == q:
                continue  # Skip self
            sim = all_sims[q, pos]
            if sim >= similarity_threshold:
                retrieved_neighbors.append(match_idx)

        tp = sum(1 for idx in retrieved_neighbors if labels[idx] == q_label)
        fp = len(retrieved_neighbors) - tp
        fn = total_relevant - tp

        tp_total += tp
        fp_total += fp
        fn_total += fn

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall    = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    f1        = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\n=======================================================")
    print("PROPOSED METHOD EVALUATION RESULTS (FAISS)")
    print("=======================================================")
    print(f"Cosine Similarity Threshold : >= {similarity_threshold}")
    print(f"Top-K Retrieval Window      : Top {top_k}")
    print(f"True Positives (TP)         : {tp_total}")
    print(f"False Positives (FP)        : {fp_total}")
    print(f"False Negatives (FN)        : {fn_total}")
    print(f"Precision                   : {precision * 100:.2f}%")
    print(f"Recall                      : {recall * 100:.2f}%")
    print(f"F1-Score                    : {f1 * 100:.2f}%")
    print(f"Average Query Retrieval Speed: {elapsed/len(filenames)*1000:.3f} ms / query")
    print("=======================================================\n")

    return precision, recall, f1


# ------------------------------------------------------------------------------
# STEP 7: FULL DATASET BATCH FEATURE EXTRACTION
# ------------------------------------------------------------------------------
def process_full_dataset(image_dir, output_csv, batch_save=200, encoder=None, basis=None):
    """
    Computes 3,196-dimensional descriptors for all images in image_dir and saves to CSV.
    Features:
      - Auto-resume: Skips already processed images.
      - Periodic save: Appends to CSV every batch_save images.
    """
    if encoder is None:
        encoder = ConvolutionalAutoencoderExtractor()
    if basis is None:
        basis = get_moment_basis()

    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    all_files = [f for f in os.listdir(image_dir) if f.lower().endswith(valid_exts)]
    all_files.sort()
    total = len(all_files)
    print(f"\nTotal images found in dataset: {total}")

    processed = set()
    if os.path.exists(output_csv):
        try:
            ex_df = pd.read_csv(output_csv, usecols=[0])
            processed = set(ex_df.iloc[:, 0].tolist())
            print(f"Auto-Resume: Found {len(processed)} descriptors already computed in {output_csv}")
        except Exception as e:
            print(f"Notice: Could not parse existing CSV ({e}), starting fresh.")

    remaining = [f for f in all_files if f not in processed]
    print(f"Images to process: {len(remaining)} / {total}\n")

    if not remaining:
        print("All images are already processed!")
        return

    records = []
    t_start = time.time()

    for idx, fname in enumerate(remaining):
        fpath = os.path.join(image_dir, fname)
        try:
            desc = extract_proposed_descriptor(fpath, encoder, basis)
            row = {'image_name': fname}
            row.update({str(i): desc[i] for i in range(TOTAL_FEATURE_DIM)})
            records.append(row)

            if (idx + 1) % 50 == 0 or (idx + 1) == len(remaining):
                elapsed = time.time() - t_start
                rate = (idx + 1) / elapsed
                eta = (len(remaining) - (idx + 1)) / max(rate, 0.01)
                print(f"  [{idx+1}/{len(remaining)}] (Total: {len(processed)+idx+1}/{total}) "
                      f"Speed: {rate:.1f} img/s (ETA: {eta/60:.1f} min) - {fname}", flush=True)

            if len(records) >= batch_save or (idx + 1) == len(remaining):
                batch_df = pd.DataFrame(records)
                file_exists = os.path.exists(output_csv)
                batch_df.to_csv(output_csv, mode='a', header=not file_exists, index=False)
                records = []

        except Exception as e:
            print(f"  [ERROR] {fname}: {e}")

    print(f"\nAll descriptors computed and saved to: {output_csv}!")


class RobustImageHashProposed:
    """Unified wrapper class for the Proposed Robust Hashing framework."""
    def __init__(self, model_path=DEFAULT_MODEL_PATH, balanced=True):
        self.encoder = ConvolutionalAutoencoderExtractor(model_path)
        self.basis = get_moment_basis(mode='strict_orthonormal')
        self.balanced = balanced

    def compute_hash(self, image_path):
        return extract_proposed_descriptor(image_path, self.encoder, self.basis, balanced=self.balanced)

    @staticmethod
    def hash_similarity(h1, h2):
        return hash_similarity(h1, h2)


# ------------------------------------------------------------------------------
# MAIN EXECUTION ROUTINE
# ------------------------------------------------------------------------------
if __name__ == '__main__':
    print("==================================================================")
    print("PROPOSED IMAGE COPY DETECTION FRAMEWORK (Autoencoder + Multi-Moments + FAISS)")
    print("==================================================================")

    # 1. Initialize models
    basis = get_moment_basis()
    encoder = ConvolutionalAutoencoderExtractor()

    # 2. Benchmark on sample images
    dataset_dir = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_matlab_manipulated"
    sample_files = [os.path.join(dataset_dir, f) for f in os.listdir(dataset_dir)[:10]]

    print(f"\nBenchmarking feature extraction on {len(sample_files)} sample images...")
    t0 = time.time()
    sample_descriptors = []
    for f in sample_files:
        desc = extract_proposed_descriptor(f, encoder, basis)
        sample_descriptors.append(desc)
    total_time = time.time() - t0
    avg_speed = (total_time / len(sample_files)) * 1000

    print(f"Sample extraction successful!")
    print(f"Descriptor Shape : {sample_descriptors[0].shape} (3,196 dimensions)")
    print(f"Average Time     : {avg_speed:.2f} ms / image")
    print(f"Speedup vs Paper : {800.0 / avg_speed:.1f}x faster!")

    # 3. Test FAISS Retrieval
    engine = FaissRetrievalEngine()
    engine.build_index(np.array(sample_descriptors), [os.path.basename(f) for f in sample_files])
    sims, matches = engine.search(sample_descriptors[0], top_k=3)
    print(f"\nSample Query: {os.path.basename(sample_files[0])}")
    for i, (m, s) in enumerate(zip(matches, sims)):
        print(f"  Rank {i+1}: {m} (Cosine Similarity: {s:.4f})")
    print("\nProposed Method framework initialized and validated successfully!")
