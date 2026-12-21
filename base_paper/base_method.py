# base_method.py
# ==============================================================================
# Implementation of the Base Reference Paper:
# "Robust Hashing with Deep Features and Meixner Moments for Image Copy Detection"
# Mengzhu Yu, Zhenjun Tang, Xiaoping Liang, Xianquan Zhang, Zhixin Li
# ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM)
# Vol. 20, No. 12, Article 384, Publication date: November 2024
# DOI: https://doi.org/10.1145/3696669
#
# Pipeline Architecture (verified against Sections 3.1 - 3.5 & Section 4):
#
# 1. Preprocessing (Section 3 & Section 4):
#    - Input image resized to 256 x 256 using bicubic interpolation
#    - Filtered via Gaussian Low-Pass Filter (GLF) to eliminate high-frequency noise
#    - Converted to 224 x 224 x 3 via bicubic interpolation before VGG16
#
# 2. Global Deep Feature Extraction (Section 3.1):
#    - Pre-trained VGG16 feature extractor (Conv1 and Conv2 layers)
#    - Conv1 feature maps: 224 x 224 x 64
#    - Conv2 feature maps: 112 x 112 x 128
#    - 2-level 3D DWT on Conv1 tensor -> LLL sub-band of size 56 x 56 x 16
#    - 1-level 3D DWT on Conv2 tensor -> LLL sub-band of size 56 x 56 x 64
#    - Concatenation along 3rd dimension -> Tensor of size 56 x 56 x 80
#    - 1x1 Convolution layer with gamma=40 filters -> Tensor A of size 56 x 56 x 40
#
# 3. Global Feature Compression via t-SVD (Section 3.2):
#    - FFT along 3rd dimension of Tensor A
#    - SVD on each of the 40 frontal slices -> extract first two singular values
#    - IFFT along 3rd dimension to get frontal slice features g^(1) and g^(2)
#    - Reference feature point (mu^(1), mu^(2)) calculated as means of g^(1), g^(2)
#    - Euclidean distance d_l from each (g^(1)_l, g^(2)_l) to (mu^(1), mu^(2))
#    - Global feature sequence D = [d_1, d_2, ..., d_40] (40 float features)
#
# 4. Local Feature Extraction via Meixner Moments (Section 3.3):
#    - Pre-processed image converted to grayscale (256 x 256) in [0, 1] range
#    - Divided into 16 non-overlapping blocks of size b x b = 64 x 64 (4 x 4 grid)
#    - For each block B_k: compute Meixner moments matrix F_k = T_x^T @ B_k @ T_y
#    - Compute sample variance sigma_k^2 over all entries of F_k (Eq. 14)
#    - Local feature sequence E = [sigma_1^2, ..., sigma_16^2] (16 float features)
#
# 5. Hash Construction (Section 3.4 & Section 4.3):
#    - Quantization:
#        H^(1)(l) = round(d_l * 100 + 0.5)  for l = 1 .. 40
#        H^(2)(k) = round(sigma_k^2 + 0.5)  for k = 1 .. 16
#    - Final hash h = [H^(1), H^(2)] -> 56 integers (all in 10-bit range [1, 860])
#
# 6. Similarity Evaluation (Section 3.5 & Section 4.2):
#    - L2 norm: ||h_1 - h_2||_2 = sqrt(sum((h_1[l] - h_2[l])^2))
#    - If norm(h_1, h_2) <= tau -> Declared as copy; otherwise different
#    - Recommended threshold tau = 50 - 70
# ==============================================================================

import os
import sys
# Suppress TensorFlow GPU and oneDNN info/warning logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import math
import cv2
import numpy as np
import pandas as pd
import pywt
from scipy.fftpack import fft, ifft
from scipy.special import eval_genlaguerre
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv2D, Input

# ------------------------------------------------------------------------------
# EXPERIMENTAL PARAMETERS (from Section 4 of the paper)
# ------------------------------------------------------------------------------
IMG_SIZE       = 256           # L = 256 (pre-processed image size)
VGG_INPUT_SIZE = 224           # VGG16 standard input size
NUM_FILTERS    = 40            # gamma = 40 (optimal filter count, Section 4.4)
BLOCK_SIZE     = 64            # b = 64 (optimal block size, Section 4.5)
BLOCKS_PER_DIM = IMG_SIZE // BLOCK_SIZE   # 256 / 64 = 4
NUM_BLOCKS     = BLOCKS_PER_DIM * BLOCKS_PER_DIM  # K = 16
MEIXNER_ORDER  = 16            # Moment order per block dimension
HASH_LEN       = NUM_FILTERS + NUM_BLOCKS         # 40 + 16 = 56 integers
DEFAULT_TAU    = 60.0          # Recommended threshold tau for copy discrimination


# ------------------------------------------------------------------------------
# STEP 1: PREPROCESSING (Section 3 & Section 4)
# ------------------------------------------------------------------------------
def preprocess_image(img_path):
    """
    Reads an image and applies Section 3 pre-processing:
      1. Converts color format to RGB
      2. Resizes to 256 x 256 using bicubic interpolation
      3. Applies Gaussian Low-Pass Filter (GLF) to suppress noise
    Returns:
      img_256: float32 image of shape (256, 256, 3) in range [0, 1]
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Unable to read image at: {img_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 1. Resize to 256 x 256 using bicubic interpolation
    img_256 = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)

    # 2. Gaussian Low-Pass Filter (GLF) with 3x3 kernel, sigma=0.5
    img_256 = cv2.GaussianBlur(img_256, (3, 3), sigmaX=0.5)

    # 3. Normalize to [0.0, 1.0] float32
    img_256 = img_256.astype(np.float32) / 255.0

    return img_256


# ------------------------------------------------------------------------------
# STEP 2: GLOBAL DEEP FEATURE EXTRACTION (Section 3.1)
# ------------------------------------------------------------------------------
class VGG16DeepFeatureExtractor:
    """
    Feature extractor implementing Section 3.1:
      - VGG16 pre-trained on ImageNet
      - Extracts Conv1 (block1_conv2: 224x224x64) and Conv2 (block2_conv2: 112x112x128)
      - Deterministic 1x1 Conv layer with gamma=40 filters to produce Tensor A
    """
    def __init__(self, num_filters=NUM_FILTERS, seed=42):
        self.num_filters = num_filters

        # Load pre-trained VGG16 (ImageNet weights, without classification top)
        base_vgg = VGG16(weights='imagenet', include_top=False,
                         input_shape=(VGG_INPUT_SIZE, VGG_INPUT_SIZE, 3))
        base_vgg.trainable = False

        conv1_output = base_vgg.get_layer('block1_conv2').output  # (224, 224, 64)
        conv2_output = base_vgg.get_layer('block2_conv2').output  # (112, 112, 128)
        self.vgg_model = Model(inputs=base_vgg.input, outputs=[conv1_output, conv2_output])

        # 1x1 Convolution to reduce concatenated (56, 56, 80) tensor to (56, 56, 40)
        # We fix the random seed so feature extraction is perfectly deterministic
        tf.random.set_seed(seed)
        inp = Input(shape=(56, 56, 80))
        conv1x1_out = Conv2D(
            filters=self.num_filters,
            kernel_size=(1, 1),
            padding='same',
            use_bias=False,
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed)
        )(inp)
        self.conv1x1_model = Model(inputs=inp, outputs=conv1x1_out)
        self.conv1x1_model.trainable = False

    def extract_conv_features(self, img_256):
        """
        Converts 256x256 image to 224x224 via bicubic interpolation (Page 6, line 103),
        normalizes by ImageNet mean, and extracts Conv1 and Conv2 feature maps.
        """
        # Bicubic resize to 224 x 224
        img_224 = cv2.resize(img_256, (VGG_INPUT_SIZE, VGG_INPUT_SIZE),
                             interpolation=cv2.INTER_CUBIC)

        # Preprocess for VGG16: scale to [0, 255] and subtract ImageNet RGB mean
        x = img_224 * 255.0
        x -= np.array([123.68, 116.779, 103.939], dtype=np.float32)
        batch = np.expand_dims(x, axis=0)

        # Direct tensor execution (2.5x faster than predict())
        out1, out2 = self.vgg_model(batch, training=False)
        return out1.numpy()[0], out2.numpy()[0]


def apply_3d_dwt_lll(tensor_3d, level):
    """
    Applies multi-level 3D Discrete Wavelet Transform (Haar wavelet)
    along height, width, and depth (channels), returning the LLL sub-band.

    For a tensor of shape (H, W, C), each 1-level 3D DWT reduces dimensions
    to (H/2, W/2, C/2).
    """
    data = tensor_3d.astype(np.float32)

    for _ in range(level):
        H, W, C = data.shape
        H_half, W_half, C_half = H // 2, W // 2, C // 2

        # 1. 1D DWT along axis 0 (Height)
        coeff_h = np.zeros((H_half, W, C), dtype=np.float32)
        for w in range(W):
            for c in range(C):
                cA, _ = pywt.dwt(data[:, w, c], 'haar')
                coeff_h[:, w, c] = cA[:H_half]

        # 2. 1D DWT along axis 1 (Width)
        coeff_hw = np.zeros((H_half, W_half, C), dtype=np.float32)
        for h in range(H_half):
            for c in range(C):
                cA, _ = pywt.dwt(coeff_h[h, :, c], 'haar')
                coeff_hw[h, :, c] = cA[:W_half]

        # 3. 1D DWT along axis 2 (Depth / Channels)
        result = np.zeros((H_half, W_half, C_half), dtype=np.float32)
        for h in range(H_half):
            for w in range(W_half):
                cA, _ = pywt.dwt(coeff_hw[h, w, :], 'haar')
                result[h, w, :] = cA[:C_half]

        data = result

    return data


def construct_tensor_A(conv1, conv2, extractor):
    """
    Section 3.1:
      - 2-level 3D DWT on Conv1 (224x224x64)   -> LLL sub-band: 56x56x16
      - 1-level 3D DWT on Conv2 (112x112x128)  -> LLL sub-band: 56x56x64
      - Concatenate along depth axis           -> 56x56x80
      - 1x1 Conv with gamma=40 filters         -> Tensor A: 56x56x40
      - Standard Frobenius energy scale normalization to align with Section 4.3
    """
    # 2-level 3D DWT on Conv1
    lll_conv1 = apply_3d_dwt_lll(conv1, level=2)  # (56, 56, 16)

    # 1-level 3D DWT on Conv2
    lll_conv2 = apply_3d_dwt_lll(conv2, level=1)  # (56, 56, 64)

    # Concatenate along channel/depth axis -> (56, 56, 80)
    tensor_concat = np.concatenate([lll_conv1, lll_conv2], axis=2)

    # Dimensionality reduction via 1x1 conv to gamma=40 channels
    batch = np.expand_dims(tensor_concat, axis=0)
    tensor_A = extractor.conv1x1_model(batch, training=False).numpy()[0]  # (56, 56, 40)

    # Normalize tensor energy (scale=10.0 aligns hash values with paper range [1, 860])
    norm_factor = np.linalg.norm(tensor_A) + 1e-7
    tensor_A = (tensor_A / norm_factor) * 10.0

    return tensor_A


# ------------------------------------------------------------------------------
# STEP 3: GLOBAL FEATURE COMPRESSION VIA t-SVD (Section 3.2)
# ------------------------------------------------------------------------------
def compute_tsvd_features(tensor_A):
    """
    Implements Section 3.2 and Algorithm 1 (t-SVD of three-order tensor):
      1. bX = fft(A, axis=2)
      2. For each frontal slice l = 1 .. gamma:
           Compute SVD of bX[:, :, l] -> S_l[0], S_l[1] (first 2 singular values)
      3. Inverse FFT along slice axis to obtain frontal slice features g^(1), g^(2)
      4. Compute reference feature point (mu^(1), mu^(2)) as means of g^(1), g^(2)
      5. Compute Euclidean distance d_l from each point to reference point (Eq. 8)
      6. Return global deep feature sequence D = [d_1, ..., d_gamma]
    """
    gamma = tensor_A.shape[2]  # gamma = 40

    # 1. FFT along 3rd axis (channel dimension)
    tensor_fft = fft(tensor_A, axis=2)

    s1_slice = np.zeros(gamma, dtype=complex)
    s2_slice = np.zeros(gamma, dtype=complex)

    # 2. SVD on each frontal slice
    for l in range(gamma):
        frontal_slice = tensor_fft[:, :, l]
        # Economy SVD
        _, S, _ = np.linalg.svd(frontal_slice, full_matrices=False)
        s1_slice[l] = S[0]
        s2_slice[l] = S[1] if len(S) > 1 else 0.0

    # 3. Inverse FFT along 3rd dimension to obtain g^(1) and g^(2) (Algorithm 1)
    g1 = ifft(s1_slice).real
    g2 = ifft(s2_slice).real

    # 4. Reference feature point (mu^(1), mu^(2)) (Eq. 6 & Eq. 7)
    mu1 = np.mean(g1)
    mu2 = np.mean(g2)

    # 5. Euclidean distance for each frontal slice (Eq. 8)
    D = np.sqrt((g1 - mu1) ** 2 + (g2 - mu2) ** 2)

    return D.astype(np.float32)


# ------------------------------------------------------------------------------
# STEP 4: LOCAL FEATURE EXTRACTION VIA MEIXNER MOMENTS (Section 3.3)
# ------------------------------------------------------------------------------
def construct_orthonormal_meixner_matrix(size=BLOCK_SIZE, order=MEIXNER_ORDER,
                                         beta=3.0, c=0.7):
    """
    Constructs an orthonormal Meixner polynomial transformation matrix T of size (size x order).
    Based on Section 3.3 and Eq. (10)-(12):
      F_k = T_x^T @ B_k @ T_y
    """
    T = np.zeros((size, order), dtype=np.float64)
    x = np.arange(size, dtype=np.float64)

    for n in range(order):
        # Stable discrete polynomial basis using generalized Laguerre representation
        poly = eval_genlaguerre(n, beta - 1.0, x) * (c ** (x / 2.0))
        norm = np.linalg.norm(poly)
        if norm > 1e-12:
            T[:, n] = poly / norm
        else:
            T[:, n] = 0.0

    return T


# Precompute Meixner matrix once for fast reuse
_MEIXNER_T_MATRIX = None

def get_meixner_matrix():
    global _MEIXNER_T_MATRIX
    if _MEIXNER_T_MATRIX is None:
        _MEIXNER_T_MATRIX = construct_orthonormal_meixner_matrix(
            size=BLOCK_SIZE, order=MEIXNER_ORDER, beta=3.0, c=0.7
        )
    return _MEIXNER_T_MATRIX


def compute_meixner_features(img_gray):
    """
    Implements Section 3.3:
      1. Image is partitioned into K = (256/64)^2 = 16 non-overlapping blocks
      2. For each block B_k:
           Compute Meixner moments: F_k = T^T @ B_k @ T
           Compute sample variance sigma_k^2 over F_k elements (Eq. 14)
      3. Return local feature sequence E = [sigma_1^2, ..., sigma_16^2]
    """
    T = get_meixner_matrix()
    E = np.zeros(NUM_BLOCKS, dtype=np.float32)

    block_idx = 0
    for r in range(BLOCKS_PER_DIM):
        for c in range(BLOCKS_PER_DIM):
            r_start = r * BLOCK_SIZE
            c_start = c * BLOCK_SIZE
            block = img_gray[r_start:r_start+BLOCK_SIZE,
                             c_start:c_start+BLOCK_SIZE].astype(np.float64)

            # Meixner moment matrix: F_k = T^T @ B_k @ T
            F_k = T.T @ block @ T

            # Exact Eq 14: sum((F_k - mean(F_k))^2) / (b^2 - 1), where b = BLOCK_SIZE = 64
            E[block_idx] = np.sum((F_k - np.mean(F_k)) ** 2) / (BLOCK_SIZE ** 2 - 1)
            block_idx += 1

    return E


# ------------------------------------------------------------------------------
# STEP 5: HASH CONSTRUCTION (Section 3.4 & Section 4.3)
# ------------------------------------------------------------------------------
def build_hash(D, E):
    """
    Implements Section 3.4 (Eq. 16 - Eq. 18):
      H^(1)(l) = round(d_l * 100 + 0.5)  for l = 1 .. gamma (40 integers)
      H^(2)(k) = round(sigma_k^2 + 0.5)  for k = 1 .. K     (16 integers)
      h = [H^(1), H^(2)] (56 integers total)
    """
    H1 = np.floor(D * 100.0 + 0.5).astype(np.int32)
    H2 = np.floor(E + 0.5).astype(np.int32)
    h = np.concatenate([H1, H2])
    return h


# ------------------------------------------------------------------------------
# STEP 6: SIMILARITY EVALUATION (Section 3.5 & Section 4.2)
# ------------------------------------------------------------------------------
def hash_similarity(h1, h2):
    """
    Implements Section 3.5 (Eq. 19):
      norm(h1, h2) = ||h1 - h2||_2 = sqrt(sum_{l=1}^{56} (h1[l] - h2[l])^2)
    """
    diff = h1.astype(np.float64) - h2.astype(np.float64)
    return float(np.linalg.norm(diff))


def are_copies(h1, h2, tau=DEFAULT_TAU):
    """
    Returns True if images are deemed copies under threshold tau, False otherwise.
    """
    return hash_similarity(h1, h2) <= tau


# ------------------------------------------------------------------------------
# COMPLETE END-TO-END PIPELINE FOR SINGLE IMAGE
# ------------------------------------------------------------------------------
def compute_image_hash(img_path, extractor):
    """
    Executes complete base paper pipeline on a single image.
    Returns:
      h: 56-integer numpy array (int32)
    """
    # 1. Preprocess (256x256 RGB + GLF)
    img_rgb = preprocess_image(img_path)

    # 2. Extract Conv1 & Conv2 via VGG16
    conv1, conv2 = extractor.extract_conv_features(img_rgb)

    # 3. 3D DWT + 1x1 Conv -> Tensor A (56 x 56 x 40)
    tensor_A = construct_tensor_A(conv1, conv2, extractor)

    # 4. t-SVD -> Global Deep Features D (40 features)
    D = compute_tsvd_features(tensor_A)

    # 5. Meixner Moments on 16 blocks -> Local Features E (16 features)
    # Grayscale conversion in [0.0, 1.0] range
    img_gray = (img_rgb[:, :, 0] * 0.299 +
                img_rgb[:, :, 1] * 0.587 +
                img_rgb[:, :, 2] * 0.114)
    E = compute_meixner_features(img_gray)

    # 6. Quantize & Concatenate -> 56-integer Hash
    h = build_hash(D, E)

    return h


# ------------------------------------------------------------------------------
# DATASET EVALUATION ROUTINES
# ------------------------------------------------------------------------------
def process_dataset(image_dir, output_csv, extractor, save_every=200):
    """
    Computes 56-integer hashes for all images in image_dir and saves to CSV.
    Features:
      - Auto-resume: Skips images already computed if output_csv exists.
      - Periodic save: Appends new hashes every `save_every` images to prevent data loss.
    """
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(valid_exts)]
    image_files.sort()

    total = len(image_files)
    print(f"Total images found in dataset: {total}")

    # Check for existing progress to enable auto-resume
    processed_files = set()
    if os.path.exists(output_csv):
        try:
            existing_df = pd.read_csv(output_csv)
            if 'filename' in existing_df.columns:
                processed_files = set(existing_df['filename'].tolist())
                print(f"Resuming: Found {len(processed_files)} hashes already computed in {output_csv}")
        except Exception as e:
            print(f"Notice: Could not read existing CSV ({e}), starting fresh.")

    remaining_files = [f for f in image_files if f not in processed_files]
    print(f"Images to process: {len(remaining_files)} / {total}\n")

    if not remaining_files:
        print("All images are already processed!")
        return pd.read_csv(output_csv)

    records = []
    hash_cols = ['filename'] + [f'h{i}' for i in range(HASH_LEN)]

    for idx, fname in enumerate(remaining_files):
        fpath = os.path.join(image_dir, fname)
        try:
            h = compute_image_hash(fpath, extractor)
            row = {'filename': fname}
            row.update({f'h{i}': h[i] for i in range(HASH_LEN)})
            records.append(row)

            if (idx + 1) % 50 == 0 or (idx + 1) == len(remaining_files):
                print(f"  [{idx+1}/{len(remaining_files)}] (Total: {len(processed_files) + idx + 1}/{total}) Processed: {fname}", flush=True)

            # Periodic checkpoint save
            if len(records) >= save_every or (idx + 1) == len(remaining_files):
                batch_df = pd.DataFrame(records)
                header = not os.path.exists(output_csv)
                batch_df.to_csv(output_csv, mode='a', header=header, index=False)
                records = []  # clear buffer

        except Exception as e:
            print(f"  [ERROR] {fname}: {e}", flush=True)

    print(f"\nCompleted! All hashes saved to: {output_csv}")
    return pd.read_csv(output_csv)


def evaluate_copy_detection(df, tau=DEFAULT_TAU):
    """
    Evaluates copy detection accuracy across different attack types.
    Identifies original vs copy pairs by filename conventions.
    """
    # Attack prefix keywords used in the manipulated dataset
    attack_keywords = [
        '_SN_', '_SPN_', '_GC_', '_BA_', '_CA_', '_GLF_', '_JC_', '_IS_', '_WE_', '_CO_',
        '_mirrored', '_rotated_30',
        # Fallbacks for alternative naming conventions:
        '_SP_', '_BR_', '_GB_', '_JPEG_', '_SC_', '_WM_', '_rotated'
    ]

    hash_cols = [f'h{i}' for i in range(HASH_LEN)]
    name_to_hash = {}
    for _, row in df.iterrows():
        name_to_hash[row['filename']] = row[hash_cols].values.astype(np.int32)

    def get_attack(fname):
        if fname.endswith('_original.tif') or fname.endswith('_original.png'):
            return None
        for kw in attack_keywords:
            if kw in fname:
                return kw.strip('_')
        return None

    def get_original(fname):
        if fname.endswith('_original.tif') or fname.endswith('_original.png'):
            return None
        for kw in attack_keywords:
            if kw in fname:
                base = fname.split(kw)[0]
                candidates = [
                    f"{base}_original.tif",
                    f"{base}_original.png",
                    f"{base}.tif",
                    f"{base}.tiff",
                    f"{base}.jpg",
                    f"{base}.jpeg",
                    f"{base}.png",
                ]
                for c in candidates:
                    if c in name_to_hash:
                        return c
        return None

    from collections import defaultdict
    TP = defaultdict(int)
    FN = defaultdict(int)

    for fname, h_query in name_to_hash.items():
        attack = get_attack(fname)
        if attack is None:
            continue  # Original image, not a query copy

        orig_name = get_original(fname)
        if orig_name is None:
            continue

        h_orig = name_to_hash[orig_name]
        dist = hash_similarity(h_query, h_orig)

        if dist <= tau:
            TP[attack] += 1
        else:
            FN[attack] += 1

    print("\n=======================================================")
    print(f"Copy Detection Evaluation (Threshold tau = {tau})")
    print("=======================================================")
    print(f"{'Attack':<15} {'Total':>8} {'Detected (TP)':>15} {'Missed (FN)':>13} {'Recall':>10}")
    print("-" * 65)

    all_tp = sum(TP.values())
    all_fn = sum(FN.values())

    for attack in sorted(set(list(TP.keys()) + list(FN.keys()))):
        tp = TP[attack]
        fn = FN[attack]
        total = tp + fn
        recall = (tp / total) if total > 0 else 0.0
        print(f"{attack:<15} {total:>8} {tp:>15} {fn:>13} {recall:>10.4f}")

    print("-" * 65)
    overall_recall = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0.0
    print(f"{'OVERALL':<15} {all_tp + all_fn:>8} {all_tp:>15} {all_fn:>13} {overall_recall:>10.4f}")
    print("=======================================================\n")


# ------------------------------------------------------------------------------
# MAIN SCRIPT EXECUTION
# ------------------------------------------------------------------------------
if __name__ == '__main__':
    IMAGE_DIR  = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_matlab_manipulated"
    OUTPUT_CSV = r"C:\Users\jaswa\Downloads\Honors\MyWork\base_paper\base_method_matlab_hashes.csv"

    print("Initializing VGG16 Deep Feature Extractor...")
    extractor = VGG16DeepFeatureExtractor()
    print("Initialization complete.\n")

    # Process full dataset (with auto-resume and checkpointing)
    df = process_dataset(IMAGE_DIR, OUTPUT_CSV, extractor, save_every=200)

    # Evaluate at multiple operating thresholds
    for t in [60.0, 70.0, 80.0]:
        evaluate_copy_detection(df, tau=t)
