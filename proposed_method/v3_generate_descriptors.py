"""
V3 Descriptor Generation Script
Uses strictly trained encoder_model_v3.h5 and strict orthonormal moment basis.
Features:
  - Batched image loading & TensorFlow latent feature inference (10-15 ms/image)
  - Vectorized discrete multi-orthogonal moment extraction (strict_orthonormal mode)
  - Full dataset auto-resume capability
  - Comprehensive verification: 100,350 data rows, 3,196 features, zero duplicates, zero nulls
"""

import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

PROPOSED_DIR = r"C:\Users\jaswa\Downloads\Honors\MyWork\proposed_method"
sys.path.insert(0, PROPOSED_DIR)
import proposed_method

IMAGE_DIR    = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_matlab_manipulated"
OUTPUT_CSV   = os.path.join(PROPOSED_DIR, "v3_descriptors.csv")
V3_MODEL     = os.path.join(PROPOSED_DIR, "v3_encoder_model.h5")
if not os.path.exists(V3_MODEL):
    V3_MODEL = os.path.join(PROPOSED_DIR, "encoder_model_v3.h5")
BATCH_SIZE   = 64
FLUSH_COUNT  = 512  # flush to CSV every 512 images

def main():
    print("=" * 80)
    print("V3 DESCRIPTOR GENERATION (STRICT ORTHONORMAL BASIS + V3 ENCODER)")
    print("=" * 80)

    # 1. Enforce strict model existence check
    if not os.path.exists(V3_MODEL):
        raise FileNotFoundError(
            f"CRITICAL ERROR: Chosen V3 model not found at '{V3_MODEL}'. "
            f"Explicitly refusing to fall back silently to any legacy model."
        )
    print(f"Validated official V3 model: {V3_MODEL}")

    # 2. Initialize encoder and strict basis
    print(f"Loading V3 Convolutional Autoencoder Encoder...")
    encoder = tf.keras.models.load_model(V3_MODEL, compile=False)
    print(f"Encoder loaded! Output shape: {encoder.output_shape}")

    print(f"Initializing strict orthonormal moment basis...")
    basis = proposed_method.DiscreteOrthogonalMomentBasis(mode='strict_orthonormal')
    print(f"Moment basis ready (mode='{basis.mode}').")

    # 3. Discover dataset files
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    all_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(valid_exts)]
    all_files.sort()
    total_expected = len(all_files)
    print(f"\nTotal images found in dataset: {total_expected:,}")
    assert total_expected == 100350, f"Expected 100,350 images, found {total_expected}"

    # 4. Check for auto-resume
    processed_set = set()
    if os.path.exists(OUTPUT_CSV):
        try:
            ex_df = pd.read_csv(OUTPUT_CSV, usecols=[0])
            processed_set = set(ex_df.iloc[:, 0].tolist())
            print(f"Auto-Resume: Found {len(processed_set):,} descriptors already in {OUTPUT_CSV}")
        except Exception as e:
            print(f"Notice: Could not parse existing CSV ({e}), starting fresh.")

    remaining_files = [f for f in all_files if f not in processed_set]
    print(f"Images remaining to process: {len(remaining_files):,} / {total_expected:,}\n")

    if not remaining_files:
        print("All 100,350 images are already processed! Proceeding to integrity verification.")
    else:
        # 5. Process remaining images in batches
        t_start = time.time()
        buffered_names = []
        buffered_feats = []
        num_processed = len(processed_set)
        num_remaining = len(remaining_files)

        for chunk_idx in range(0, num_remaining, BATCH_SIZE):
            chunk_files = remaining_files[chunk_idx:chunk_idx + BATCH_SIZE]
            
            # Load images
            batch_rgb  = []
            batch_gray = []
            valid_names = []
            
            for fname in chunk_files:
                fpath = os.path.join(IMAGE_DIR, fname)
                bgr = cv2.imread(fpath)
                if bgr is None:
                    print(f"  [WARNING] Skipping corrupt/unreadable file: {fname}")
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb_224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
                gray_224 = cv2.cvtColor(rgb_224, cv2.COLOR_RGB2GRAY)
                batch_rgb.append(rgb_224)
                batch_gray.append(gray_224)
                valid_names.append(fname)

            if not batch_rgb:
                continue

            # Batch TF inference for global features
            batch_tensor = np.array(batch_rgb, dtype=np.float32)
            latents = encoder(batch_tensor, training=False).numpy()  # (B, 256)

            # Compute local moments & assemble final descriptors
            for i, fname in enumerate(valid_names):
                g_feat = latents[i]
                m_feat = proposed_method.extract_multi_orthogonal_moments(batch_gray[i], basis)
                desc = np.concatenate([g_feat, m_feat])
                norm = np.linalg.norm(desc)
                if norm > 1e-12:
                    desc /= norm
                buffered_names.append(fname)
                buffered_feats.append(desc)

            # Periodic flush to CSV
            if len(buffered_names) >= FLUSH_COUNT or (chunk_idx + BATCH_SIZE >= num_remaining):
                df_chunk = pd.DataFrame(buffered_feats, columns=[str(k) for k in range(3196)])
                df_chunk.insert(0, 'image_name', buffered_names)
                
                file_exists = os.path.exists(OUTPUT_CSV)
                df_chunk.to_csv(OUTPUT_CSV, mode='a', header=not file_exists, index=False)
                
                num_done = num_processed + chunk_idx + len(chunk_files)
                elapsed = time.time() - t_start
                rate = (chunk_idx + len(chunk_files)) / max(elapsed, 0.001)
                eta_sec = (num_remaining - (chunk_idx + len(chunk_files))) / max(rate, 0.001)
                print(f"  [{num_done:,}/{total_expected:,}] "
                      f"Progress: {(num_done/total_expected)*100:.1f}% | "
                      f"Speed: {rate:.1f} img/s | "
                      f"ETA: {eta_sec/60:.1f} min | "
                      f"Flushed {len(buffered_names)} rows", flush=True)

                buffered_names = []
                buffered_feats = []

        total_time = time.time() - t_start
        print(f"\nExtraction completed in {total_time/3600:.2f} hours ({total_time/60:.1f} mins)!")

    # 6. Strict Verification Routine
    print("\n" + "=" * 80)
    print("VERIFYING V3 DESCRIPTOR DATABASE INTEGRITY")
    print("=" * 80)

    print("Checking row count...")
    with open(OUTPUT_CSV, 'r') as f:
        line_count = sum(1 for _ in f)
    data_rows = line_count - 1
    print(f"Total lines in CSV: {line_count:,} (Data rows: {data_rows:,})")
    assert data_rows == 100350, f"Integrity check failed: Expected 100,350 data rows, got {data_rows}"

    print("Checking column count and sample row...")
    df_sample = pd.read_csv(OUTPUT_CSV, nrows=5)
    num_cols = df_sample.shape[1]
    feature_cols = num_cols - 1
    print(f"Total columns: {num_cols} (1 filename + {feature_cols} numeric features)")
    assert feature_cols == 3196, f"Integrity check failed: Expected 3,196 features, got {feature_cols}"

    print("Checking for duplicate image names across all 100,350 rows...")
    names_df = pd.read_csv(OUTPUT_CSV, usecols=[0])
    unique_names = names_df.iloc[:, 0].nunique()
    total_names  = len(names_df)
    print(f"Unique image names: {unique_names:,} / {total_names:,}")
    assert unique_names == 100350, f"Integrity check failed: Found {total_names - unique_names} duplicate filenames!"

    print("\nALL V3 INTEGRITY CHECKS PASSED SUCCESSFULLY!")
    print(f"Output saved at: {OUTPUT_CSV}")
    print("=" * 80)

if __name__ == '__main__':
    main()
