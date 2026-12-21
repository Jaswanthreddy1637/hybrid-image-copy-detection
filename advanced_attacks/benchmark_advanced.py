"""
Benchmark Evaluation of Base Paper vs. Proposed Method on Advanced Attack Dataset
Evaluates robustness across 18 severe attacks on 1,338 UCID images (25,422 total images).
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from collections import defaultdict

# Add parent directories to access base and proposed methods
BASE_DIR = r"C:\Users\jaswa\Downloads\Honors\MyWork"
sys.path.append(os.path.join(BASE_DIR, "base_paper"))
sys.path.append(os.path.join(BASE_DIR, "proposed_method"))

import base_method
import proposed_method

ADVANCED_ATTACKS = [
    'HF', 'VF', 'ROT15', 'ROT30', 'ROT45', 'ROT90',
    'CROP20', 'CROP35', 'CROP50', 'TEXT', 'BANNER',
    'MOS5', 'MOS15', 'PERSPECTIVE', 'SHEAR',
    'COLOR', 'SEPIA', 'MBLUR'
]

ATTACK_NAMES = {
    'HF': 'Horizontal Flip (Mirroring)',
    'VF': 'Vertical Flip',
    'ROT15': 'Rotation 15 deg',
    'ROT30': 'Rotation 30 deg',
    'ROT45': 'Rotation 45 deg',
    'ROT90': 'Rotation 90 deg',
    'CROP20': 'Crop 20% & Zoom',
    'CROP35': 'Crop 35% & Zoom',
    'CROP50': 'Heavy Crop 50% & Zoom',
    'TEXT': 'Diagonal Copyright Text Overlay',
    'BANNER': 'News / Watermark Banner Overlay',
    'MOS5': '5x5 Mosaic (Pixelation)',
    'MOS15': '15x15 Heavy Mosaic / Blur',
    'PERSPECTIVE': 'Angled 3D Perspective Warp',
    'SHEAR': 'Affine Shearing Skew',
    'COLOR': 'Color Jitter (Hue+Sat Boost)',
    'SEPIA': 'Vintage Sepia Tone Filter',
    'MBLUR': 'Directional Motion Blur (15px)'
}

def get_attack_code(fname):
    for code in ADVANCED_ATTACKS:
        if f'_{code}_' in fname:
            return code
    return None

def run_advanced_benchmark():
    dataset_dir = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_advanced_manipulated"
    out_dir = r"C:\Users\jaswa\Downloads\Honors\MyWork\advanced_attacks"
    os.makedirs(out_dir, exist_ok=True)

    all_files = sorted(os.listdir(dataset_dir), key=lambda x: (int(x.split('_')[0]), x))
    print(f"Total images in advanced dataset: {len(all_files)}")

    # Initialize models
    print("Loading Base Extractor (VGG16)...")
    base_extractor = base_method.VGG16DeepFeatureExtractor()
    print("Loading Proposed Extractor (Conv-Autoencoder + Multi-Moments)...")
    prop_extractor = proposed_method.RobustImageHashProposed()

    base_hashes = {}
    prop_hashes = {}

    print(f"\n--- Starting Feature Extraction ({len(all_files)} images) ---")
    start_time = time.time()

    # Pre-batch or extract sequentially
    for idx, fname in enumerate(all_files):
        fpath = os.path.join(dataset_dir, fname)
        try:
            # Base Hash (56-dim int)
            h_base = base_method.compute_image_hash(fpath, base_extractor)
            base_hashes[fname] = h_base

            # Proposed Hash (3196-dim float)
            h_prop = prop_extractor.compute_hash(fpath)
            prop_hashes[fname] = h_prop

            if (idx + 1) % 500 == 0 or (idx + 1) == len(all_files):
                el = time.time() - start_time
                rate = (idx + 1) / el
                remain = (len(all_files) - (idx + 1)) / rate
                print(f"  [{idx+1}/{len(all_files)}] Processed | Speed: {rate:.1f} img/s | Est. remaining: {remain/60:.1f} mins", flush=True)
        except Exception as e:
            print(f"  [ERROR] {fname}: {e}")

    # Save hashes to CSV
    print("\nSaving hashes to CSV...")
    df_base = pd.DataFrame.from_dict(base_hashes, orient='index')
    df_base.index.name = 'filename'
    df_base.to_csv(os.path.join(out_dir, "base_advanced_hashes.csv"))

    df_prop = pd.DataFrame.from_dict(prop_hashes, orient='index')
    df_prop.index.name = 'filename'
    df_prop.to_csv(os.path.join(out_dir, "proposed_advanced_hashes.csv"))

    # Compute Comparative Metrics
    print("\nCalculating Detection Metrics across 18 Advanced Attacks...")
    results = {}
    base_tau = 60.0
    prop_tau = 0.65

    for code in ADVANCED_ATTACKS:
        results[code] = {
            'name': ATTACK_NAMES[code],
            'total': 0,
            'base_tp': 0,
            'prop_tp': 0,
            'base_dists': [],
            'prop_sims': []
        }

    for fname in all_files:
        if fname.endswith('_original.tif'):
            continue

        atk = get_attack_code(fname)
        if atk is None:
            continue

        base_id = fname.split('_')[0]
        orig_fname = f"{base_id}_original.tif"

        if orig_fname not in base_hashes or orig_fname not in prop_hashes:
            continue

        # Base Distance (L2)
        d_base = base_method.hash_similarity(base_hashes[fname], base_hashes[orig_fname])
        # Proposed Similarity (Cosine)
        sim_prop = prop_extractor.hash_similarity(prop_hashes[fname], prop_hashes[orig_fname])

        results[atk]['total'] += 1
        results[atk]['base_dists'].append(d_base)
        results[atk]['prop_sims'].append(sim_prop)

        if d_base <= base_tau:
            results[atk]['base_tp'] += 1
        if sim_prop >= prop_tau:
            results[atk]['prop_tp'] += 1

    # Print summary table
    print("\n" + "=" * 90)
    print("       ADVANCED ATTACK BENCHMARK: BASE PAPER vs. OUR PROPOSED METHOD")
    print("=" * 90)
    header = f"{'Attack':<10} {'Name':<32} {'Total':>6} {'Base Recall':>14} {'Prop Recall':>14} {'Difference':>10}"
    print(header)
    print("-" * 90)

    total_all = 0
    base_all_tp = 0
    prop_all_tp = 0

    json_export = {}

    for code in ADVANCED_ATTACKS:
        res = results[code]
        tot = res['total']
        total_all += tot
        base_all_tp += res['base_tp']
        prop_all_tp += res['prop_tp']

        b_rec = (res['base_tp'] / tot * 100.0) if tot > 0 else 0.0
        p_rec = (res['prop_tp'] / tot * 100.0) if tot > 0 else 0.0
        diff = p_rec - b_rec
        sign = "+" if diff > 0 else ""

        print(f"{code:<10} {res['name'][:30]:<32} {tot:>6} {b_rec:>13.2f}% {p_rec:>13.2f}% {sign:>7}{diff:.2f}%")

        json_export[code] = {
            'name': res['name'],
            'total': tot,
            'base_tp': res['base_tp'],
            'base_recall': b_rec,
            'base_mean_dist': float(np.mean(res['base_dists'])) if res['base_dists'] else 0.0,
            'prop_tp': res['prop_tp'],
            'prop_recall': p_rec,
            'prop_mean_sim': float(np.mean(res['prop_sims'])) if res['prop_sims'] else 0.0,
            'diff': diff
        }

    overall_b_rec = (base_all_tp / total_all * 100.0) if total_all > 0 else 0.0
    overall_p_rec = (prop_all_tp / total_all * 100.0) if total_all > 0 else 0.0
    overall_diff = overall_p_rec - overall_b_rec
    overall_sign = "+" if overall_diff > 0 else ""

    print("-" * 90)
    print(f"{'OVERALL':<10} {'18 Severe Attacks':<32} {total_all:>6} {overall_b_rec:>13.2f}% {overall_p_rec:>13.2f}% {overall_sign:>7}{overall_diff:.2f}%")
    print("=" * 90)

    # Save to JSON
    with open(os.path.join(out_dir, "advanced_benchmark_metrics.json"), "w") as f:
        json.dump({
            'attacks': json_export,
            'summary': {
                'total_queries': total_all,
                'base_recall': overall_b_rec,
                'prop_recall': overall_p_rec,
                'diff': overall_diff
            }
        }, f, indent=2)

    print(f"\nMetrics saved to: {os.path.join(out_dir, 'advanced_benchmark_metrics.json')}")

if __name__ == '__main__':
    run_advanced_benchmark()
