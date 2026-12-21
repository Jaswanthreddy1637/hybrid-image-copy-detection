"""
Evaluate Proposed Method Detection Recall across 18 Advanced Attacks
Dataset: 25,422 images (1,338 originals + 24,084 attacked copies)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from collections import defaultdict

HASH_CSV = r"C:\Users\jaswa\Downloads\Honors\MyWork\advanced_attacks\proposed_advanced_hashes.csv"
OUT_JSON = r"C:\Users\jaswa\Downloads\Honors\MyWork\advanced_attacks\proposed_advanced_metrics.json"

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

def main():
    print("Loading Proposed Method hashes from CSV...")
    t0 = time.time()
    df = pd.read_csv(HASH_CSV)
    print(f"Loaded {len(df)} rows in {time.time()-t0:.2f}s")

    filenames = df.iloc[:, 0].tolist()
    feature_matrix = df.iloc[:, 1:].to_numpy(dtype=np.float32)

    # Normalize vectors for fast cosine similarity via dot product
    norms = np.linalg.norm(feature_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    norm_matrix = feature_matrix / norms

    file_to_idx = {name: idx for idx, name in enumerate(filenames)}

    # Group original vs query images
    orig_files = [f for f in filenames if f.endswith('_original.tif')]
    print(f"Found {len(orig_files)} original images.")

    threshold = 0.65 # Standard cosine similarity threshold
    results = {}
    for code in ADVANCED_ATTACKS:
        results[code] = {
            'name': ATTACK_NAMES[code],
            'total': 0,
            'tp': 0,
            'sims': []
        }

    total_queries = 0
    total_tp = 0

    print("Evaluating cosine similarities...")
    for f in filenames:
        if f.endswith('_original.tif'):
            continue

        atk = get_attack_code(f)
        if atk is None:
            continue

        base_id = f.split('_')[0]
        orig_name = f"{base_id}_original.tif"

        if orig_name not in file_to_idx:
            continue

        q_idx = file_to_idx[f]
        orig_idx = file_to_idx[orig_name]

        # Cosine similarity = dot product of normalized vectors
        sim = float(np.dot(norm_matrix[q_idx], norm_matrix[orig_idx]))

        results[atk]['total'] += 1
        results[atk]['sims'].append(sim)
        total_queries += 1

        if sim >= threshold:
            results[atk]['tp'] += 1
            total_tp += 1

    print("\n" + "=" * 90)
    print("      PROPOSED METHOD PERFORMANCE ON 18 ADVANCED ATTACKS (ALL 1,338 IMAGES)")
    print("=" * 90)
    print(f"{'Attack':<10} {'Attack Name':<33} {'Total':>6} {'Mean Sim':>10} {'Min Sim':>9} {'Recall':>12}")
    print("-" * 90)

    json_export = {}
    for code in ADVANCED_ATTACKS:
        res = results[code]
        tot = res['total']
        tp = res['tp']
        recall = (tp / tot * 100.0) if tot > 0 else 0.0
        mean_sim = np.mean(res['sims']) if res['sims'] else 0.0
        min_sim = np.min(res['sims']) if res['sims'] else 0.0

        print(f"{code:<10} {res['name'][:31]:<33} {tot:>6} {mean_sim:>10.4f} {min_sim:>9.4f} {recall:>11.2f}%")

        json_export[code] = {
            'name': res['name'],
            'total': tot,
            'tp': tp,
            'recall': recall,
            'mean_sim': float(mean_sim),
            'min_sim': float(min_sim),
            'max_sim': float(np.max(res['sims'])) if res['sims'] else 0.0
        }

    overall_recall = (total_tp / total_queries * 100.0) if total_queries > 0 else 0.0
    print("-" * 90)
    print(f"{'OVERALL':<10} {'18 Advanced Attacks Combined':<33} {total_queries:>6} {'-':>10} {'-':>9} {overall_recall:>11.2f}%")
    print("=" * 90)

    with open(OUT_JSON, 'w') as f:
        json.dump({
            'attacks': json_export,
            'summary': {
                'total_queries': total_queries,
                'total_detected': total_tp,
                'overall_recall': overall_recall,
                'threshold': threshold
            }
        }, f, indent=2)
    print(f"\nDetailed metrics saved to: {OUT_JSON}")

if __name__ == '__main__':
    main()
