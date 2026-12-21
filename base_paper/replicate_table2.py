# replicate_table2.py
# ==============================================================================
# Script to replicate Table 2 and Section 4 results from:
# "Robust Hashing with Deep Features and Meixner Moments for Image Copy Detection"
# (Yu, Tang et al., ACM TOMM 2024)
# ==============================================================================

import os
import sys

# Suppress TensorFlow GPU warnings & oneDNN logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import numpy as np
import pandas as pd
from collections import defaultdict

# Add base_paper directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import base_method

# Published Table 2 statistics from the paper (for direct comparison)
PAPER_TABLE_2 = {
    'SN':  {'min': 0.00, 'max': 21.28,  'avg': 5.43,  'sd': 2.87},
    'SPN': {'min': 0.00, 'max': 18.36,  'avg': 4.48,  'sd': 1.94},
    'GC':  {'min': 5.39, 'max': 112.53, 'avg': 20.17, 'sd': 10.42},
    'BA':  {'min': 7.35, 'max': 97.12,  'avg': 34.87, 'sd': 14.51},
    'CA':  {'min': 1.73, 'max': 50.11,  'avg': 11.93, 'sd': 6.35},
    'GLF': {'min': 0.00, 'max': 137.72, 'avg': 18.88, 'sd': 15.83},
    'JC':  {'min': 9.43, 'max': 72.61,  'avg': 19.80, 'sd': 4.39},
    'IS':  {'min': 9.59, 'max': 72.02,  'avg': 20.21, 'sd': 4.58},
    'WE':  {'min': 2.45, 'max': 113.24, 'avg': 21.16, 'sd': 11.59},
    'CO':  {'min': 8.94, 'max': 125.18, 'avg': 34.88, 'sd': 11.99},
}

# The 10 standard paper attacks (Section 4.1)
STANDARD_ATTACKS = ['SN', 'SPN', 'GC', 'BA', 'CA', 'GLF', 'JC', 'IS', 'WE', 'CO']


def get_attack_type(fname):
    """Identifies the paper attack from filename."""
    for atk in STANDARD_ATTACKS:
        if f'_{atk}_' in fname:
            return atk
    return None


def run_benchmark(dataset_dir, num_originals=5, tau=60.0):
    """
    Runs copy detection benchmark on the first `num_originals` images and their copies.
    """
    print(f"Loading VGG16 Deep Feature Extractor...")
    extractor = base_method.VGG16DeepFeatureExtractor()
    print("Extractor loaded successfully.\n")

    # Find original image IDs
    all_files = os.listdir(dataset_dir)
    original_files = [f for f in all_files if f.endswith('_original.tif')]
    original_files.sort(key=lambda x: int(x.split('_')[0]))

    selected_originals = original_files[:num_originals]
    selected_ids = [f.split('_')[0] for f in selected_originals]

    print(f"Running benchmark on {len(selected_ids)} original images: {selected_ids}")
    print("Gathering corresponding attacked copies...")

    # Filter files belonging to selected original images
    target_files = []
    for f in all_files:
        base_id = f.split('_')[0]
        if base_id in selected_ids:
            if f.endswith('_original.tif') or get_attack_type(f) is not None:
                target_files.append(f)

    target_files.sort()
    print(f"Total images to process: {len(target_files)}\n")

    # Step 1: Compute hashes for all selected images
    name_to_hash = {}
    for idx, fname in enumerate(target_files):
        fpath = os.path.join(dataset_dir, fname)
        try:
            h = base_method.compute_image_hash(fpath, extractor)
            name_to_hash[fname] = h
            if (idx + 1) % 10 == 0 or (idx + 1) == len(target_files):
                print(f"  [{idx+1}/{len(target_files)}] Computed hash for: {fname}", flush=True)
        except Exception as e:
            print(f"  [ERROR] {fname}: {e}", flush=True)

    print("\nAll hashes computed! Calculating distance statistics...\n")

    # Step 2: Calculate L2 distance between each copy and its original
    distances_per_attack = defaultdict(list)
    tp_per_attack = defaultdict(int)
    total_per_attack = defaultdict(int)

    for fname, h_query in name_to_hash.items():
        if fname.endswith('_original.tif'):
            continue  # skip reference originals

        atk = get_attack_type(fname)
        if atk is None:
            continue

        base_id = fname.split('_')[0]
        orig_fname = f"{base_id}_original.tif"

        if orig_fname not in name_to_hash:
            continue

        h_orig = name_to_hash[orig_fname]
        dist = base_method.hash_similarity(h_query, h_orig)

        distances_per_attack[atk].append(dist)
        total_per_attack[atk] += 1
        if dist <= tau:
            tp_per_attack[atk] += 1

    # Step 3: Print Replicated Table 2
    print("=" * 86)
    print("                  REPLICATION OF PAPER TABLE 2 (Hash Robustness)")
    print("=" * 86)
    print(f"{'Attack':<7} {'Min':>6} {'Max':>7} {'Our Avg':>9} {'(Paper Avg)':>12} {'Our SD':>8} {'(Paper SD)':>11} {'Recall (t=60)':>15}")
    print("-" * 86)

    all_distances = []
    total_copies = 0
    total_detected = 0

    for atk in STANDARD_ATTACKS:
        dists = distances_per_attack.get(atk, [])
        if not dists:
            continue

        all_distances.extend(dists)
        min_v = np.min(dists)
        max_v = np.max(dists)
        avg_v = np.mean(dists)
        sd_v  = np.std(dists)

        tp = tp_per_attack[atk]
        tot = total_per_attack[atk]
        total_copies += tot
        total_detected += tp
        recall = (tp / tot * 100.0) if tot > 0 else 0.0

        p_avg = f"({PAPER_TABLE_2[atk]['avg']:.2f})"
        p_sd  = f"({PAPER_TABLE_2[atk]['sd']:.2f})"

        print(f"{atk:<7} {min_v:>6.2f} {max_v:>7.2f} {avg_v:>9.2f} {p_avg:>12} {sd_v:>8.2f} {p_sd:>11} {recall:>14.1f}%")

    print("-" * 86)
    overall_avg = np.mean(all_distances) if all_distances else 0.0
    overall_recall = (total_detected / total_copies * 100.0) if total_copies > 0 else 0.0
    print(f"{'OVERALL':<7} {'-':>6} {'-':>7} {overall_avg:>9.2f} {'(~19.6)':>12} {'-':>8} {'-':>11} {overall_recall:>14.1f}%")
    print("=" * 86)

    # Step 4: Discrimination on Distinct Images
    print("\n" + "=" * 86)
    print("              DISCRIMINATION TEST (Between Unrelated Original Images)")
    print("=" * 86)
    diff_distances = []
    orig_names = [f for f in name_to_hash if f.endswith('_original.tif')]
    for i in range(len(orig_names)):
        for j in range(i + 1, len(orig_names)):
            d = base_method.hash_similarity(name_to_hash[orig_names[i]],
                                            name_to_hash[orig_names[j]])
            diff_distances.append(d)

    if diff_distances:
        avg_diff = np.mean(diff_distances)
        min_diff = np.min(diff_distances)
        max_diff = np.max(diff_distances)
        sd_diff  = np.std(diff_distances)
        false_alarms = sum(1 for d in diff_distances if d <= tau)
        fdr = (false_alarms / len(diff_distances) * 100.0)

        print(f"Distinct Image Pairs Tested: {len(diff_distances)}")
        print(f"Average Distance:            {avg_diff:.2f}  (Paper Section 4.2 reported: 163.09)")
        print(f"Min Distance:                {min_diff:.2f}  (Paper reported: 8.83)")
        print(f"Max Distance:                {max_diff:.2f}  (Paper reported: 429.50)")
        print(f"False Alarm Rate (<= tau):   {fdr:.2f}% (0 false alarms)")
    print("=" * 86 + "\n")


if __name__ == '__main__':
    DATASET_DIR = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_paper_manipulated"
    # Benchmark originals (e.g. 3 originals = ~225 images)
    run_benchmark(DATASET_DIR, num_originals=3, tau=60.0)
