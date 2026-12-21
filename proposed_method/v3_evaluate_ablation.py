"""
Leakage-Safe Ablation Study on V3 Descriptors
Evaluates moment family isolation with correct block-interleaved indexing on held-out test IDs.

Configurations evaluated:
  1. Autoencoder Global Alone (Cols 0..255, 256-D)
  2. Meixner Moments Alone (Cols 256 + b*60 : 256 + b*60 + 20, 980-D)
  3. Krawtchouk Moments Alone (Cols 256 + b*60 + 20 : 256 + b*60 + 40, 980-D)
  4. Tchebichef Moments Alone (Cols 256 + b*60 + 40 : 256 + b*60 + 60, 980-D)
  5. Triple Moments Combined (Cols 256..3195, 2,940-D)
  6. Full Proposed Framework (Cols 0..3195, 3,196-D)

Protocol:
  - Reference Gallery: 268 held-out original images
  - Query Set: 19,832 attacked copies (74 attacks x 268 IDs)
  - Metrics: Top-1, Top-5, Top-10 Recall (%), MRR, and Storage per Image (KB)
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import faiss

PROPOSED_DIR  = r"C:\Users\jaswa\Downloads\Honors\MyWork\proposed_method"
HASH_CSV      = os.path.join(PROPOSED_DIR, "v3_descriptors.csv")
if not os.path.exists(HASH_CSV):
    HASH_CSV  = os.path.join(PROPOSED_DIR, "proposed_method_hashes_v3.csv")
MANIFEST_PATH = r"C:\Users\jaswa\Downloads\Honors\MyWork\dataset_split_manifest.json"
OUT_JSON      = os.path.join(PROPOSED_DIR, "v3_ablation_results.json")

def run_ablation():
    print("=" * 90)
    print("V3 ABLATION STUDY: EXACT MOMENT FAMILY ISOLATION ON HELD-OUT TEST DATA")
    print("=" * 90)

    # 1. Load split manifest
    if not os.path.exists(MANIFEST_PATH):
        raise FileNotFoundError(f"Split manifest not found: {MANIFEST_PATH}")
    with open(MANIFEST_PATH, 'r') as f:
        manifest = json.load(f)
    test_ids = set(str(x) for x in manifest.get('test_ids', manifest.get('held_out_test_ids', [])))
    print(f"Loaded split manifest. Held-out test identities count: {len(test_ids)}")

    # 2. Load V3 Hash Database
    if not os.path.exists(HASH_CSV):
        raise FileNotFoundError(f"V3 Hash CSV not found: {HASH_CSV}")
    print(f"Loading V3 feature hash database from: {HASH_CSV}...")
    t0 = time.time()
    df = pd.read_csv(HASH_CSV)
    print(f"Loaded {len(df):,} rows x {df.shape[1]:,} columns in {time.time() - t0:.2f}s")

    filenames = df.iloc[:, 0].tolist()
    feature_matrix = np.ascontiguousarray(df.iloc[:, 1:].to_numpy(dtype=np.float32))

    # 3. Partition test gallery and queries
    test_gallery_indices = []
    test_gallery_ids = []
    test_query_indices = []
    test_query_ground_truth = []

    for idx, fname in enumerate(filenames):
        base_id = fname.split('_')[0]
        if base_id in test_ids:
            if fname.endswith('_original.tif'):
                test_gallery_indices.append(idx)
                test_gallery_ids.append(base_id)
            else:
                test_query_indices.append(idx)
                test_query_ground_truth.append(base_id)

    num_test_gallery = len(test_gallery_indices)
    num_test_queries = len(test_query_indices)

    print(f"Held-Out Test Gallery: {num_test_gallery} reference originals")
    print(f"Held-Out Test Queries: {num_test_queries} attacked copies")
    assert num_test_gallery == 268, f"Expected 268 gallery images, got {num_test_gallery}"
    assert num_test_queries == 268 * 74, f"Expected {268*74} queries, got {num_test_queries}"

    # 4. Correct column slicing across all 49 blocks
    ae_cols = list(range(0, 256))

    meixner_cols = []
    krawtchouk_cols = []
    tchebichef_cols = []

    for b in range(49):
        block_start = 256 + b * 60
        meixner_cols.extend(range(block_start, block_start + 20))
        krawtchouk_cols.extend(range(block_start + 20, block_start + 40))
        tchebichef_cols.extend(range(block_start + 40, block_start + 60))

    triple_moments_cols = list(range(256, 3196))
    full_framework_cols = list(range(0, 3196))

    assert len(meixner_cols) == 980, f"Expected 980, got {len(meixner_cols)}"
    assert len(krawtchouk_cols) == 980, f"Expected 980, got {len(krawtchouk_cols)}"
    assert len(tchebichef_cols) == 980, f"Expected 980, got {len(tchebichef_cols)}"
    assert len(triple_moments_cols) == 2940, f"Expected 2940, got {len(triple_moments_cols)}"
    assert len(full_framework_cols) == 3196, f"Expected 3196, got {len(full_framework_cols)}"

    ablations = [
        ("Autoencoder Global Alone", ae_cols),
        ("Meixner Moments Alone (Isolated)", meixner_cols),
        ("Krawtchouk Moments Alone (Isolated)", krawtchouk_cols),
        ("Tchebichef Moments Alone (Isolated)", tchebichef_cols),
        ("Triple Moments Combined", triple_moments_cols),
        ("Full Proposed Framework (AE + 3 Moments)", full_framework_cols)
    ]

    ablation_results = {}

    print("\n" + "=" * 105)
    print(f"{'Configuration':<42} {'Dim':>5} {'Storage/Img':>12} {'Top-1 Recall':>14} {'Top-5 Recall':>14} {'Top-10 Recall':>15} {'MRR':>8}")
    print("-" * 105)

    for name, cols in ablations:
        dim = len(cols)
        storage_kb = (dim * 4) / 1024.0

        sub_matrix = np.ascontiguousarray(feature_matrix[:, cols])
        faiss.normalize_L2(sub_matrix)

        test_gal = np.ascontiguousarray(sub_matrix[test_gallery_indices])
        test_q   = np.ascontiguousarray(sub_matrix[test_query_indices])

        index = faiss.IndexFlatIP(dim)
        index.add(test_gal)

        # Search top 10
        sims, rank_indices = index.search(test_q, 10)

        top1_cor = 0
        top5_cor = 0
        top10_cor = 0
        reciprocal_ranks = []

        for q_i in range(num_test_queries):
            gt = test_query_ground_truth[q_i]
            retrieved = [test_gallery_ids[rank_indices[q_i, k]] for k in range(10)]
            
            if retrieved[0] == gt:
                top1_cor += 1
            if gt in retrieved[:5]:
                top5_cor += 1
            if gt in retrieved:
                top10_cor += 1
                reciprocal_ranks.append(1.0 / (retrieved.index(gt) + 1))
            else:
                reciprocal_ranks.append(0.0)

        top1_acc = (top1_cor / num_test_queries) * 100.0
        top5_acc = (top5_cor / num_test_queries) * 100.0
        top10_acc = (top10_cor / num_test_queries) * 100.0
        mrr = float(np.mean(reciprocal_ranks))

        print(f"{name:<42} {dim:>5} {storage_kb:>10.2f} KB {top1_acc:>13.2f}% {top5_acc:>13.2f}% {top10_acc:>14.2f}% {mrr:>8.4f}")

        ablation_results[name] = {
            'dimensions': dim,
            'storage_per_image_kb': storage_kb,
            'storage_100k_db_mb': (storage_kb * 100350) / 1024.0,
            'top1_recall_pct': top1_acc,
            'top5_recall_pct': top5_acc,
            'top10_recall_pct': top10_acc,
            'mrr': mrr
        }

    print("=" * 105)

    output_payload = {
        'evaluation_date': time.strftime("%Y-%m-%d %H:%M:%S"),
        'feature_version': 'V3 (strict orthonormal moment basis + encoder_model_v3.h5)',
        'split': {
            'held_out_test_originals': num_test_gallery,
            'held_out_test_queries': num_test_queries
        },
        'ablation_metrics': ablation_results
    }

    with open(OUT_JSON, 'w') as f:
        json.dump(output_payload, f, indent=2)

    print(f"\nV3 Ablation results successfully saved to: {OUT_JSON}")
    return output_payload

if __name__ == '__main__':
    run_ablation()
