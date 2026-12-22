"""
Step 2: Leakage-Safe Evaluation of Proposed V3 vs. Base Paper on Hard Advanced Attacks
Evaluates BOTH V3 (v3_encoder_model.h5) and Base Paper (ACM TOMM 2024) strictly on the
268 held-out test identities from dataset_split_manifest.json across ucid_advanced_manipulated
(268 originals + 4,824 attacked copies across 18 severe transformations = 5,092 images).

Outputs:
  - advanced_attacks/v3_test_advanced_hashes.csv   (cached V3 test descriptors)
  - advanced_attacks/base_test_advanced_hashes.csv (cached Base Paper test hashes)
  - advanced_attacks/v3_vs_base_advanced_report.json
"""

import os
import sys
import time
import json
import cv2
import faiss
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.distance import cdist

MYWORK_DIR   = r"C:\Users\jaswa\Downloads\Honors\MyWork"
PROPOSED_DIR = os.path.join(MYWORK_DIR, "proposed_method")
BASE_DIR     = os.path.join(MYWORK_DIR, "base_paper")
ADV_DIR      = os.path.join(MYWORK_DIR, "advanced_attacks")
DATASET_DIR  = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_advanced_manipulated"
MANIFEST_PATH = os.path.join(MYWORK_DIR, "dataset_split_manifest.json")

V3_MODEL_PATH = os.path.join(PROPOSED_DIR, "v3_encoder_model.h5")
V3_CACHE_CSV  = os.path.join(ADV_DIR, "v3_test_advanced_hashes.csv")
BASE_CACHE_CSV = os.path.join(ADV_DIR, "base_test_advanced_hashes.csv")
STRICT_UCID_JSON = os.path.join(PROPOSED_DIR, "v3_strict_evaluation_report.json")
OUT_JSON      = os.path.join(ADV_DIR, "v3_vs_base_advanced_report.json")

ADVANCED_ATTACKS = [
    'HF', 'VF', 'ROT15', 'ROT30', 'ROT45', 'ROT90',
    'CROP20', 'CROP35', 'CROP50', 'TEXT', 'BANNER',
    'MOS5', 'MOS15', 'PERSPECTIVE', 'SHEAR',
    'COLOR', 'SEPIA', 'MBLUR'
]

# Global worker for Base Paper multiprocessing
_BASE_EXTRACTOR = None


def _init_base_worker():
    global _BASE_EXTRACTOR
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    sys.path.insert(0, BASE_DIR)
    import base_method
    _BASE_EXTRACTOR = base_method.VGG16DeepFeatureExtractor()


def _process_base_image(args):
    global _BASE_EXTRACTOR
    fpath, fname = args
    sys.path.insert(0, BASE_DIR)
    import base_method
    h = base_method.compute_image_hash(fpath, _BASE_EXTRACTOR)
    row = {'filename': fname}
    row.update({str(i): int(h[i]) for i in range(len(h))})
    return row


def get_attack_code(fname):
    for code in ADVANCED_ATTACKS:
        if f'_{code}_' in fname:
            return code
    return None


def extract_v3_test_hashes(test_files):
    sys.path.insert(0, PROPOSED_DIR)
    import proposed_method
    import tensorflow as tf

    processed = set()
    if os.path.exists(V3_CACHE_CSV):
        ex = pd.read_csv(V3_CACHE_CSV, usecols=[0])
        processed = set(ex.iloc[:, 0].tolist())
        print(f"V3 Auto-Resume: {len(processed)}/{len(test_files)} already cached.")

    remaining = [f for f in test_files if f not in processed]
    if not remaining:
        print("All V3 advanced test descriptors already cached.")
        return

    print(f"Loading V3 encoder: {V3_MODEL_PATH}...")
    encoder = tf.keras.models.load_model(V3_MODEL_PATH, compile=False)
    basis = proposed_method.DiscreteOrthogonalMomentBasis(mode='strict_orthonormal')

    batch_size = 64
    records = []
    t0 = time.time()

    for start in range(0, len(remaining), batch_size):
        batch_names = remaining[start:start + batch_size]
        imgs_rgb = []
        valid_names = []
        for fname in batch_names:
            img_bgr = cv2.imread(os.path.join(DATASET_DIR, fname))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_224 = cv2.resize(img_rgb, proposed_method.IMG_SIZE, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
            imgs_rgb.append(img_224)
            valid_names.append(fname)

        if not imgs_rgb:
            continue

        batch_arr = np.stack(imgs_rgb, axis=0)
        global_feats = encoder(batch_arr, training=False).numpy().astype(np.float32)

        for idx, fname in enumerate(valid_names):
            img_gray = cv2.cvtColor(imgs_rgb[idx], cv2.COLOR_RGB2GRAY)
            local_feat = proposed_method.extract_multi_orthogonal_moments(img_gray, basis)
            desc = np.concatenate([global_feats[idx], local_feat]).astype(np.float32)
            norm = np.linalg.norm(desc)
            if norm > 1e-9:
                desc /= norm
            row = {'image_name': fname}
            row.update({str(k): desc[k] for k in range(len(desc))})
            records.append(row)

        if len(records) >= 512 or (start + batch_size) >= len(remaining):
            df_chunk = pd.DataFrame(records)
            df_chunk.to_csv(V3_CACHE_CSV, mode='a', header=not os.path.exists(V3_CACHE_CSV), index=False)
            records = []
            done = min(start + batch_size, len(remaining))
            rate = done / max(time.time() - t0, 1e-6)
            print(f"  [V3] {done}/{len(remaining)} ({rate:.1f} img/s)", flush=True)


def extract_base_test_hashes(test_files):
    processed = set()
    if os.path.exists(BASE_CACHE_CSV):
        ex = pd.read_csv(BASE_CACHE_CSV, usecols=[0])
        processed = set(ex.iloc[:, 0].tolist())
        print(f"Base Auto-Resume: {len(processed)}/{len(test_files)} already cached.")

    remaining = [(os.path.join(DATASET_DIR, f), f) for f in test_files if f not in processed]
    if not remaining:
        print("All Base Paper advanced test hashes already cached.")
        return

    workers = min(6, os.cpu_count() or 4)
    print(f"Extracting {len(remaining)} Base Paper hashes using {workers} CPU workers...")
    t0 = time.time()
    records = []

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_base_worker) as pool:
        for idx, row in enumerate(pool.map(_process_base_image, remaining, chunksize=8)):
            records.append(row)
            if len(records) >= 200 or (idx + 1) == len(remaining):
                df_chunk = pd.DataFrame(records)
                df_chunk.to_csv(BASE_CACHE_CSV, mode='a', header=not os.path.exists(BASE_CACHE_CSV), index=False)
                records = []
                done = idx + 1
                rate = done / max(time.time() - t0, 1e-6)
                eta = (len(remaining) - done) / max(rate, 1e-6)
                print(f"  [Base] {done}/{len(remaining)} ({rate:.2f} img/s, ETA: {eta/60:.1f} min)", flush=True)


def compute_roc_auc_and_eer(pos_scores, neg_scores, higher_is_match=True):
    p = pos_scores.astype(np.float64) if higher_is_match else -pos_scores.astype(np.float64)
    n = neg_scores.astype(np.float64) if higher_is_match else -neg_scores.astype(np.float64)
    lo = min(float(p.min()), float(n.min()))
    hi = max(float(p.max()), float(n.max()))
    thresholds = np.linspace(lo, hi, 2001)
    p_sorted = np.sort(p)
    n_sorted = np.sort(n)
    tpr = (len(p_sorted) - np.searchsorted(p_sorted, thresholds, side='left')) / len(p_sorted)
    fpr = (len(n_sorted) - np.searchsorted(n_sorted, thresholds, side='left')) / len(n_sorted)
    fnr = 1.0 - tpr
    order = np.argsort(fpr)
    auc = float(np.trapezoid(tpr[order], fpr[order]))
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0) * 100.0
    eer_tau = float(thresholds[eer_idx] if higher_is_match else -thresholds[eer_idx])
    return auc, eer, eer_tau


def eval_at_tau(pos_scores, neg_scores, tau, higher_is_match=True):
    tp = int(np.sum(pos_scores >= tau)) if higher_is_match else int(np.sum(pos_scores <= tau))
    fp = int(np.sum(neg_scores >= tau)) if higher_is_match else int(np.sum(neg_scores <= tau))
    fn = len(pos_scores) - tp
    tn = len(neg_scores) - fp
    rec = (tp / len(pos_scores)) * 100.0
    prec = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
    fpr = (fp / len(neg_scores)) * 100.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        'threshold': float(tau), 'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
        'recall_pct': round(rec, 2), 'precision_pct': round(prec, 2),
        'fpr_pct': round(fpr, 5), 'f1_pct': round(f1, 2)
    }


def eval_retrieval(gal_feats, gal_ids, q_feats, q_ids, metric='IP'):
    dim = gal_feats.shape[1]
    index = faiss.IndexFlatIP(dim) if metric == 'IP' else faiss.IndexFlatL2(dim)
    index.add(gal_feats)
    _, ranks = index.search(q_feats, 10)
    t1 = t5 = t10 = 0
    rr = []
    for i, gt in enumerate(q_ids):
        top = [gal_ids[ranks[i, k]] for k in range(10)]
        if top[0] == gt:
            t1 += 1
        if gt in top[:5]:
            t5 += 1
        if gt in top:
            t10 += 1
            rr.append(1.0 / (top.index(gt) + 1))
        else:
            rr.append(0.0)
    n = len(q_ids)
    return {
        'top1_pct': round((t1 / n) * 100.0, 2),
        'top5_pct': round((t5 / n) * 100.0, 2),
        'top10_pct': round((t10 / n) * 100.0, 2),
        'mrr': round(float(np.mean(rr)), 4)
    }


def main():
    print("=" * 90)
    print("STEP 2: HELD-OUT TEST EVALUATION ON HARD ADVANCED ATTACKS (V3 VS. BASE PAPER)")
    print("=" * 90)

    with open(MANIFEST_PATH, 'r') as f:
        manifest = json.load(f)
    test_ids = set(str(x) for x in manifest.get('test_ids', manifest.get('held_out_test_ids', [])))

    all_files = sorted(os.listdir(DATASET_DIR))
    test_files = [f for f in all_files if f.split('_')[0] in test_ids]
    print(f"Found {len(test_files):,} test-split images in ucid_advanced_manipulated (268 IDs).")

    extract_v3_test_hashes(test_files)
    extract_base_test_hashes(test_files)

    v3_df = pd.read_csv(V3_CACHE_CSV)
    base_df = pd.read_csv(BASE_CACHE_CSV)

    v3_names = v3_df.iloc[:, 0].tolist()
    v3_feats = np.ascontiguousarray(v3_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    faiss.normalize_L2(v3_feats)
    v3_map = {n: i for i, n in enumerate(v3_names)}

    base_names = base_df.iloc[:, 0].tolist()
    base_feats = np.ascontiguousarray(base_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    base_map = {n: i for i, n in enumerate(base_names)}

    test_orig_names = sorted([n for n in v3_names if n.endswith('_original.tif') and n in base_map],
                             key=lambda x: int(x.split('_')[0]))
    orig_id_to_col = {n.split('_')[0]: idx for idx, n in enumerate(test_orig_names)}

    query_names, query_gt_cols, query_attacks = [], [], []
    for n in sorted(v3_names):
        atk = get_attack_code(n)
        bid = n.split('_')[0]
        if atk is not None and bid in orig_id_to_col and n in base_map:
            query_names.append(n)
            query_gt_cols.append(orig_id_to_col[bid])
            query_attacks.append(atk)

    query_gt_cols = np.array(query_gt_cols, dtype=np.int32)
    num_q, num_o = len(query_names), len(test_orig_names)
    print(f"\nEvaluating {num_o} test originals and {num_q:,} advanced attack queries...")

    v3_q = np.ascontiguousarray([v3_feats[v3_map[n]] for n in query_names])
    v3_o = np.ascontiguousarray([v3_feats[v3_map[n]] for n in test_orig_names])
    base_q = np.ascontiguousarray([base_feats[base_map[n]] for n in query_names])
    base_o = np.ascontiguousarray([base_feats[base_map[n]] for n in test_orig_names])

    v3_sim_mat = v3_q @ v3_o.T
    base_dist_mat = cdist(base_q, base_o, metric='euclidean').astype(np.float32)

    row_idx = np.arange(num_q)
    pos_mask = np.zeros((num_q, num_o), dtype=bool)
    pos_mask[row_idx, query_gt_cols] = True

    v3_pos = v3_sim_mat[row_idx, query_gt_cols]
    base_pos = base_dist_mat[row_idx, query_gt_cols]

    triu_i, triu_j = np.triu_indices(num_o, k=1)
    v3_neg = np.concatenate([v3_sim_mat[~pos_mask], (v3_o @ v3_o.T)[triu_i, triu_j]])
    base_neg = np.concatenate([base_dist_mat[~pos_mask], cdist(base_o, base_o, metric='euclidean').astype(np.float32)[triu_i, triu_j]])

    v3_auc, v3_eer, v3_eer_tau = compute_roc_auc_and_eer(v3_pos, v3_neg, True)
    base_auc, base_eer, base_eer_tau = compute_roc_auc_and_eer(base_pos, base_neg, False)

    v3_at_054 = eval_at_tau(v3_pos, v3_neg, 0.54, True)
    v3_at_065 = eval_at_tau(v3_pos, v3_neg, 0.65, True)
    base_at_33 = eval_at_tau(base_pos, base_neg, 33.0, False)

    gal_ids = [n.split('_')[0] for n in test_orig_names]
    q_ids = [n.split('_')[0] for n in query_names]
    v3_ret = eval_retrieval(v3_o, gal_ids, v3_q, q_ids, 'IP')
    base_ret = eval_retrieval(base_o, gal_ids, base_q, q_ids, 'L2')

    print("\n--- Overall Advanced Attacks (268 Held-Out Test IDs) ---")
    print(f"V3   (tau=0.54) : Recall={v3_at_054['recall_pct']:.2f}% | Prec={v3_at_054['precision_pct']:.2f}% | F1={v3_at_054['f1_pct']:.2f}% | AUC={v3_auc:.4f} | EER={v3_eer:.2f}%")
    print(f"V3   (tau=0.65) : Recall={v3_at_065['recall_pct']:.2f}% | Prec={v3_at_065['precision_pct']:.2f}% | F1={v3_at_065['f1_pct']:.2f}%")
    print(f"Base (tau=33.0) : Recall={base_at_33['recall_pct']:.2f}% | Prec={base_at_33['precision_pct']:.2f}% | F1={base_at_33['f1_pct']:.2f}% | AUC={base_auc:.4f} | EER={base_eer:.2f}%")
    print(f"Retrieval V3    : Top-1={v3_ret['top1_pct']:.2f}% | Top-5={v3_ret['top5_pct']:.2f}% | MRR={v3_ret['mrr']:.4f}")
    print(f"Retrieval Base  : Top-1={base_ret['top1_pct']:.2f}% | Top-5={base_ret['top5_pct']:.2f}% | MRR={base_ret['mrr']:.4f}")

    per_attack = {}
    print("\n--- Per-Attack Recall (tau_V3=0.54 vs tau_Base=33.0) ---")
    print(f"{'Attack':<12} | {'V3 (0.54)':>10} | {'V3 (0.65)':>10} | {'Base (33.0)':>12}")
    print("-" * 52)
    for atk in ADVANCED_ATTACKS:
        mask = np.array([a == atk for a in query_attacks])
        v3_r54 = float(np.mean(v3_pos[mask] >= 0.54) * 100.0)
        v3_r65 = float(np.mean(v3_pos[mask] >= 0.65) * 100.0)
        b_r33  = float(np.mean(base_pos[mask] <= 33.0) * 100.0)
        per_attack[atk] = {
            'count': int(np.sum(mask)),
            'v3_recall_054_pct': round(v3_r54, 2),
            'v3_recall_065_pct': round(v3_r65, 2),
            'base_recall_33_pct': round(b_r33, 2)
        }
        print(f"{atk:<12} | {v3_r54:>9.2f}% | {v3_r65:>9.2f}% | {b_r33:>11.2f}%")

    # Combined 28-Attack Summary (19,832 standard + 4,824 advanced = 24,656 test queries)
    combined = None
    if os.path.exists(STRICT_UCID_JSON):
        with open(STRICT_UCID_JSON, 'r') as f:
            std = json.load(f)
        std_v3_tp = std['v3_threshold_sweep'][0]['tp']  # tau=0.54
        std_b_tp = std['base_threshold_sweep'][2]['tp']  # tau=33.0
        std_q = std['pairs']['positive_pairs']
        tot_q = std_q + num_q
        combined = {
            'total_queries_28_attacks': tot_q,
            'v3_combined_recall_054_pct': round(((std_v3_tp + v3_at_054['tp']) / tot_q) * 100.0, 2),
            'base_combined_recall_33_pct': round(((std_b_tp + base_at_33['tp']) / tot_q) * 100.0, 2),
            'v3_combined_top1_pct': round(((std['gallery_retrieval']['proposed_v3_268']['top1_pct'] / 100.0 * std_q) + (v3_ret['top1_pct'] / 100.0 * num_q)) / tot_q * 100.0, 2),
            'base_combined_top1_pct': round(((std['gallery_retrieval']['base_paper_268']['top1_pct'] / 100.0 * std_q) + (base_ret['top1_pct'] / 100.0 * num_q)) / tot_q * 100.0, 2)
        }
        print("\n--- Combined 28-Attack Held-Out Benchmark (24,656 Queries) ---")
        print(f"Combined Recall    : V3 = {combined['v3_combined_recall_054_pct']:.2f}% vs Base = {combined['base_combined_recall_33_pct']:.2f}%")
        print(f"Combined Top-1 Ret : V3 = {combined['v3_combined_top1_pct']:.2f}% vs Base = {combined['base_combined_top1_pct']:.2f}%")

    report = {
        'split': {'test_originals': num_o, 'test_queries': num_q, 'negative_pairs': int(len(v3_neg))},
        'threshold_independent': {
            'proposed_v3': {'roc_auc': round(v3_auc, 4), 'eer_pct': round(v3_eer, 2), 'eer_tau': round(v3_eer_tau, 4)},
            'base_paper': {'roc_auc': round(base_auc, 4), 'eer_pct': round(base_eer, 2), 'eer_tau': round(base_eer_tau, 2)}
        },
        'detection': {'v3_tau_054': v3_at_054, 'v3_tau_065': v3_at_065, 'base_tau_33': base_at_33},
        'retrieval_268_gallery': {'proposed_v3': v3_ret, 'base_paper': base_ret},
        'per_attack': per_attack,
        'combined_28_attacks': combined
    }
    with open(OUT_JSON, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Step 2 report to: {OUT_JSON}")


if __name__ == '__main__':
    main()
