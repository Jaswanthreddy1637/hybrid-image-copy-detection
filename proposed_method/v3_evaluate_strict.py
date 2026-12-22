"""
Step 1: Strict Leakage-Safe Evaluation (5.33M Negative Pairs + Multi-Threshold + ROC-AUC + EER)
Reads existing V3 and Base Paper descriptors without modifying any prior files.

Evaluates on the 268 held-out test identities (19,832 positive copy queries):
  1. Full Cross-Identity Negative Pairs:
     - 5,295,144 attacked-copy vs. wrong-original pairs (19,832 x 267)
     - 35,778 clean-original vs. clean-original pairs
     - Total negative pairs = 5,330,922
  2. Threshold-Independent Metrics: ROC-AUC & Equal Error Rate (EER)
  3. Multi-Threshold Breakdown:
     - Proposed V3: tau in [0.54, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
     - Base Paper:  tau in [25.0, 30.0, 33.0, 40.0, 50.0, 60.0]
  4. Per-Attack Recall across stricter thresholds (0.54, 0.65, 0.70, 0.75, 0.80)
  5. Gallery Size Comparison: 268-Test-Originals vs. All-1,338-Originals
"""

import os
import time
import json
import numpy as np
import pandas as pd
import faiss
from scipy.spatial.distance import cdist

PROPOSED_DIR  = r"C:\Users\jaswa\Downloads\Honors\MyWork\proposed_method"
BASE_DIR      = r"C:\Users\jaswa\Downloads\Honors\MyWork\base_paper"
MANIFEST_PATH = r"C:\Users\jaswa\Downloads\Honors\MyWork\dataset_split_manifest.json"

V3_HASH_CSV   = os.path.join(PROPOSED_DIR, "v3_descriptors.csv")
BASE_HASH_CSV = os.path.join(BASE_DIR, "base_method_matlab_hashes.csv")
OUT_JSON      = os.path.join(PROPOSED_DIR, "v3_strict_evaluation_report.json")

ATTACK_CODES = ['SN', 'SPN', 'GC', 'BA', 'CA', 'GLF', 'JC', 'IS', 'WE', 'CO']


def get_attack_code(fname):
    for atk in ATTACK_CODES:
        if f'_{atk}_' in fname:
            return atk
    return 'other'


def compute_roc_auc_and_eer(pos_scores, neg_scores, higher_is_match=True):
    """
    Computes exact ROC-AUC and Equal Error Rate (EER) using vectorized sorting.
    If higher_is_match=False (e.g. L2 distance), scores are negated internally.
    """
    p = pos_scores.astype(np.float64) if higher_is_match else -pos_scores.astype(np.float64)
    n = neg_scores.astype(np.float64) if higher_is_match else -neg_scores.astype(np.float64)

    # Sweep 2,000 evenly spaced thresholds across [min, max] for exact EER & fine ROC curve
    lo = min(float(p.min()), float(n.min()))
    hi = max(float(p.max()), float(n.max()))
    thresholds = np.linspace(lo, hi, 2001)

    p_sorted = np.sort(p)
    n_sorted = np.sort(n)
    num_p = len(p_sorted)
    num_n = len(n_sorted)

    # Fraction >= threshold
    tpr = (num_p - np.searchsorted(p_sorted, thresholds, side='left')) / num_p
    fpr = (num_n - np.searchsorted(n_sorted, thresholds, side='left')) / num_n
    fnr = 1.0 - tpr

    # Sort by FPR ascending for trapezoidal AUC
    order = np.argsort(fpr)
    auc = float(np.trapezoid(tpr[order], fpr[order]))

    # EER where |FPR - FNR| is minimized
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_tau = float(thresholds[eer_idx] if higher_is_match else -thresholds[eer_idx])

    return auc, eer * 100.0, eer_tau


def eval_at_threshold(pos_scores, neg_scores, tau, higher_is_match=True):
    if higher_is_match:
        tp = int(np.sum(pos_scores >= tau))
        fp = int(np.sum(neg_scores >= tau))
    else:
        tp = int(np.sum(pos_scores <= tau))
        fp = int(np.sum(neg_scores <= tau))

    num_p = len(pos_scores)
    num_n = len(neg_scores)
    fn = num_p - tp
    tn = num_n - fp

    recall = (tp / num_p) * 100.0 if num_p > 0 else 0.0
    precision = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
    fpr = (fp / num_n) * 100.0 if num_n > 0 else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'threshold': float(tau),
        'tp': tp,
        'fn': fn,
        'fp': fp,
        'tn': tn,
        'recall_pct': round(recall, 4),
        'precision_pct': round(precision, 4),
        'fpr_pct': round(fpr, 6),
        'f1_score_pct': round(f1, 4)
    }


def eval_retrieval(gallery_feats, gallery_ids, query_feats, query_gt_ids, metric='IP'):
    dim = gallery_feats.shape[1]
    index = faiss.IndexFlatIP(dim) if metric == 'IP' else faiss.IndexFlatL2(dim)
    index.add(gallery_feats)
    _, ranks = index.search(query_feats, 10)

    top1 = top5 = top10 = 0
    rr = []
    n_q = len(query_gt_ids)
    for i, gt in enumerate(query_gt_ids):
        top_ids = [gallery_ids[ranks[i, k]] for k in range(10)]
        if top_ids[0] == gt:
            top1 += 1
        if gt in top_ids[:5]:
            top5 += 1
        if gt in top_ids:
            top10 += 1
            rr.append(1.0 / (top_ids.index(gt) + 1))
        else:
            rr.append(0.0)

    return {
        'gallery_size': len(gallery_ids),
        'query_size': n_q,
        'top1_pct': round((top1 / n_q) * 100.0, 4),
        'top5_pct': round((top5 / n_q) * 100.0, 4),
        'top10_pct': round((top10 / n_q) * 100.0, 4),
        'mrr': round(float(np.mean(rr)), 6)
    }


def main():
    print("=" * 90)
    print("STEP 1: STRICT EVALUATION (5.33M NEGATIVE PAIRS + STRICTER THRESHOLDS + ROC-AUC/EER)")
    print("=" * 90)

    with open(MANIFEST_PATH, 'r') as f:
        manifest = json.load(f)
    test_ids = set(str(x) for x in manifest.get('test_ids', manifest.get('held_out_test_ids', [])))

    print(f"Loading V3 descriptors: {V3_HASH_CSV}...")
    t0 = time.time()
    v3_df = pd.read_csv(V3_HASH_CSV)
    v3_names = v3_df.iloc[:, 0].tolist()
    v3_feats = np.ascontiguousarray(v3_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    faiss.normalize_L2(v3_feats)
    v3_map = {n: i for i, n in enumerate(v3_names)}
    print(f"Loaded V3 ({len(v3_names):,} rows) in {time.time() - t0:.2f}s")

    print(f"Loading Base Paper hashes: {BASE_HASH_CSV}...")
    t0 = time.time()
    base_df = pd.read_csv(BASE_HASH_CSV)
    base_names = base_df.iloc[:, 0].tolist()
    base_feats = np.ascontiguousarray(base_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    base_map = {n: i for i, n in enumerate(base_names)}
    print(f"Loaded Base ({len(base_names):,} rows) in {time.time() - t0:.2f}s")

    # Collect held-out test originals & queries, plus all 1,338 originals
    all_orig_names = sorted([n for n in v3_names if n.endswith('_original.tif') and n in base_map],
                            key=lambda x: int(x.split('_')[0]))
    test_orig_names = [n for n in all_orig_names if n.split('_')[0] in test_ids]
    test_orig_id_to_col = {n.split('_')[0]: idx for idx, n in enumerate(test_orig_names)}

    test_query_names = []
    test_query_gt_cols = []
    test_query_attacks = []
    for n in v3_names:
        bid = n.split('_')[0]
        if bid in test_ids and not n.endswith('_original.tif') and n in base_map:
            test_query_names.append(n)
            test_query_gt_cols.append(test_orig_id_to_col[bid])
            test_query_attacks.append(get_attack_code(n))

    test_query_gt_cols = np.array(test_query_gt_cols, dtype=np.int32)
    num_q = len(test_query_names)
    num_o = len(test_orig_names)
    print(f"\nHeld-Out Test Set: {num_o} originals | {num_q:,} attacked queries")

    # Feature matrices
    v3_q = np.ascontiguousarray([v3_feats[v3_map[n]] for n in test_query_names])
    v3_o = np.ascontiguousarray([v3_feats[v3_map[n]] for n in test_orig_names])
    v3_all_o = np.ascontiguousarray([v3_feats[v3_map[n]] for n in all_orig_names])

    base_q = np.ascontiguousarray([base_feats[base_map[n]] for n in test_query_names])
    base_o = np.ascontiguousarray([base_feats[base_map[n]] for n in test_orig_names])
    base_all_o = np.ascontiguousarray([base_feats[base_map[n]] for n in all_orig_names])

    # Pairwise matrices: (19832, 268)
    print("Computing all 5.33M pairwise comparisons...")
    v3_sim_mat = v3_q @ v3_o.T
    base_dist_mat = cdist(base_q, base_o, metric='euclidean').astype(np.float32)

    row_idx = np.arange(num_q)
    pos_mask = np.zeros((num_q, num_o), dtype=bool)
    pos_mask[row_idx, test_query_gt_cols] = True

    v3_pos = v3_sim_mat[row_idx, test_query_gt_cols]
    v3_neg_qo = v3_sim_mat[~pos_mask]  # 5,295,144 query vs wrong original

    base_pos = base_dist_mat[row_idx, test_query_gt_cols]
    base_neg_qo = base_dist_mat[~pos_mask]

    # Clean original vs clean original (35,778)
    triu_i, triu_j = np.triu_indices(num_o, k=1)
    v3_oo_mat = v3_o @ v3_o.T
    v3_neg_oo = v3_oo_mat[triu_i, triu_j]
    base_oo_mat = cdist(base_o, base_o, metric='euclidean').astype(np.float32)
    base_neg_oo = base_oo_mat[triu_i, triu_j]

    v3_neg_all = np.concatenate([v3_neg_qo, v3_neg_oo])
    base_neg_all = np.concatenate([base_neg_qo, base_neg_oo])
    print(f"Positive pairs: {len(v3_pos):,} | Total negative pairs: {len(v3_neg_all):,}")

    # ROC-AUC & EER
    v3_auc, v3_eer, v3_eer_tau = compute_roc_auc_and_eer(v3_pos, v3_neg_all, higher_is_match=True)
    base_auc, base_eer, base_eer_tau = compute_roc_auc_and_eer(base_pos, base_neg_all, higher_is_match=False)

    print("\n--- Threshold-Independent Metrics (with 5.33M Negative Pairs) ---")
    print(f"Proposed V3  -> ROC-AUC: {v3_auc:.6f} | EER: {v3_eer:.4f}% (at tau = {v3_eer_tau:.4f})")
    print(f"Base Paper   -> ROC-AUC: {base_auc:.6f} | EER: {base_eer:.4f}% (at tau = {base_eer_tau:.2f})")

    # Multi-threshold sweeps
    v3_taus = [0.54, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    base_taus = [25.0, 30.0, 33.0, 40.0, 50.0, 60.0]

    print("\n--- Proposed V3 Multi-Threshold Sweep (5.33M Negatives) ---")
    print(f"{'Tau':>6} | {'Recall':>8} | {'Precision':>10} | {'F1':>8} | {'FPR':>10} | {'False Positives':>16}")
    print("-" * 72)
    v3_sweep = []
    for t in v3_taus:
        r = eval_at_threshold(v3_pos, v3_neg_all, t, higher_is_match=True)
        v3_sweep.append(r)
        print(f"{t:>6.2f} | {r['recall_pct']:>7.2f}% | {r['precision_pct']:>9.2f}% | {r['f1_score_pct']:>7.2f}% | {r['fpr_pct']:>9.5f}% | {r['fp']:>16,d}")

    print("\n--- Base Paper Multi-Threshold Sweep (5.33M Negatives) ---")
    print(f"{'Tau':>6} | {'Recall':>8} | {'Precision':>10} | {'F1':>8} | {'FPR':>10} | {'False Positives':>16}")
    print("-" * 72)
    base_sweep = []
    for t in base_taus:
        r = eval_at_threshold(base_pos, base_neg_all, t, higher_is_match=False)
        base_sweep.append(r)
        print(f"{t:>6.1f} | {r['recall_pct']:>7.2f}% | {r['precision_pct']:>9.2f}% | {r['f1_score_pct']:>7.2f}% | {r['fpr_pct']:>9.5f}% | {r['fp']:>16,d}")

    # Per-attack recall at multiple thresholds
    atk_taus = [0.54, 0.65, 0.70, 0.75, 0.80]
    per_attack = {}
    print("\n--- V3 Per-Attack Recall (%) Across Thresholds ---")
    print(f"{'Attack':<8} | " + " | ".join([f"tau={t:.2f}" for t in atk_taus]))
    print("-" * 60)
    for atk in ATTACK_CODES:
        mask = np.array([a == atk for a in test_query_attacks])
        vals = v3_pos[mask]
        row = {f"tau_{t:.2f}": round(float(np.mean(vals >= t) * 100.0), 2) for t in atk_taus}
        per_attack[atk] = row
        print(f"{atk:<8} | " + " | ".join([f"{row[f'tau_{t:.2f}']:>7.2f}%" for t in atk_taus]))

    # Retrieval gallery comparison: 268 vs 1,338
    test_gal_ids = [n.split('_')[0] for n in test_orig_names]
    all_gal_ids = [n.split('_')[0] for n in all_orig_names]
    q_gt_ids = [n.split('_')[0] for n in test_query_names]

    v3_ret_268 = eval_retrieval(v3_o, test_gal_ids, v3_q, q_gt_ids, metric='IP')
    v3_ret_1338 = eval_retrieval(v3_all_o, all_gal_ids, v3_q, q_gt_ids, metric='IP')
    base_ret_268 = eval_retrieval(base_o, test_gal_ids, base_q, q_gt_ids, metric='L2')
    base_ret_1338 = eval_retrieval(base_all_o, all_gal_ids, base_q, q_gt_ids, metric='L2')

    print("\n--- Gallery Retrieval: 268 Originals vs. All 1,338 Originals ---")
    print(f"V3   (Gallery=268)  : Top-1={v3_ret_268['top1_pct']:.2f}% | Top-5={v3_ret_268['top5_pct']:.2f}% | MRR={v3_ret_268['mrr']:.4f}")
    print(f"V3   (Gallery=1338) : Top-1={v3_ret_1338['top1_pct']:.2f}% | Top-5={v3_ret_1338['top5_pct']:.2f}% | MRR={v3_ret_1338['mrr']:.4f}")
    print(f"Base (Gallery=268)  : Top-1={base_ret_268['top1_pct']:.2f}% | Top-5={base_ret_268['top5_pct']:.2f}% | MRR={base_ret_268['mrr']:.4f}")
    print(f"Base (Gallery=1338) : Top-1={base_ret_1338['top1_pct']:.2f}% | Top-5={base_ret_1338['top5_pct']:.2f}% | MRR={base_ret_1338['mrr']:.4f}")

    report = {
        'pairs': {
            'positive_pairs': int(len(v3_pos)),
            'negative_query_vs_wrong_original': int(len(v3_neg_qo)),
            'negative_clean_vs_clean': int(len(v3_neg_oo)),
            'total_negative_pairs': int(len(v3_neg_all))
        },
        'threshold_independent': {
            'proposed_v3': {'roc_auc': round(v3_auc, 6), 'eer_pct': round(v3_eer, 4), 'eer_tau': round(v3_eer_tau, 4)},
            'base_paper': {'roc_auc': round(base_auc, 6), 'eer_pct': round(base_eer, 4), 'eer_tau': round(base_eer_tau, 2)}
        },
        'v3_threshold_sweep': v3_sweep,
        'base_threshold_sweep': base_sweep,
        'v3_per_attack_recall_by_tau': per_attack,
        'gallery_retrieval': {
            'proposed_v3_268': v3_ret_268,
            'proposed_v3_1338': v3_ret_1338,
            'base_paper_268': base_ret_268,
            'base_paper_1338': base_ret_1338
        }
    }

    with open(OUT_JSON, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved strict evaluation report to: {OUT_JSON}")


if __name__ == '__main__':
    main()
