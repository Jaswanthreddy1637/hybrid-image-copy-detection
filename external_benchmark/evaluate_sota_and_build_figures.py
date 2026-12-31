"""
Computes multi-scheme SOTA comparisons (including DCT-pHash, VGG16-GAP, VGG16+Moments,
Proposed-Global Conv-AE Only, Proposed-Local Triple Moments, Yu et al. 2024 Reimpl.,
and Proposed V3), exact Precision-Recall curves / PRAUC / Optimal P=R intersection (matching
Sections 4.7 and 5 of Yu et al., ACM TOMM 2024), Standard UCID parameter-level robustness
curves, similarity separation histograms, and generates publication-grade figures in
MyWork/paper/figures/.
"""

import os
import sys
import time
import json
import csv
import cv2
import faiss
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

MYWORK_DIR   = r"C:\Users\jaswa\Downloads\Honors\MyWork"
PROPOSED_DIR = os.path.join(MYWORK_DIR, "proposed_method")
BASE_DIR     = os.path.join(MYWORK_DIR, "base_paper")
EXT_DIR      = os.path.join(MYWORK_DIR, "external_benchmark")
PAPER_DIR    = os.path.join(MYWORK_DIR, "paper")
FIG_DIR      = os.path.join(PAPER_DIR, "figures")
MANIFEST     = os.path.join(MYWORK_DIR, "dataset_split_manifest.json")

V3_STD_CSV   = os.path.join(PROPOSED_DIR, "v3_descriptors.csv")
BASE_STD_CSV = os.path.join(BASE_DIR, "base_method_matlab_hashes.csv")
STRICT_JSON  = os.path.join(PROPOSED_DIR, "v3_strict_evaluation_report.json")
ABL_JSON     = os.path.join(PROPOSED_DIR, "v3_ablation_results.json")
SPD_JSON     = os.path.join(PROPOSED_DIR, "v3_speed_benchmark.json")

SEVERE_DIR        = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_severe_test"
V3_SEV_CSV        = os.path.join(EXT_DIR, "ucid_severe_v3_hashes.csv")
BASE_SEV_CSV      = os.path.join(EXT_DIR, "ucid_severe_base_hashes.csv")

COPYDAYS_ORIG     = r"C:\Users\jaswa\Downloads\Honors\dataset\copydays\original"
COPYDAYS_STRONG   = r"C:\Users\jaswa\Downloads\Honors\dataset\copydays\strong"
COPYDAYS_ATK      = r"C:\Users\jaswa\Downloads\Honors\dataset\copydays\attacks_10"
FLOWERS_DIR       = r"C:\Users\jaswa\Downloads\Honors\dataset\oxford_flowers102\jpg"

V3_CD_CSV         = os.path.join(EXT_DIR, "copydays_v3_hashes.csv")
BASE_CD_CSV       = os.path.join(EXT_DIR, "copydays_base_hashes.csv")
V3_FLW_CSV        = os.path.join(EXT_DIR, "flowers_all_v3_hashes.csv")
BASE_FLW_CSV      = os.path.join(EXT_DIR, "flowers_1000_base_hashes.csv")

EXTRA_SEV_CACHE   = os.path.join(EXT_DIR, "extra_baselines_severe.npz")
EXTRA_CD_CACHE    = os.path.join(EXT_DIR, "extra_baselines_copydays_flowers.npz")
OUT_REPORT_JSON   = os.path.join(EXT_DIR, "sota_and_pr_report.json")

ATTACK_CODES = ['SN', 'SPN', 'GC', 'BA', 'CA', 'GLF', 'JC', 'IS', 'WE', 'CO']

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def compute_phash_bits(img_bgr):
    """Computes standard 64-bit DCT perceptual hash (boolean array length 64)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:8, :8].flatten()
    med = np.median(low[1:])  # exclude DC term (0,0)
    return (low > med).astype(np.uint8)


def load_vgg16_gap():
    return tf.keras.applications.VGG16(
        weights='imagenet', include_top=False, pooling='avg', input_shape=(224, 224, 3)
    )


def extract_phash_and_vgg16(paths_and_keys, cache_npz):
    if os.path.exists(cache_npz):
        data = np.load(cache_npz, allow_pickle=False)
        keys = data['keys'].tolist()
        if len(keys) == len(paths_and_keys):
            print(f"Loaded cached VGG16+pHash from {os.path.basename(cache_npz)} ({len(keys)} items)")
            return keys, data['phash'], data['vgg16']

    print(f"Extracting DCT-pHash (64-bit) & VGG16-GAP (512-D) for {len(paths_and_keys)} images...")
    vgg = load_vgg16_gap()
    t0 = time.time()

    keys = []
    phash_list = []
    vgg_list = []

    bs = 64
    n = len(paths_and_keys)
    for start in range(0, n, bs):
        batch = paths_and_keys[start:start + bs]
        imgs_vgg = []
        for path, key in batch:
            bgr = cv2.imread(path)
            if bgr is None:
                raise FileNotFoundError(f"Missing image: {path}")
            keys.append(key)
            phash_list.append(compute_phash_bits(bgr))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            imgs_vgg.append(tf.keras.applications.vgg16.preprocess_input(img224))
        feats = vgg(np.stack(imgs_vgg, axis=0), training=False).numpy().astype(np.float32)
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1.0, norms)
        vgg_list.append(feats / norms)

        done = min(start + bs, n)
        if (done % 1024 == 0) or done == n:
            rate = done / max(time.time() - t0, 1e-6)
            print(f"  [{os.path.basename(cache_npz)}] {done}/{n} ({rate:.1f} img/s)", flush=True)

    phash_arr = np.vstack(phash_list).astype(np.uint8)
    vgg_arr = np.vstack(vgg_list).astype(np.float32)
    np.savez_compressed(cache_npz, keys=np.array(keys), phash=phash_arr, vgg16=vgg_arr)
    print(f"Saved cache: {cache_npz}")
    return keys, phash_arr, vgg_arr


def measure_baseline_latencies(sample_paths):
    """Measures 90-trial single-image extraction latency matching v3_measure_speed.py."""
    print("\nBenchmarking baseline single-image latencies (30 images x 3 repeats, 3 warm-ups)...")
    vgg = load_vgg16_gap()
    sys.path.insert(0, PROPOSED_DIR)
    import proposed_method
    encoder = tf.keras.models.load_model(os.path.join(PROPOSED_DIR, "v3_encoder_model.h5"), compile=False)
    basis = proposed_method.DiscreteOrthogonalMomentBasis(mode='strict_orthonormal')

    def run_trials(fn):
        for p in sample_paths[:3]:
            fn(p)
        times = []
        for p in sample_paths:
            for _ in range(3):
                t0 = time.perf_counter()
                fn(p)
                times.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.mean(times)), 2), round(float(np.std(times)), 2)

    def fn_phash(p):
        bgr = cv2.imread(p)
        _ = compute_phash_bits(bgr)

    def fn_vgg(p):
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        inp = np.expand_dims(tf.keras.applications.vgg16.preprocess_input(img224), axis=0)
        f = vgg(inp, training=False).numpy()[0]
        _ = f / max(np.linalg.norm(f), 1e-9)

    def fn_ae_only(p):
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        g = encoder(np.expand_dims(img224, axis=0), training=False).numpy()[0]
        _ = g / max(np.linalg.norm(g), 1e-9)

    def fn_moments_only(p):
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        gray = cv2.cvtColor(img224, cv2.COLOR_RGB2GRAY)
        loc = proposed_method.extract_multi_orthogonal_moments(gray, basis)
        _ = loc / max(np.linalg.norm(loc), 1e-9)

    def fn_vgg_moments(p):
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img224_u = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        inp = np.expand_dims(tf.keras.applications.vgg16.preprocess_input(img224_u.copy()), axis=0)
        g = vgg(inp, training=False).numpy()[0]
        g /= max(np.linalg.norm(g), 1e-9)
        gray = cv2.cvtColor(img224_u / 255.0, cv2.COLOR_RGB2GRAY)
        loc = proposed_method.extract_multi_orthogonal_moments(gray, basis)
        loc /= max(np.linalg.norm(loc), 1e-9)
        v = np.concatenate([g, loc])
        _ = v / max(np.linalg.norm(v), 1e-9)

    lat = {}
    for name, fn in [
        ('DCT-pHash', fn_phash),
        ('VGG16-GAP', fn_vgg),
        ('Proposed-Global (Conv-AE)', fn_ae_only),
        ('Proposed-Local (Triple Moments)', fn_moments_only),
        ('VGG16-GAP + Triple Moments', fn_vgg_moments),
    ]:
        mean_ms, std_ms = run_trials(fn)
        lat[name] = {'mean_ms': mean_ms, 'std_ms': std_ms}
        print(f"  {name:<33}: {mean_ms:.2f} ± {std_ms:.2f} ms/img")
    return lat


def compute_curve_metrics(pos_scores, neg_scores, higher_is_match=True, discrete_levels=None):
    """
    Computes exact ROC-AUC, EER, PR-AUC (Yu et al. Eq. 22-23), Optimal P=R Intersection,
    and Max-F1 across full pair distributions using vectorized sorted search.
    """
    p = pos_scores.astype(np.float64) if higher_is_match else -pos_scores.astype(np.float64)
    n = neg_scores.astype(np.float64) if higher_is_match else -neg_scores.astype(np.float64)

    p_sorted = np.sort(p)
    n_sorted = np.sort(n)
    num_p = len(p_sorted)
    num_n = len(n_sorted)

    if discrete_levels is not None:
        th = np.sort(np.asarray(discrete_levels, dtype=np.float64))
    else:
        lo = min(float(p_sorted[0]), float(n_sorted[0])) - 1e-6
        hi = max(float(p_sorted[-1]), float(n_sorted[-1])) + 1e-6
        th_lin = np.linspace(lo, hi, 2001)
        th_pos = np.quantile(p_sorted, np.linspace(0.0, 1.0, 1001))
        th_tail = np.quantile(n_sorted, np.linspace(0.95, 1.0, 1501))
        th = np.unique(np.concatenate([th_lin, th_pos, th_tail]))

    tp = (num_p - np.searchsorted(p_sorted, th, side='left')).astype(np.float64)
    fp = (num_n - np.searchsorted(n_sorted, th, side='left')).astype(np.float64)
    tpr = tp / num_p
    fpr = fp / num_n
    fnr = 1.0 - tpr

    # ROC-AUC
    order_roc = np.argsort(fpr)
    fpr_s = fpr[order_roc]
    tpr_s = tpr[order_roc]
    # ensure endpoints (0,0) and (1,1)
    if fpr_s[0] > 0.0:
        fpr_s = np.concatenate([[0.0], fpr_s])
        tpr_s = np.concatenate([[0.0], tpr_s])
    if fpr_s[-1] < 1.0:
        fpr_s = np.concatenate([fpr_s, [1.0]])
        tpr_s = np.concatenate([tpr_s, [1.0]])
    roc_auc = float(np.trapezoid(tpr_s, fpr_s))

    # EER
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer_pct = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0) * 100.0
    eer_tau = float(th[eer_idx] if higher_is_match else -th[eer_idx])

    # PR curve (exclude degenerate th where tp + fp == 0)
    valid = (tp + fp) > 0
    rec_v = tpr[valid]
    prec_v = tp[valid] / (tp[valid] + fp[valid])

    # Order ascending by Recall (and descending threshold order)
    order_pr = np.argsort(rec_v)
    rec_s = rec_v[order_pr]
    prec_s = prec_v[order_pr]
    # Prepend (0, 1.0) for standard PR-AUC
    if len(rec_s) == 0 or rec_s[0] > 0.0:
        rec_s = np.concatenate([[0.0], rec_s])
        prec_s = np.concatenate([[1.0], prec_s])
    prauc = float(np.trapezoid(prec_s, rec_s))

    # Intersection Optimal P=R (like Fig. 13 & Fig. 14 of Yu et al.)
    # Restrict to valid where rec_v > 0 and prec_v > 0
    nz = (rec_v > 0) & (prec_v > 0)
    if np.any(nz):
        th_nz = th[valid][nz]
        r_nz = rec_v[nz]
        p_nz = prec_v[nz]
        diff = p_nz - r_nz
        # Linear interpolation around sign change if present
        cross_idx = np.argmin(np.abs(diff))
        opt_pr_val = float(0.5 * (p_nz[cross_idx] + r_nz[cross_idx])) * 100.0
        opt_tau = float(th_nz[cross_idx] if higher_is_match else -th_nz[cross_idx])
    else:
        opt_pr_val = 0.0
        opt_tau = 0.0

    # Max F1
    f1_v = np.where((prec_v + rec_v) > 0, 2.0 * prec_v * rec_v / (prec_v + rec_v), 0.0)
    best_idx = int(np.argmax(f1_v))
    max_f1 = float(f1_v[best_idx]) * 100.0
    best_prec = float(prec_v[best_idx]) * 100.0
    best_rec = float(rec_v[best_idx]) * 100.0
    best_tau = float(th[valid][best_idx] if higher_is_match else -th[valid][best_idx])

    # Downsample curves for compact plotting (<= 400 points preserving ends)
    def downsample(x, y, k=400):
        if len(x) <= k:
            return x.tolist(), y.tolist()
        idx = np.unique(np.round(np.linspace(0, len(x) - 1, k)).astype(int))
        return x[idx].tolist(), y[idx].tolist()

    fpr_plot, tpr_plot = downsample(fpr_s, tpr_s)
    rec_plot, prec_plot = downsample(rec_s, prec_s)

    return {
        'roc_auc': round(roc_auc, 6),
        'eer_pct': round(eer_pct, 2),
        'eer_tau': round(eer_tau, 4),
        'prauc': round(prauc, 4),
        'opt_pr_pct': round(opt_pr_val, 2),
        'opt_pr_tau': round(opt_tau, 4),
        'max_f1_pct': round(max_f1, 2),
        'max_f1_prec_pct': round(best_prec, 2),
        'max_f1_rec_pct': round(best_rec, 2),
        'max_f1_tau': round(best_tau, 4),
        'roc_curve': (fpr_plot, tpr_plot),
        'pr_curve': (rec_plot, prec_plot),
        'th_sweep_for_plot': (
            (th[valid] if higher_is_match else -th[valid]).tolist(),
            prec_v.tolist(),
            rec_v.tolist(),
        ),
    }


def eval_retrieval_exact(sim_or_dist_mat, q_gt, higher_is_match=True):
    """Exact retrieval accuracy given full (N_q, N_gallery) score matrix."""
    n_q = sim_or_dist_mat.shape[0]
    order = np.argsort(-sim_or_dist_mat, axis=1) if higher_is_match else np.argsort(sim_or_dist_mat, axis=1)
    t1 = t5 = 0
    rr = []
    for i in range(n_q):
        gt = q_gt[i]
        row = order[i]
        if row[0] == gt:
            t1 += 1
        if gt in row[:5]:
            t5 += 1
        pos_hits = np.where(row[:10] == gt)[0]
        rr.append(1.0 / (int(pos_hits[0]) + 1) if len(pos_hits) > 0 else 0.0)
    return round(t1 / n_q * 100.0, 2), round(t5 / n_q * 100.0, 2), round(float(np.mean(rr)), 4)


def run_benchmark_block(name, gallery_feats_dict, query_feats_dict, extra_neg_feats_dict,
                        q_gt, dist_mode_dict, phash_dict=None):
    """
    Evaluates all 7 schemes cleanly on identical positive and negative pairs and gallery rankings.
    extra_neg_feats_dict maps scheme -> (neg_pool_feats for distractors, or None).
    """
    print(f"\n--- Running 7-Scheme Benchmark: {name} ---")
    results = {}

    schemes = [
        'Proposed V3-Bal (Conv-AE + Moments)',
        'Proposed V3 (Raw Concat.)',
        'Proposed-Local (Triple Moments)',
        'VGG16-GAP + Triple Moments',
        'Proposed-Global (Conv-AE)',
        'Yu et al. (2024) Reimpl.',
        'VGG16-GAP',
        'DCT-pHash',
    ]

    for sc in schemes:
        if sc == 'DCT-pHash':
            gal_b, q_b, dist_b = phash_dict
            # Hamming similarity = 1 - hamming / 64
            m_qo = 1.0 - (cdist(q_b, gal_b, metric='hamming'))
            m_oo = 1.0 - (cdist(gal_b, gal_b, metric='hamming'))
            m_q_extra = (1.0 - cdist(q_b, dist_b, metric='hamming')) if dist_b is not None else None
            m_d_extra = (1.0 - cdist(dist_b, dist_b, metric='hamming')) if dist_b is not None else None
            m_do_extra = (1.0 - cdist(dist_b, gal_b, metric='hamming')) if dist_b is not None else None
            higher = True
            disc = np.arange(65, dtype=np.float64) / 64.0
        else:
            gal_f = gallery_feats_dict[sc]
            q_f = query_feats_dict[sc]
            dist_f = extra_neg_feats_dict.get(sc, None) if extra_neg_feats_dict else None
            metric = dist_mode_dict[sc]
            higher = (metric == 'IP')
            if higher:
                m_qo = q_f @ gal_f.T
                m_oo = gal_f @ gal_f.T
                m_q_extra = (q_f @ dist_f.T) if dist_f is not None else None
                m_d_extra = (dist_f @ dist_f.T) if dist_f is not None else None
                m_do_extra = (dist_f @ gal_f.T) if dist_f is not None else None
            else:
                m_qo = cdist(q_f, gal_f, metric='euclidean').astype(np.float32)
                m_oo = cdist(gal_f, gal_f, metric='euclidean').astype(np.float32)
                m_q_extra = cdist(q_f, dist_f, metric='euclidean').astype(np.float32) if dist_f is not None else None
                m_d_extra = cdist(dist_f, dist_f, metric='euclidean').astype(np.float32) if dist_f is not None else None
                m_do_extra = cdist(dist_f, gal_f, metric='euclidean').astype(np.float32) if dist_f is not None else None
            disc = None

        r_idx = np.arange(len(q_gt))
        mask = np.zeros_like(m_qo, dtype=bool)
        mask[r_idx, q_gt] = True
        pos = m_qo[r_idx, q_gt]

        ti_o, tj_o = np.triu_indices(m_oo.shape[0], k=1)
        neg_parts = [m_qo[~mask], m_oo[ti_o, tj_o]]
        if m_q_extra is not None:
            ti_d, tj_d = np.triu_indices(m_d_extra.shape[0], k=1)
            neg_parts.extend([m_q_extra.ravel(), m_d_extra[ti_d, tj_d], m_do_extra.ravel()])
        neg = np.concatenate(neg_parts)

        # Gallery search matrix (gallery + distractors if any)
        full_mat = np.hstack([m_qo, m_q_extra]) if m_q_extra is not None else m_qo
        top1, top5, mrr = eval_retrieval_exact(full_mat, q_gt, higher_is_match=higher)

        cm = compute_curve_metrics(pos, neg, higher_is_match=higher, discrete_levels=disc)
        cm['top1_pct'] = top1
        cm['top5_pct'] = top5
        cm['mrr'] = mrr
        cm['pos_count'] = int(len(pos))
        cm['neg_count'] = int(len(neg))
        results[sc] = cm
        print(f"  {sc:<32} | AUC={cm['roc_auc']:.4f} | PRAUC={cm['prauc']:.4f} | OptP/R={cm['opt_pr_pct']:>5.2f}% | MaxF1={cm['max_f1_pct']:>5.2f}% | Top1={top1:>5.2f}% | MRR={mrr:.4f}")

    return results


def stream_standard_ucid_test(test_ids):
    """Streams ONLY the 268 held-out test IDs from the 3.93 GB v3_descriptors.csv."""
    print("\nStreaming held-out Standard UCID test descriptors for Fig. 3 & Fig. 4...")
    t0 = time.time()
    test_names = []
    test_rows = []
    with open(V3_STD_CSV, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            fn = row[0]
            if fn.split('_')[0] in test_ids:
                test_names.append(fn)
                test_rows.append(np.array(row[1:], dtype=np.float32))
    feats = np.vstack(test_rows)
    faiss.normalize_L2(feats)
    print(f"  Streamed {len(test_names):,} held-out Standard UCID vectors in {time.time() - t0:.1f}s")

    name_to_idx = {n: i for i, n in enumerate(test_names)}
    origs = sorted([n for n in test_names if n.endswith('_original.tif')], key=lambda x: int(x.split('_')[0]))
    orig_col = {n.split('_')[0]: i for i, n in enumerate(origs)}
    v_o = np.ascontiguousarray([feats[name_to_idx[n]] for n in origs])

    # Parse per-attack per-parameter positive similarities
    param_sims = {a: {} for a in ATTACK_CODES}
    pos_all = []
    q_indices = []
    q_cols = []
    for n in test_names:
        if n.endswith('_original.tif'):
            continue
        stem = os.path.splitext(n)[0]
        parts = stem.split('_')
        bid, atk, pval = parts[0], parts[1], parts[2]
        if bid in orig_col and atk in ATTACK_CODES:
            oi = orig_col[bid]
            qi = name_to_idx[n]
            sim = float(np.dot(feats[qi], v_o[oi]))
            param_sims[atk].setdefault(pval, []).append(sim)
            pos_all.append(sim)
            q_indices.append(qi)
            q_cols.append(oi)

    # Also compute exact cross-identity negative pairs (5.33M) for Fig. 4 & V3-Bal standard UCID
    g_std = feats[:, :256].copy(); faiss.normalize_L2(g_std)
    l_std = feats[:, 256:].copy(); faiss.normalize_L2(l_std)
    bal_std = np.hstack([g_std, l_std]).astype(np.float32); faiss.normalize_L2(bal_std)

    orig_indices = [name_to_idx[n] for n in origs]
    v_q = feats[q_indices]
    sim_mat = v_q @ v_o.T
    mask = np.zeros_like(sim_mat, dtype=bool)
    mask[np.arange(len(q_cols)), q_cols] = True
    neg_q = sim_mat[~mask]
    ti, tj = np.triu_indices(len(v_o), k=1)
    neg_o = (v_o @ v_o.T)[ti, tj]
    neg_all = np.concatenate([neg_q, neg_o])

    b_o = bal_std[orig_indices]
    b_q = bal_std[q_indices]
    b_mat = b_q @ b_o.T
    b_pos = b_mat[np.arange(len(q_cols)), q_cols]
    b_neg = np.concatenate([b_mat[~mask], (b_o @ b_o.T)[ti, tj]])
    v3_bal_std_cm = compute_curve_metrics(b_pos, b_neg, True)
    bt1, bt5, bmrr = eval_retrieval_exact(b_mat, np.array(q_cols, dtype=np.int32), True)
    v3_bal_std_summary = {
        'roc_auc': v3_bal_std_cm['roc_auc'],
        'eer_pct': v3_bal_std_cm['eer_pct'],
        'prauc': v3_bal_std_cm['prauc'],
        'opt_pr_pct': v3_bal_std_cm['opt_pr_pct'],
        'max_f1_pct': v3_bal_std_cm['max_f1_pct'],
        'top1_268_pct': bt1,
        'top5_268_pct': bt5,
        'mrr_268': bmrr,
    }
    print(f"  Standard UCID V3-Bal: AUC={v3_bal_std_summary['roc_auc']} EER={v3_bal_std_summary['eer_pct']}% PRAUC={v3_bal_std_summary['prauc']} OptPR={v3_bal_std_summary['opt_pr_pct']}% MaxF1={v3_bal_std_summary['max_f1_pct']}% Top1={bt1}%")

    # Per-parameter curve dictionary sorted numerically
    param_curves = {}
    for atk in ATTACK_CODES:
        items = []
        for k, vals in param_sims[atk].items():
            items.append((float(k), k, float(np.mean(vals)), float(np.std(vals))))
        items.sort(key=lambda x: x[0])
        param_curves[atk] = items

    return np.array(pos_all, dtype=np.float32), neg_all, param_curves, v3_bal_std_summary


def make_figures(pos_std, neg_std, param_curves, sev_res, cd_res, cd_orig_count, test_ids):
    os.makedirs(FIG_DIR, exist_ok=True)
    print("\nGenerating publication figures in", FIG_DIR, "...")

    # 1. Fig 1: Visual Sample Strip (matching Fig. 1 of Yu et al.)
    pick_id = str(sorted([int(x) for x in test_ids])[10])  # deterministic held-out ID
    samples = [
        (f"{pick_id}_original.tif", "(a) Original"),
        (f"{pick_id}_SN_0.15.tif", "(b) Speckle ($\\sigma^2{=}0.15$)"),
        (f"{pick_id}_JC_5.tif", "(c) JPEG ($Q{=}5$)"),
        (f"{pick_id}_WE_0.45.tif", "(d) Watermark ($\\alpha{=}0.45$)"),
        (f"{pick_id}_CO_m8.tif", "(e) Rot+Crop ($-8^\\circ$)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(10.5, 2.2))
    for ax, (fn, title) in zip(axes, samples):
        img = cv2.cvtColor(cv2.imread(os.path.join(SEVERE_DIR, fn)), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(title, fontsize=8.5, pad=4)
        ax.axis('off')
    plt.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG_DIR, "fig1_attack_examples.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig1_attack_examples.png"))
    plt.close(fig)

    # 2. Fig 3: 10-Attack Parameter Robustness Curves on Held-Out Standard UCID (mirroring Fig. 7 of Yu et al.)
    fig, axes = plt.subplots(2, 5, figsize=(11.5, 4.3), sharey=False)
    labels_x = {
        'SN': 'Variance', 'SPN': 'Density', 'GC': r'$\gamma$', 'BA': 'Magnitude',
        'CA': 'Magnitude', 'GLF': r'Std. dev. $\sigma$', 'JC': 'Quality factor',
        'IS': 'Scale ratio', 'WE': 'Strength', 'CO': 'Angle (deg)'
    }
    for ax, atk in zip(axes.flat, ATTACK_CODES):
        items = param_curves[atk]
        xs = [it[0] for it in items]
        ys = [it[2] for it in items]
        ax.plot(xs, ys, '-o', color='#0072B2', markersize=3.2, linewidth=1.3, label='Mean Cosine Sim.')
        ax.axhline(0.54, color='#D55E00', linestyle='--', linewidth=0.9, label=r'$\tau^* = 0.54$')
        ax.set_title(f"{atk}", fontsize=9, fontweight='bold', pad=3)
        ax.set_xlabel(labels_x[atk], fontsize=8)
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.set_ylim(0.55 if atk == 'CO' else 0.90, 1.01)
        if atk in ('SN', 'SPN'):
            ax.set_xticks([0.002, 0.006, 0.010])
        if atk in ('SN', 'GLF'):
            ax.set_ylabel('Cosine Sim.', fontsize=8.5)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.0, w_pad=0.8)
    fig.savefig(os.path.join(FIG_DIR, "fig3_robustness_curves.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig3_robustness_curves.png"))
    plt.close(fig)

    # 3. Fig 4: Similarity Distribution Histogram (mirroring Fig. 8 of Yu et al.)
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    bins = np.linspace(-0.2, 1.0, 65)
    ax.hist(neg_std, bins=bins, density=True, alpha=0.65, color='#377eb8', label='Unrelated Cross-ID Pairs (5.33M)')
    ax.hist(pos_std, bins=bins, density=True, alpha=0.70, color='#e41a1c', label='Manipulated Copies (19,832)')
    ax.axvline(0.54, color='black', linestyle='--', linewidth=1.2, label=r'Operating Threshold $\tau^* = 0.54$')
    ax.axvline(0.70, color='#4daf4a', linestyle='-.', linewidth=1.1, label=r'Strict Threshold $\tau = 0.70$')
    ax.set_yscale('log')
    ax.set_xlabel('Hybrid Cosine Similarity')
    ax.set_ylabel('Normalized Pair Density (Log Scale)')
    ax.set_title('Copy vs. Non-Copy Similarity Distribution (UCID Standard Test)')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper center', fontsize=7.5, framealpha=0.92)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_score_distribution.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig4_score_distribution.png"))
    plt.close(fig)

    # Palette for 8 schemes
    styles = {
        'Proposed V3-Bal (Conv-AE + Moments)': ('#d62728', '-',  1.9, 'Proposed V3-Bal (3,196-D)'),
        'Proposed V3 (Raw Concat.)':           ('#e377c2', '--', 1.3, 'Proposed V3 Raw (3,196-D)'),
        'Proposed-Local (Triple Moments)':     ('#ff7f0e', '--', 1.2, 'Proposed-Local (Moments, 2,940-D)'),
        'VGG16-GAP + Triple Moments':          ('#9467bd', '-.', 1.5, 'VGG16-GAP + Moments (3,452-D)'),
        'Proposed-Global (Conv-AE)':           ('#2ca02c', ':',  1.5, 'Proposed-Global (Conv-AE, 256-D)'),
        'Yu et al. (2024) Reimpl.':            ('#1f77b4', '-',  1.3, 'Yu et al. Reimpl. (56-D)'),
        'VGG16-GAP':                           ('#8c564b', '--', 1.1, 'VGG16-GAP (512-D)'),
        'DCT-pHash':                           ('#7f7f7f', ':',  1.2, 'DCT-pHash (64-bit)'),
    }

    # 4. Fig 5: ROC Curves Comparison with Zoomed Inset (mirroring Fig. 11 of Yu et al.)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.22, wspace=0.18)
    for ax, res, title in [
        (axes[0], sev_res, '(a) Severe-Intensity 10-Attack UCID (1.47M Negatives)'),
        (axes[1], cd_res,  '(b) Zero-Shot INRIA Copydays + 1k Flowers (2.75M Negatives)'),
    ]:
        for sc, (col, ls, lw, lbl) in styles.items():
            fpr_p, tpr_p = res[sc]['roc_curve']
            ax.plot(fpr_p, tpr_p, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AUC={res[sc]['roc_auc']:.4f})")
        ax.set_xlabel('False Positive Rate (FPR)')
        ax.set_ylabel('True Positive Rate (TPR)')
        ax.set_title(title, fontsize=9.5)
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)

        # Zoomed upper-left inset (just like Fig. 11 in Yu et al.)
        axins = inset_axes(ax, width="46%", height="46%", loc='lower right', borderpad=1.6)
        for sc, (col, ls, lw, _) in styles.items():
            fpr_p, tpr_p = res[sc]['roc_curve']
            axins.plot(fpr_p, tpr_p, color=col, linestyle=ls, linewidth=lw)
        axins.set_xlim(-0.002, 0.08)
        axins.set_ylim(0.55 if res is sev_res else 0.70, 1.005)
        axins.grid(True, linestyle=':', alpha=0.45)
        axins.tick_params(labelsize=7)
        mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="0.45", lw=0.7)

    handles, _ = axes[0].get_legend_handles_labels()
    clean_labels = [styles[sc][3] for sc in styles]
    fig.legend(handles, clean_labels, loc='lower center', ncol=4, fontsize=7.6, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.savefig(os.path.join(FIG_DIR, "fig5_roc_comparison.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig5_roc_comparison.png"))
    plt.close(fig)

    # 5. Fig 6: P-R Curve (Fig. 12 style) + Precision/Recall vs Threshold Intersection (Fig. 13 style)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax0, ax1 = axes[0], axes[1]
    for sc, (col, ls, lw, lbl) in styles.items():
        rec_p, prec_p = cd_res[sc]['pr_curve']
        short = sc.split(' (')[0]
        ax0.plot(rec_p, prec_p, color=col, linestyle=ls, linewidth=lw, label=f"{short} ({cd_res[sc]['prauc']:.4f})")
    ax0.set_xlabel('Recall ($W_r$)')
    ax0.set_ylabel('Precision ($W_p$)')
    ax0.set_title('(a) Precision–Recall Curves (Copydays + 1k Flowers)', fontsize=9.5)
    ax0.set_xlim(0.0, 1.02)
    ax0.set_ylim(0.0, 1.03)
    ax0.grid(True, linestyle=':', alpha=0.5)
    ax0.legend(loc='lower left', fontsize=7.1, framealpha=0.92)

    # Right panel: Threshold intersection for Proposed V3-Bal on Copydays Combined & Severe UCID
    v3k = 'Proposed V3-Bal (Conv-AE + Moments)'
    th_c, prec_c, rec_c = cd_res[v3k]['th_sweep_for_plot']
    th_s, prec_s, rec_s = sev_res[v3k]['th_sweep_for_plot']
    ax1.plot(th_c, prec_c, '-', color='#1f77b4', linewidth=1.6, label='Copydays+Flowers Precision')
    ax1.plot(th_c, rec_c,  '--', color='#d62728', linewidth=1.6, label='Copydays+Flowers Recall')
    ax1.plot(th_s, prec_s, ':', color='#2ca02c', linewidth=1.5, label='Severe UCID Precision')
    ax1.plot(th_s, rec_s,  '-.', color='#ff7f0e', linewidth=1.5, label='Severe UCID Recall')
    opt_tau_c = cd_res[v3k]['opt_pr_tau']
    opt_tau_s = sev_res[v3k]['opt_pr_tau']
    ax1.axvline(opt_tau_c, color='#1f77b4', alpha=0.4, linestyle=':')
    ax1.axvline(opt_tau_s, color='#2ca02c', alpha=0.4, linestyle=':')
    ax1.set_xlabel(r'Cosine Similarity Threshold ($\tau$)')
    ax1.set_ylabel('Precision / Recall')
    ax1.set_title(r'(b) Precision & Recall vs. Threshold $\tau$ (Proposed V3-Bal)', fontsize=9.5)
    ax1.set_xlim(0.20, 0.98)
    ax1.set_ylim(0.0, 1.03)
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.legend(loc='lower left', fontsize=7.3, framealpha=0.92)

    plt.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG_DIR, "fig6_pr_and_threshold_curves.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig6_pr_and_threshold_curves.png"))
    plt.close(fig)

    # 6. Fig 7: Grouped Bar Chart of PRAUC & Optimal P/R (mirroring Fig. 14 of Yu et al.)
    order_bars = [
        ('Yu et al. (2024) Reimpl.', 'Yu et al.\nReimpl.'),
        ('VGG16-GAP', 'VGG16-\nGAP'),
        ('Proposed-Global (Conv-AE)', 'Conv-AE\nOnly'),
        ('Proposed-Local (Triple Moments)', 'Triple\nMoments'),
        ('DCT-pHash', 'DCT-\npHash'),
        ('Proposed V3-Bal (Conv-AE + Moments)', 'Proposed\nV3-Bal'),
        ('VGG16-GAP + Triple Moments', 'VGG16+\nMoments'),
    ]
    x = np.arange(len(order_bars))
    w = 0.27
    fig, ax = plt.subplots(figsize=(9.8, 3.6))
    b1 = [cd_res[k]['prauc'] for k, _ in order_bars]
    b2 = [cd_res[k]['opt_pr_pct'] / 100.0 for k, _ in order_bars]
    b3 = [sev_res[k]['prauc'] for k, _ in order_bars]
    ax.bar(x - w, b1, w, label='Copydays+Flowers PRAUC', color='#4e79a7')
    ax.bar(x,     b2, w, label='Copydays+Flowers Opt P/R', color='#59a14f')
    ax.bar(x + w, b3, w, label='Severe UCID PRAUC', color='#e15759')
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order_bars], fontsize=8)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel('Score (0 – 1)')
    ax.set_title('Copy Detection Performance Comparison Across Evaluated Schemes (Zero-Shot & Severe Benchmarks)', pad=22)
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)
    for bars in [ax.containers[0], ax.containers[1], ax.containers[2]]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha='center', va='bottom', fontsize=6.8, rotation=90)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), fontsize=8.0, ncol=3, frameon=False)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig7_prauc_bar_comparison.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig7_prauc_bar_comparison.png"))
    plt.close(fig)
    print("All figures generated cleanly!")


def main():
    print("=" * 90)
    print("BUILDING BASE-PAPER STYLE MULTI-SCHEME COMPARISONS, PR CURVES & FIGURES")
    print("=" * 90)
    with open(MANIFEST, 'r') as f:
        test_ids = set(str(x) for x in json.load(f)['test_ids'])

    # ---------------- 1. Load Severe UCID Cached Features ----------------
    v3_sev_df = pd.read_csv(V3_SEV_CSV)
    b_sev_df  = pd.read_csv(BASE_SEV_CSV)

    v3_sev_names = v3_sev_df.iloc[:, 0].tolist()
    v3_sev_raw   = np.ascontiguousarray(v3_sev_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    faiss.normalize_L2(v3_sev_raw)
    # Exact slices renormalized
    ae_sev_raw = np.ascontiguousarray(v3_sev_raw[:, :256])
    faiss.normalize_L2(ae_sev_raw)
    loc_sev_raw = np.ascontiguousarray(v3_sev_raw[:, 256:])
    faiss.normalize_L2(loc_sev_raw)

    b_sev_names = b_sev_df.iloc[:, 0].tolist()
    b_sev_raw   = np.ascontiguousarray(b_sev_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    b_sev_map   = {n: i for i, n in enumerate(b_sev_names)}
    v3_sev_map  = {n: i for i, n in enumerate(v3_sev_names)}

    sev_common = sorted([n for n in v3_sev_names if n in b_sev_map])
    sev_items = [(os.path.join(SEVERE_DIR, n), n) for n in sev_common]
    ext_keys, phash_sev_arr, vgg_sev_arr = extract_phash_and_vgg16(sev_items, EXTRA_SEV_CACHE)
    ext_sev_map = {k: i for i, k in enumerate(ext_keys)}

    origs_sev = sorted([n for n in sev_common if n.endswith('_original.tif')], key=lambda x: int(x.split('_')[0]))
    orig_col_sev = {n.split('_')[0]: i for i, n in enumerate(origs_sev)}
    q_sev_names, q_sev_gt = [], []
    for n in sev_common:
        if n.endswith('_original.tif'):
            continue
        bid, atk = n.split('_')[0], n.split('_')[1]
        if bid in orig_col_sev and atk in ATTACK_CODES:
            q_sev_names.append(n)
            q_sev_gt.append(orig_col_sev[bid])
    q_sev_gt = np.array(q_sev_gt, dtype=np.int32)

    def gather(names, mat, idx_map, normalize=False):
        arr = np.ascontiguousarray([mat[idx_map[n]] for n in names], dtype=np.float32)
        if normalize:
            faiss.normalize_L2(arr)
        return arr

    # Build Branch-Balanced V3-Bal (equal energy Conv-AE + Triple Moments) and VGG16-GAP + Triple Moments
    v3_bal_sev_raw = np.hstack([ae_sev_raw, loc_sev_raw]).astype(np.float32)
    faiss.normalize_L2(v3_bal_sev_raw)
    vgg_mom_sev_o = np.hstack([gather(origs_sev, vgg_sev_arr, ext_sev_map), gather(origs_sev, loc_sev_raw, v3_sev_map)])
    faiss.normalize_L2(vgg_mom_sev_o)
    vgg_mom_sev_q = np.hstack([gather(q_sev_names, vgg_sev_arr, ext_sev_map), gather(q_sev_names, loc_sev_raw, v3_sev_map)])
    faiss.normalize_L2(vgg_mom_sev_q)

    sev_gal = {
        'Proposed V3-Bal (Conv-AE + Moments)': gather(origs_sev, v3_bal_sev_raw, v3_sev_map),
        'Proposed V3 (Raw Concat.)':           gather(origs_sev, v3_sev_raw, v3_sev_map),
        'Proposed-Local (Triple Moments)':     gather(origs_sev, loc_sev_raw, v3_sev_map),
        'VGG16-GAP + Triple Moments':          vgg_mom_sev_o,
        'Proposed-Global (Conv-AE)':           gather(origs_sev, ae_sev_raw, v3_sev_map),
        'Yu et al. (2024) Reimpl.':            gather(origs_sev, b_sev_raw, b_sev_map),
        'VGG16-GAP':                           gather(origs_sev, vgg_sev_arr, ext_sev_map),
    }
    sev_q = {
        'Proposed V3-Bal (Conv-AE + Moments)': gather(q_sev_names, v3_bal_sev_raw, v3_sev_map),
        'Proposed V3 (Raw Concat.)':           gather(q_sev_names, v3_sev_raw, v3_sev_map),
        'Proposed-Local (Triple Moments)':     gather(q_sev_names, loc_sev_raw, v3_sev_map),
        'VGG16-GAP + Triple Moments':          vgg_mom_sev_q,
        'Proposed-Global (Conv-AE)':           gather(q_sev_names, ae_sev_raw, v3_sev_map),
        'Yu et al. (2024) Reimpl.':            gather(q_sev_names, b_sev_raw, b_sev_map),
        'VGG16-GAP':                           gather(q_sev_names, vgg_sev_arr, ext_sev_map),
    }
    dist_modes = {
        'Proposed V3-Bal (Conv-AE + Moments)': 'IP',
        'Proposed V3 (Raw Concat.)': 'IP',
        'Proposed-Local (Triple Moments)': 'IP',
        'VGG16-GAP + Triple Moments': 'IP',
        'Proposed-Global (Conv-AE)': 'IP',
        'Yu et al. (2024) Reimpl.': 'L2',
        'VGG16-GAP': 'IP'
    }
    ph_sev = (
        np.vstack([phash_sev_arr[ext_sev_map[n]] for n in origs_sev]),
        np.vstack([phash_sev_arr[ext_sev_map[n]] for n in q_sev_names]),
        None
    )
    sev_res = run_benchmark_block("Severe UCID (5,360 queries)", sev_gal, sev_q, None, q_sev_gt, dist_modes, ph_sev)

    # ---------------- 2. Load Copydays + 1k Oxford Flowers ----------------
    path_lookup = {}
    for r, _, fs in os.walk(COPYDAYS_ORIG):
        for f in fs:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                path_lookup[f"orig/{f}"] = os.path.join(r, f)
    for r, _, fs in os.walk(COPYDAYS_STRONG):
        for f in fs:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                path_lookup[f"strong/{f}"] = os.path.join(r, f)
    for f in os.listdir(COPYDAYS_ATK):
        if f.lower().endswith('.jpg'):
            path_lookup[f"atk/{f}"] = os.path.join(COPYDAYS_ATK, f)
    for f in os.listdir(FLOWERS_DIR):
        if f.lower().endswith('.jpg'):
            path_lookup[f"flower/{f}"] = os.path.join(FLOWERS_DIR, f)

    v3_cd_df  = pd.read_csv(V3_CD_CSV)
    b_cd_df   = pd.read_csv(BASE_CD_CSV)
    v3_fl_df  = pd.read_csv(V3_FLW_CSV)
    b_fl_df   = pd.read_csv(BASE_FLW_CSV)

    v3_cd_names = v3_cd_df.iloc[:, 0].tolist()
    v3_cd_raw   = np.ascontiguousarray(v3_cd_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    faiss.normalize_L2(v3_cd_raw)
    ae_cd_raw = np.ascontiguousarray(v3_cd_raw[:, :256]); faiss.normalize_L2(ae_cd_raw)
    loc_cd_raw = np.ascontiguousarray(v3_cd_raw[:, 256:]); faiss.normalize_L2(loc_cd_raw)
    v3_cd_map = {n: i for i, n in enumerate(v3_cd_names)}

    b_cd_names = b_cd_df.iloc[:, 0].tolist()
    b_cd_raw   = np.ascontiguousarray(b_cd_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    b_cd_map   = {n: i for i, n in enumerate(b_cd_names)}

    v3_fl_names = v3_fl_df.iloc[:, 0].tolist()
    v3_fl_raw   = np.ascontiguousarray(v3_fl_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    faiss.normalize_L2(v3_fl_raw)
    ae_fl_raw = np.ascontiguousarray(v3_fl_raw[:, :256]); faiss.normalize_L2(ae_fl_raw)
    loc_fl_raw = np.ascontiguousarray(v3_fl_raw[:, 256:]); faiss.normalize_L2(loc_fl_raw)
    v3_fl_map = {n: i for i, n in enumerate(v3_fl_names)}

    b_fl_names = b_fl_df.iloc[:, 0].tolist()
    b_fl_raw   = np.ascontiguousarray(b_fl_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    b_fl_map   = {n: i for i, n in enumerate(b_fl_names)}

    orig_keys_cd = sorted([k for k in v3_cd_map if k.startswith('orig/') and k in b_cd_map])
    orig_bids_cd = [os.path.basename(k)[:4] for k in orig_keys_cd]
    bid_to_col_cd = {b: i for i, b in enumerate(orig_bids_cd)}

    strong_keys_cd = sorted([k for k in v3_cd_map if k.startswith('strong/') and k in b_cd_map])
    atk_keys_cd    = sorted([k for k in v3_cd_map if k.startswith('atk/') and k in b_cd_map])
    q_keys_cd      = strong_keys_cd + atk_keys_cd
    q_gt_cd        = np.array([
        bid_to_col_cd[os.path.basename(k)[:4] if k.startswith('strong/') else os.path.basename(k).split('_')[0]]
        for k in q_keys_cd
    ], dtype=np.int32)
    fl1k_keys      = [k for k in b_fl_names if k in v3_fl_map]

    cd_all_items = [(path_lookup[k], k) for k in (orig_keys_cd + q_keys_cd + fl1k_keys)]
    ext_cd_keys, phash_cd_arr, vgg_cd_arr = extract_phash_and_vgg16(cd_all_items, EXTRA_CD_CACHE)
    ext_cd_map = {k: i for i, k in enumerate(ext_cd_keys)}

    v3_bal_cd_raw = np.hstack([ae_cd_raw, loc_cd_raw]).astype(np.float32); faiss.normalize_L2(v3_bal_cd_raw)
    v3_bal_fl_raw = np.hstack([ae_fl_raw, loc_fl_raw]).astype(np.float32); faiss.normalize_L2(v3_bal_fl_raw)

    vgg_mom_cd_o = np.hstack([gather(orig_keys_cd, vgg_cd_arr, ext_cd_map), gather(orig_keys_cd, loc_cd_raw, v3_cd_map)])
    faiss.normalize_L2(vgg_mom_cd_o)
    vgg_mom_cd_q = np.hstack([gather(q_keys_cd, vgg_cd_arr, ext_cd_map), gather(q_keys_cd, loc_cd_raw, v3_cd_map)])
    faiss.normalize_L2(vgg_mom_cd_q)
    vgg_mom_cd_f = np.hstack([gather(fl1k_keys, vgg_cd_arr, ext_cd_map), gather(fl1k_keys, loc_fl_raw, v3_fl_map)])
    faiss.normalize_L2(vgg_mom_cd_f)

    cd_gal = {
        'Proposed V3-Bal (Conv-AE + Moments)': gather(orig_keys_cd, v3_bal_cd_raw, v3_cd_map),
        'Proposed V3 (Raw Concat.)':           gather(orig_keys_cd, v3_cd_raw, v3_cd_map),
        'Proposed-Local (Triple Moments)':     gather(orig_keys_cd, loc_cd_raw, v3_cd_map),
        'VGG16-GAP + Triple Moments':          vgg_mom_cd_o,
        'Proposed-Global (Conv-AE)':           gather(orig_keys_cd, ae_cd_raw, v3_cd_map),
        'Yu et al. (2024) Reimpl.':            gather(orig_keys_cd, b_cd_raw, b_cd_map),
        'VGG16-GAP':                           gather(orig_keys_cd, vgg_cd_arr, ext_cd_map),
    }
    cd_q = {
        'Proposed V3-Bal (Conv-AE + Moments)': gather(q_keys_cd, v3_bal_cd_raw, v3_cd_map),
        'Proposed V3 (Raw Concat.)':           gather(q_keys_cd, v3_cd_raw, v3_cd_map),
        'Proposed-Local (Triple Moments)':     gather(q_keys_cd, loc_cd_raw, v3_cd_map),
        'VGG16-GAP + Triple Moments':          vgg_mom_cd_q,
        'Proposed-Global (Conv-AE)':           gather(q_keys_cd, ae_cd_raw, v3_cd_map),
        'Yu et al. (2024) Reimpl.':            gather(q_keys_cd, b_cd_raw, b_cd_map),
        'VGG16-GAP':                           gather(q_keys_cd, vgg_cd_arr, ext_cd_map),
    }
    cd_fl = {
        'Proposed V3-Bal (Conv-AE + Moments)': gather(fl1k_keys, v3_bal_fl_raw, v3_fl_map),
        'Proposed V3 (Raw Concat.)':           gather(fl1k_keys, v3_fl_raw, v3_fl_map),
        'Proposed-Local (Triple Moments)':     gather(fl1k_keys, loc_fl_raw, v3_fl_map),
        'VGG16-GAP + Triple Moments':          vgg_mom_cd_f,
        'Proposed-Global (Conv-AE)':           gather(fl1k_keys, ae_fl_raw, v3_fl_map),
        'Yu et al. (2024) Reimpl.':            gather(fl1k_keys, b_fl_raw, b_fl_map),
        'VGG16-GAP':                           gather(fl1k_keys, vgg_cd_arr, ext_cd_map),
    }
    ph_cd = (
        np.vstack([phash_cd_arr[ext_cd_map[k]] for k in orig_keys_cd]),
        np.vstack([phash_cd_arr[ext_cd_map[k]] for k in q_keys_cd]),
        np.vstack([phash_cd_arr[ext_cd_map[k]] for k in fl1k_keys]),
    )
    cd_res = run_benchmark_block("Copydays Combined + 1k Flowers (1,799 queries, 2.75M neg)", cd_gal, cd_q, cd_fl, q_gt_cd, dist_modes, ph_cd)

    # Full 8,189 Flowers retrieval check for Proposed V3-Bal (G=8,346)
    gal_8346 = np.vstack([cd_gal['Proposed V3-Bal (Conv-AE + Moments)'], v3_bal_fl_raw])
    idx8346 = faiss.IndexFlatIP(gal_8346.shape[1]); idx8346.add(gal_8346)
    _, rk8346 = idx8346.search(cd_q['Proposed V3-Bal (Conv-AE + Moments)'], 10)
    t1_b = sum(1 for i, g in enumerate(q_gt_cd) if rk8346[i, 0] == g) / len(q_gt_cd) * 100.0
    mrr_b = np.mean([1.0 / (rk8346[i].tolist().index(g) + 1) if g in rk8346[i].tolist() else 0.0 for i, g in enumerate(q_gt_cd)])
    print(f"  Proposed V3-Bal Copydays Combined + ALL 8,189 Flowers (G=8,346): Top1={t1_b:.2f}%, MRR={mrr_b:.4f}")

    # ---------------- 3. Reuse/Compute Latencies ----------------
    lat = measure_baseline_latencies([p for p, _ in sev_items[:30]])

    # ---------------- 4. Stream Held-Out Standard UCID for Fig. 3, Fig. 4 & V3-Bal ----------------
    pos_std, neg_std, param_curves, v3_bal_std = stream_standard_ucid_test(test_ids)

    # ---------------- 5. Generate All Figures ----------------
    make_figures(pos_std, neg_std, param_curves, sev_res, cd_res, len(orig_keys_cd), test_ids)

    # Save compact JSON report (strip verbose curve arrays)
    def slim(d):
        out = {}
        for k, v in d.items():
            out[k] = {kk: vv for kk, vv in v.items() if kk not in ('roc_curve', 'pr_curve', 'th_sweep_for_plot')}
        return out

    with open(OUT_REPORT_JSON, 'w') as f:
        json.dump({
            'standard_ucid_v3_bal': v3_bal_std,
            'copydays_8346_v3_bal': {'top1_pct': round(t1_b, 2), 'mrr': round(float(mrr_b), 4)},
            'severe_ucid_multi_scheme': slim(sev_res),
            'copydays_flowers_multi_scheme': slim(cd_res),
            'latencies_ms': lat,
        }, f, indent=2)
    print(f"\nSaved complete SOTA & PR report to: {OUT_REPORT_JSON}")


if __name__ == '__main__':
    main()
