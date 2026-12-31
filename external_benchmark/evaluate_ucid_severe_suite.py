r"""
Experiment A: Severe-Intensity 10-Attack UCID Benchmark (Held-Out Test Identities Only)
Tests all 10 standard distortion families at realistic heavy severities (beyond the mild
parameters of Yu et al. Section 4.1) strictly on the 268 held-out test IDs
(268 originals + 5,360 severe queries across 20 distortion settings = 5,628 images).

Evaluates BOTH Proposed V3 (v3_encoder_model.h5) and Base Paper Reimplementation
with cross-identity negative pairs (1,466,898 negatives), ROC-AUC, EER, Precision, F1,
and per-attack breakdown.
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

MYWORK_DIR    = r"C:\Users\jaswa\Downloads\Honors\MyWork"
PROPOSED_DIR  = os.path.join(MYWORK_DIR, "proposed_method")
BASE_DIR      = os.path.join(MYWORK_DIR, "base_paper")
EXT_DIR       = os.path.join(MYWORK_DIR, "external_benchmark")
ORIG_DIR      = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_original"
SEVERE_DIR    = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_severe_test"
MANIFEST_PATH = os.path.join(MYWORK_DIR, "dataset_split_manifest.json")

V3_MODEL_PATH  = os.path.join(PROPOSED_DIR, "v3_encoder_model.h5")
V3_CACHE_CSV   = os.path.join(EXT_DIR, "ucid_severe_v3_hashes.csv")
BASE_CACHE_CSV = os.path.join(EXT_DIR, "ucid_severe_base_hashes.csv")
OUT_JSON       = os.path.join(EXT_DIR, "ucid_severe_report.json")

ATTACK_CODES = ['SN', 'SPN', 'GC', 'BA', 'CA', 'GLF', 'JC', 'IS', 'WE', 'CO']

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


def generate_severe_dataset(test_ids):
    os.makedirs(SEVERE_DIR, exist_ok=True)
    rng = np.random.default_rng(42)

    sorted_ids = sorted(list(test_ids), key=lambda x: int(x))
    last_expected = os.path.join(SEVERE_DIR, f"{sorted_ids[-1]}_CO_m8.tif")
    if os.path.exists(last_expected):
        files = sorted(os.listdir(SEVERE_DIR))
        if len(files) >= len(sorted_ids) * 21:
            print(f"Severe UCID suite already generated ({len(files)} images).")
            return files

    print(f"Generating severe 10-attack UCID suite for {len(sorted_ids)} held-out test IDs...")
    t0 = time.time()

    for idx, bid in enumerate(sorted_ids):
        src = os.path.join(ORIG_DIR, f"{bid}.tif")
        img = cv2.imread(src)
        if img is None:
            raise FileNotFoundError(f"Missing original: {src}")
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_original.tif"), img)
        img_f = img.astype(np.float32)

        # 1. SN (Speckle Noise: var 0.05, 0.15)
        for v_tag, var in [('0.05', 0.05), ('0.15', 0.15)]:
            noise = np.sqrt(var) * rng.standard_normal(img_f.shape, dtype=np.float32)
            out = np.clip(img_f + img_f * noise, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_SN_{v_tag}.tif"), out)

        # 2. SPN (Salt & Pepper: density 0.05, 0.15)
        for d_tag, d in [('0.05', 0.05), ('0.15', 0.15)]:
            r = rng.random((256, 256))
            out = img.copy()
            out[r < d / 2.0] = 0
            out[(r >= d / 2.0) & (r < d)] = 255
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_SPN_{d_tag}.tif"), out)

        # 3. GC (Gamma: 0.35, 2.50)
        inorm = img_f / 255.0
        for g_tag, g in [('0.35', 0.35), ('2.50', 2.50)]:
            out = np.clip(np.round(255.0 * np.power(np.clip(inorm, 1e-6, 1.0), 1.0 / g)), 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_GC_{g_tag}.tif"), out)

        # 4. BA (Brightness: -75, +75)
        for b_tag, b in [('m75', -75), ('p75', 75)]:
            out = np.clip(img_f + b, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_BA_{b_tag}.tif"), out)

        # 5. CA (Contrast: -60, +80)
        for c_tag, c in [('m60', -60), ('p80', 80)]:
            alpha = 1.0 + (c / 100.0)
            out = np.clip(np.round(128.0 + alpha * (img_f - 128.0)), 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_CA_{c_tag}.tif"), out)

        # 6. GLF (Gaussian Blur: sigma 2.0, 3.5)
        for s_tag, ksz, sig in [('2.0', (9, 9), 2.0), ('3.5', (13, 13), 3.5)]:
            out = cv2.GaussianBlur(img, ksz, sigmaX=sig, sigmaY=sig)
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_GLF_{s_tag}.tif"), out)

        # 7. JC (JPEG Compression: Q=5, Q=15)
        for q in [5, 15]:
            _, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_JC_{q}.tif"), out)

        # 8. IS (Aggressive Downscale+Upscale: 0.15, 0.20)
        for s_tag, sc in [('0.15', 0.15), ('0.20', 0.20)]:
            sz = max(int(round(256 * sc)), 8)
            small = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (256, 256), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_IS_{s_tag}.tif"), out)

        # 9. WE (Visible Semi-Transparent Watermark & Diagonal Stamp: alpha=0.25, 0.45)
        for w_tag, alpha in [('0.25', 0.25), ('0.45', 0.45)]:
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 100), (256, 156), (255, 255, 255), -1)
            cv2.putText(overlay, "COPY TEST", (28, 138), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 220), 3)
            out = cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0)
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_WE_{w_tag}.tif"), out)

        # 10. CO (Combinatorial Rotate + Center Crop + Rescale: +4 deg, -8 deg)
        for ang_tag, ang in [('p4', 4.0), ('m8', -8.0)]:
            M = cv2.getRotationMatrix2D((128.0, 128.0), ang, 1.0)
            rot = cv2.warpAffine(img, M, (256, 256), flags=cv2.INTER_CUBIC)
            rad = abs(ang) * np.pi / 180.0
            frac = max(1.0 - (np.sin(rad) + np.cos(rad) - 1.0) - (0.08 if abs(ang) > 5 else 0.02), 0.5)
            csz = int(round(256 * frac))
            y1 = (256 - csz) // 2
            crop = rot[y1:y1 + csz, y1:y1 + csz]
            out = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(SEVERE_DIR, f"{bid}_CO_{ang_tag}.tif"), out)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(sorted_ids):
            print(f"  Generated {idx + 1}/{len(sorted_ids)} identities ({time.time() - t0:.1f}s)")

    return sorted(os.listdir(SEVERE_DIR))


def extract_v3(files):
    sys.path.insert(0, PROPOSED_DIR)
    import proposed_method
    import tensorflow as tf

    processed = set()
    if os.path.exists(V3_CACHE_CSV):
        processed = set(pd.read_csv(V3_CACHE_CSV, usecols=[0]).iloc[:, 0].tolist())
        print(f"V3 Auto-Resume: {len(processed)}/{len(files)} cached.")

    remaining = [f for f in files if f not in processed]
    if not remaining:
        return

    encoder = tf.keras.models.load_model(V3_MODEL_PATH, compile=False)
    basis = proposed_method.DiscreteOrthogonalMomentBasis(mode='strict_orthonormal')

    records = []
    t0 = time.time()
    bs = 64
    for start in range(0, len(remaining), bs):
        batch_names = remaining[start:start + bs]
        imgs_rgb, valid_names = [], []
        for fn in batch_names:
            bgr = cv2.imread(os.path.join(SEVERE_DIR, fn))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img224 = cv2.resize(rgb, proposed_method.IMG_SIZE, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
            imgs_rgb.append(img224)
            valid_names.append(fn)
        if not imgs_rgb:
            continue
        g_batch = encoder(np.stack(imgs_rgb, axis=0), training=False).numpy().astype(np.float32)
        for i, fn in enumerate(valid_names):
            gray = cv2.cvtColor(imgs_rgb[i], cv2.COLOR_RGB2GRAY)
            loc = proposed_method.extract_multi_orthogonal_moments(gray, basis)
            desc = np.concatenate([g_batch[i], loc]).astype(np.float32)
            nrm = np.linalg.norm(desc)
            if nrm > 1e-9:
                desc /= nrm
            row = {'image_name': fn}
            row.update({str(k): desc[k] for k in range(len(desc))})
            records.append(row)

        if len(records) >= 512 or (start + bs) >= len(remaining):
            pd.DataFrame(records).to_csv(V3_CACHE_CSV, mode='a', header=not os.path.exists(V3_CACHE_CSV), index=False)
            records = []
            done = min(start + bs, len(remaining))
            print(f"  [V3] {done}/{len(remaining)} ({done/max(time.time()-t0,1e-6):.1f} img/s)", flush=True)


def extract_base(files):
    processed = set()
    if os.path.exists(BASE_CACHE_CSV):
        processed = set(pd.read_csv(BASE_CACHE_CSV, usecols=[0]).iloc[:, 0].tolist())
        print(f"Base Auto-Resume: {len(processed)}/{len(files)} cached.")

    remaining = [(os.path.join(SEVERE_DIR, f), f) for f in files if f not in processed]
    if not remaining:
        return

    workers = min(6, os.cpu_count() or 4)
    print(f"Extracting {len(remaining)} Base Paper hashes using {workers} workers...")
    t0 = time.time()
    records = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_base_worker) as pool:
        for idx, row in enumerate(pool.map(_process_base_image, remaining, chunksize=8)):
            records.append(row)
            if len(records) >= 200 or (idx + 1) == len(remaining):
                pd.DataFrame(records).to_csv(BASE_CACHE_CSV, mode='a', header=not os.path.exists(BASE_CACHE_CSV), index=False)
                records = []
                done = idx + 1
                rate = done / max(time.time() - t0, 1e-6)
                eta = (len(remaining) - done) / max(rate, 1e-6)
                print(f"  [Base] {done}/{len(remaining)} ({rate:.2f} img/s, ETA: {eta/60:.1f} min)", flush=True)


def roc_auc_eer(pos, neg, higher_is_match=True):
    p = np.sort(pos.astype(np.float64) if higher_is_match else -pos.astype(np.float64))
    n = np.sort(neg.astype(np.float64) if higher_is_match else -neg.astype(np.float64))
    th = np.linspace(min(p[0], n[0]), max(p[-1], n[-1]), 2001)
    tpr = (len(p) - np.searchsorted(p, th, side='left')) / len(p)
    fpr = (len(n) - np.searchsorted(n, th, side='left')) / len(n)
    fnr = 1.0 - tpr
    order = np.argsort(fpr)
    auc = float(np.trapezoid(tpr[order], fpr[order]))
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0) * 100.0
    eer_tau = float(th[idx] if higher_is_match else -th[idx])
    return auc, eer, eer_tau


def metrics_at_tau(pos, neg, tau, higher_is_match=True):
    tp = int(np.sum(pos >= tau)) if higher_is_match else int(np.sum(pos <= tau))
    fp = int(np.sum(neg >= tau)) if higher_is_match else int(np.sum(neg <= tau))
    fn, tn = len(pos) - tp, len(neg) - fp
    rec = (tp / len(pos)) * 100.0
    prec = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
    fpr = (fp / len(neg)) * 100.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        'threshold': float(tau), 'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
        'recall_pct': round(rec, 2), 'precision_pct': round(prec, 2),
        'fpr_pct': round(fpr, 5), 'f1_pct': round(f1, 2)
    }


def main():
    print("=" * 90)
    print("EXPERIMENT A: SEVERE 10-ATTACK UCID BENCHMARK (268 HELD-OUT TEST IDENTITIES)")
    print("=" * 90)
    with open(MANIFEST_PATH, 'r') as f:
        test_ids = set(str(x) for x in json.load(f)['test_ids'])

    files = generate_severe_dataset(test_ids)
    extract_v3(files)
    extract_base(files)

    v3_df = pd.read_csv(V3_CACHE_CSV)
    base_df = pd.read_csv(BASE_CACHE_CSV)

    v3_names = v3_df.iloc[:, 0].tolist()
    v3_feats = np.ascontiguousarray(v3_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    faiss.normalize_L2(v3_feats)
    v3_map = {n: i for i, n in enumerate(v3_names)}

    base_names = base_df.iloc[:, 0].tolist()
    base_feats = np.ascontiguousarray(base_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    base_map = {n: i for i, n in enumerate(base_names)}

    origs = sorted([n for n in v3_names if n.endswith('_original.tif') and n in base_map],
                   key=lambda x: int(x.split('_')[0]))
    orig_col = {n.split('_')[0]: i for i, n in enumerate(origs)}

    q_names, q_gt, q_atks = [], [], []
    for n in sorted(v3_names):
        if n.endswith('_original.tif') or n not in base_map:
            continue
        bid = n.split('_')[0]
        atk = n.split('_')[1]
        if bid in orig_col and atk in ATTACK_CODES:
            q_names.append(n)
            q_gt.append(orig_col[bid])
            q_atks.append(atk)

    q_gt = np.array(q_gt, dtype=np.int32)
    v3_q = np.ascontiguousarray([v3_feats[v3_map[n]] for n in q_names])
    v3_o = np.ascontiguousarray([v3_feats[v3_map[n]] for n in origs])
    b_q  = np.ascontiguousarray([base_feats[base_map[n]] for n in q_names])
    b_o  = np.ascontiguousarray([base_feats[base_map[n]] for n in origs])

    v3_mat = v3_q @ v3_o.T
    b_mat  = cdist(b_q, b_o, metric='euclidean').astype(np.float32)

    r_idx = np.arange(len(q_names))
    mask = np.zeros((len(q_names), len(origs)), dtype=bool)
    mask[r_idx, q_gt] = True

    v3_pos, b_pos = v3_mat[r_idx, q_gt], b_mat[r_idx, q_gt]
    ti, tj = np.triu_indices(len(origs), k=1)
    v3_neg = np.concatenate([v3_mat[~mask], (v3_o @ v3_o.T)[ti, tj]])
    b_neg  = np.concatenate([b_mat[~mask], cdist(b_o, b_o, metric='euclidean').astype(np.float32)[ti, tj]])

    v3_auc, v3_eer, v3_et = roc_auc_eer(v3_pos, v3_neg, True)
    b_auc, b_eer, b_et    = roc_auc_eer(b_pos, b_neg, False)

    print(f"\nQueries: {len(q_names):,} | Negative Pairs: {len(v3_neg):,}")
    print(f"V3   ROC-AUC={v3_auc:.6f}, EER={v3_eer:.2f}% (tau={v3_et:.4f})")
    print(f"Base ROC-AUC={b_auc:.6f}, EER={b_eer:.2f}% (tau={b_et:.2f})")

    v3_sweeps = [metrics_at_tau(v3_pos, v3_neg, t, True) for t in [0.54, 0.60, 0.65, 0.70, 0.75]]
    b_sweeps  = [metrics_at_tau(b_pos, b_neg, t, False) for t in [30.0, 33.0, 40.0, 50.0, 60.0]]

    print("\n--- Overall Severe Benchmark ---")
    for r in v3_sweeps:
        print(f"  V3   (tau={r['threshold']:.2f}): Rec={r['recall_pct']:.2f}% | Prec={r['precision_pct']:.2f}% | F1={r['f1_pct']:.2f}% | FP={r['fp']}")
    for r in b_sweeps:
        print(f"  Base (tau={r['threshold']:.1f}): Rec={r['recall_pct']:.2f}% | Prec={r['precision_pct']:.2f}% | F1={r['f1_pct']:.2f}% | FP={r['fp']}")

    per_atk = {}
    print("\n--- Per-Attack Severe Recall (%) ---")
    print(f"{'Atk':<6} | {'V3 (0.54)':>9} | {'V3 (0.65)':>9} | {'V3 (0.70)':>9} | {'Base (33)':>9} | {'V3 Mean±SD':>16}")
    print("-" * 70)
    for atk in ATTACK_CODES:
        am = np.array([a == atk for a in q_atks])
        vp, bp = v3_pos[am], b_pos[am]
        per_atk[atk] = {
            'count': int(np.sum(am)),
            'v3_054': round(float(np.mean(vp >= 0.54) * 100.0), 2),
            'v3_065': round(float(np.mean(vp >= 0.65) * 100.0), 2),
            'v3_070': round(float(np.mean(vp >= 0.70) * 100.0), 2),
            'base_33': round(float(np.mean(bp <= 33.0) * 100.0), 2),
            'v3_mean_sim': round(float(vp.mean()), 4),
            'v3_sd_sim': round(float(vp.std()), 4)
        }
        d = per_atk[atk]
        print(f"{atk:<6} | {d['v3_054']:>8.2f}% | {d['v3_065']:>8.2f}% | {d['v3_070']:>8.2f}% | {d['base_33']:>8.2f}% | {d['v3_mean_sim']:.4f}±{d['v3_sd_sim']:.4f}")

    # Retrieval (268 originals)
    idx_v3 = faiss.IndexFlatIP(3196); idx_v3.add(v3_o)
    _, rk_v3 = idx_v3.search(v3_q, 10)
    idx_b = faiss.IndexFlatL2(56); idx_b.add(b_o)
    _, rk_b = idx_b.search(b_q, 10)

    def ret_stats(ranks):
        t1 = t5 = 0; rr = []
        for i, g in enumerate(q_gt):
            r = ranks[i].tolist()
            if r[0] == g: t1 += 1
            if g in r[:5]: t5 += 1
            rr.append(1.0 / (r.index(g) + 1) if g in r else 0.0)
        return {'top1_pct': round(t1/len(q_gt)*100, 2), 'top5_pct': round(t5/len(q_gt)*100, 2), 'mrr': round(float(np.mean(rr)), 4)}

    ret_v3, ret_b = ret_stats(rk_v3), ret_stats(rk_b)
    print(f"\nRetrieval (268 gal) -> V3: Top1={ret_v3['top1_pct']}% MRR={ret_v3['mrr']} | Base: Top1={ret_b['top1_pct']}% MRR={ret_b['mrr']}")

    with open(OUT_JSON, 'w') as f:
        json.dump({
            'queries': len(q_names),
            'negative_pairs': int(len(v3_neg)),
            'roc_eer': {
                'v3': {'auc': round(v3_auc, 6), 'eer_pct': round(v3_eer, 2), 'eer_tau': round(v3_et, 4)},
                'base': {'auc': round(b_auc, 6), 'eer_pct': round(b_eer, 2), 'eer_tau': round(b_et, 2)}
            },
            'v3_sweeps': v3_sweeps,
            'base_sweeps': b_sweeps,
            'per_attack': per_atk,
            'retrieval': {'v3': ret_v3, 'base': ret_b}
        }, f, indent=2)
    print(f"Saved: {OUT_JSON}")


if __name__ == '__main__':
    main()
