r"""
Experiment B: Cross-Dataset Zero-Shot Evaluation on INRIA Copydays + Oxford Flowers-102
Freezes v3_encoder_model.h5 (trained strictly on UCID) and evaluates BOTH Proposed V3
and Base Paper Reimplementation (ACM TOMM 2024) on completely unseen external images:
  1. Official INRIA Copydays (157 originals + 229 real 'strong' distorted copies)
  2. Multi-Attack Copydays Benchmark (10 realistic distortions x 157 originals = 1,570 queries)
  3. Visually-Similar Distractors & Negative Pairs:
     - 1,000 Oxford Flowers-102 images for joint V3 vs. Base comparison (499,500 flower-vs-flower pairs + query-vs-distractor pairs)
     - Full 8,189 Oxford Flowers-102 scalability test for Proposed V3 (8,346-image gallery, 33.5M negative pairs)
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
EXT_DIR      = os.path.join(MYWORK_DIR, "external_benchmark")

COPYDAYS_ORIG   = os.path.join(r"C:\Users\jaswa\Downloads\Honors\dataset\copydays\original")
COPYDAYS_STRONG = os.path.join(r"C:\Users\jaswa\Downloads\Honors\dataset\copydays\strong")
COPYDAYS_ATK    = os.path.join(r"C:\Users\jaswa\Downloads\Honors\dataset\copydays\attacks_10")
FLOWERS_DIR     = os.path.join(r"C:\Users\jaswa\Downloads\Honors\dataset\oxford_flowers102\jpg")

V3_MODEL_PATH   = os.path.join(PROPOSED_DIR, "v3_encoder_model.h5")
OUT_JSON        = os.path.join(EXT_DIR, "external_copydays_flowers_report.json")

V3_CD_CACHE     = os.path.join(EXT_DIR, "copydays_v3_hashes.csv")
BASE_CD_CACHE   = os.path.join(EXT_DIR, "copydays_base_hashes.csv")
V3_FLW_CACHE    = os.path.join(EXT_DIR, "flowers_all_v3_hashes.csv")
BASE_FLW_CACHE  = os.path.join(EXT_DIR, "flowers_1000_base_hashes.csv")

ATK_CODES = ['SN', 'SPN', 'GC', 'BA', 'CA', 'GLF', 'JC', 'IS', 'WE', 'CO']

_BASE_EXTRACTOR = None


def _init_base_worker():
    global _BASE_EXTRACTOR
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    sys.path.insert(0, BASE_DIR)
    import base_method
    _BASE_EXTRACTOR = base_method.VGG16DeepFeatureExtractor()


def _process_base_item(args):
    global _BASE_EXTRACTOR
    fpath, key = args
    sys.path.insert(0, BASE_DIR)
    import base_method
    h = base_method.compute_image_hash(fpath, _BASE_EXTRACTOR)
    row = {'image_name': key}
    row.update({str(i): int(h[i]) for i in range(len(h))})
    return row


def generate_copydays_10_attacks(orig_paths):
    os.makedirs(COPYDAYS_ATK, exist_ok=True)
    items = []
    rng = np.random.default_rng(123)

    # Check if already generated
    expected = len(orig_paths) * 10
    existing = [f for f in os.listdir(COPYDAYS_ATK) if f.endswith('.jpg')]
    if len(existing) == expected:
        print(f"Copydays 10-attack set already generated ({expected} images).")
        for fn in sorted(existing):
            items.append((os.path.join(COPYDAYS_ATK, fn), f"atk/{fn}"))
        return items

    print(f"Generating 10 realistic attacks on {len(orig_paths)} Copydays originals...")
    for path, bid in orig_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        # Resize to max edge 512 for fast storage while preserving original aspect ratio
        h, w = img.shape[:2]
        scale = min(512.0 / max(h, w), 1.0)
        if scale < 1.0:
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        img_f = img.astype(np.float32)

        def save(tag, arr):
            fn = f"{bid}_{tag}.jpg"
            out_p = os.path.join(COPYDAYS_ATK, fn)
            cv2.imwrite(out_p, arr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            items.append((out_p, f"atk/{fn}"))

        # 1. SN (0.05)
        noise = np.sqrt(0.05) * rng.standard_normal(img_f.shape, dtype=np.float32)
        save("SN", np.clip(img_f + img_f * noise, 0, 255).astype(np.uint8))

        # 2. SPN (0.05)
        r = rng.random(img.shape[:2])
        spn = img.copy()
        spn[r < 0.025] = 0
        spn[(r >= 0.025) & (r < 0.05)] = 255
        save("SPN", spn)

        # 3. GC (0.45)
        inorm = img_f / 255.0
        save("GC", np.clip(np.round(255.0 * np.power(np.clip(inorm, 1e-6, 1.0), 1.0 / 0.45)), 0, 255).astype(np.uint8))

        # 4. BA (+55)
        save("BA", np.clip(img_f + 55, 0, 255).astype(np.uint8))

        # 5. CA (+60)
        save("CA", np.clip(np.round(128.0 + 1.6 * (img_f - 128.0)), 0, 255).astype(np.uint8))

        # 6. GLF (sigma=2.0)
        save("GLF", cv2.GaussianBlur(img, (9, 9), sigmaX=2.0, sigmaY=2.0))

        # 7. JC (Q=10)
        _, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 10])
        save("JC", cv2.imdecode(enc, cv2.IMREAD_COLOR))

        # 8. IS (0.25 downsample & upsample)
        hh, ww = img.shape[:2]
        sm = cv2.resize(img, (max(8, ww // 4), max(8, hh // 4)), interpolation=cv2.INTER_AREA)
        save("IS", cv2.resize(sm, (ww, hh), interpolation=cv2.INTER_CUBIC))

        # 9. WE (Visible overlay alpha=0.35)
        ov = img.copy()
        cv2.putText(ov, "COPYRIGHT", (max(10, ww // 8), hh // 2), cv2.FONT_HERSHEY_SIMPLEX, max(0.7, ww / 320.0), (0, 0, 255), 3)
        save("WE", cv2.addWeighted(ov, 0.35, img, 0.65, 0))

        # 10. CO (Rotate +4 deg + 10% crop)
        M = cv2.getRotationMatrix2D((ww / 2.0, hh / 2.0), 4.0, 1.0)
        rot = cv2.warpAffine(img, M, (ww, hh), flags=cv2.INTER_CUBIC)
        ch, cw = int(hh * 0.85), int(ww * 0.85)
        y1, x1 = (hh - ch) // 2, (ww - cw) // 2
        save("CO", cv2.resize(rot[y1:y1 + ch, x1:x1 + cw], (ww, hh), interpolation=cv2.INTER_CUBIC))

    return items


def extract_v3_items(items, cache_csv, encoder, basis):
    sys.path.insert(0, PROPOSED_DIR)
    import proposed_method

    processed = set()
    if os.path.exists(cache_csv):
        processed = set(pd.read_csv(cache_csv, usecols=[0]).iloc[:, 0].tolist())
        print(f"V3 Cache ({os.path.basename(cache_csv)}): {len(processed)}/{len(items)} done.")

    rem = [(p, k) for p, k in items if k not in processed]
    if not rem:
        return pd.read_csv(cache_csv)

    bs = 64
    records = []
    t0 = time.time()
    for start in range(0, len(rem), bs):
        batch = rem[start:start + bs]
        imgs_rgb, keys = [], []
        for p, k in batch:
            bgr = cv2.imread(p)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img224 = cv2.resize(rgb, proposed_method.IMG_SIZE, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
            imgs_rgb.append(img224)
            keys.append(k)
        if not imgs_rgb:
            continue
        g_feats = encoder(np.stack(imgs_rgb, axis=0), training=False).numpy().astype(np.float32)
        for i, k in enumerate(keys):
            gray = cv2.cvtColor(imgs_rgb[i], cv2.COLOR_RGB2GRAY)
            loc = proposed_method.extract_multi_orthogonal_moments(gray, basis)
            desc = np.concatenate([g_feats[i], loc]).astype(np.float32)
            nrm = np.linalg.norm(desc)
            if nrm > 1e-9:
                desc /= nrm
            row = {'image_name': k}
            row.update({str(j): desc[j] for j in range(len(desc))})
            records.append(row)

        if len(records) >= 512 or (start + bs) >= len(rem):
            pd.DataFrame(records).to_csv(cache_csv, mode='a', header=not os.path.exists(cache_csv), index=False)
            records = []
            done = min(start + bs, len(rem))
            print(f"  [V3 {os.path.basename(cache_csv)}] {done}/{len(rem)} ({done/max(time.time()-t0,1e-6):.1f} img/s)", flush=True)

    return pd.read_csv(cache_csv)


def extract_base_items(items, cache_csv):
    processed = set()
    if os.path.exists(cache_csv):
        processed = set(pd.read_csv(cache_csv, usecols=[0]).iloc[:, 0].tolist())
        print(f"Base Cache ({os.path.basename(cache_csv)}): {len(processed)}/{len(items)} done.")

    rem = [(p, k) for p, k in items if k not in processed]
    if not rem:
        return pd.read_csv(cache_csv)

    workers = min(6, os.cpu_count() or 4)
    print(f"Extracting {len(rem)} Base Paper hashes -> {os.path.basename(cache_csv)} ({workers} workers)...")
    t0 = time.time()
    records = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_base_worker) as pool:
        for idx, row in enumerate(pool.map(_process_base_item, rem, chunksize=8)):
            records.append(row)
            if len(records) >= 200 or (idx + 1) == len(rem):
                pd.DataFrame(records).to_csv(cache_csv, mode='a', header=not os.path.exists(cache_csv), index=False)
                records = []
                done = idx + 1
                rate = done / max(time.time() - t0, 1e-6)
                eta = (len(rem) - done) / max(rate, 1e-6)
                print(f"  [Base {os.path.basename(cache_csv)}] {done}/{len(rem)} ({rate:.2f} img/s, ETA: {eta/60:.1f} min)", flush=True)

    return pd.read_csv(cache_csv)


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


def stats_at_tau(pos, neg, tau, higher_is_match=True):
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


def eval_retrieval(gal_feats, gal_ids, q_feats, q_gt_ids, metric='IP'):
    dim = gal_feats.shape[1]
    idx = faiss.IndexFlatIP(dim) if metric == 'IP' else faiss.IndexFlatL2(dim)
    idx.add(gal_feats)
    _, ranks = idx.search(q_feats, 10)
    t1 = t5 = t10 = 0
    rr = []
    for i, gt in enumerate(q_gt_ids):
        top = [gal_ids[ranks[i, k]] for k in range(10)]
        if top[0] == gt: t1 += 1
        if gt in top[:5]: t5 += 1
        if gt in top:
            t10 += 1
            rr.append(1.0 / (top.index(gt) + 1))
        else:
            rr.append(0.0)
    n = len(q_gt_ids)
    return {
        'gallery_size': len(gal_ids), 'queries': n,
        'top1_pct': round(t1 / n * 100.0, 2),
        'top5_pct': round(t5 / n * 100.0, 2),
        'top10_pct': round(t10 / n * 100.0, 2),
        'mrr': round(float(np.mean(rr)), 4)
    }


def main():
    print("=" * 90)
    print("EXPERIMENT B: CROSS-DATASET EVALUATION (INRIA COPYDAYS + OXFORD FLOWERS-102)")
    print("=" * 90)

    # 1. Collect Copydays originals + strong
    orig_items, orig_paths = [], []
    for r, _, fs in os.walk(COPYDAYS_ORIG):
        for f in sorted(fs):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                p = os.path.join(r, f)
                bid = os.path.splitext(f)[0][:4]
                orig_items.append((p, f"orig/{f}"))
                orig_paths.append((p, bid))

    strong_items = []
    for r, _, fs in os.walk(COPYDAYS_STRONG):
        for f in sorted(fs):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                strong_items.append((os.path.join(r, f), f"strong/{f}"))

    atk_items = generate_copydays_10_attacks(orig_paths)
    cd_items = orig_items + strong_items + atk_items

    # 2. Collect Oxford Flowers-102
    flower_files = sorted([f for f in os.listdir(FLOWERS_DIR) if f.lower().endswith('.jpg')])
    flower_all_items = [(os.path.join(FLOWERS_DIR, f), f"flower/{f}") for f in flower_files]
    # Sample 1,000 evenly spaced flowers across all 102 categories for Base Paper + V3 joint test
    step = len(flower_all_items) // 1000
    flower_1k_items = [flower_all_items[i * step] for i in range(1000)]

    print(f"Copydays Originals: {len(orig_items)} | Strong Queries: {len(strong_items)} | 10-Atk Queries: {len(atk_items)}")
    print(f"Oxford Flowers:     {len(flower_1k_items)} joint distractors ({len(flower_all_items)} total for full V3 scalability)")

    sys.path.insert(0, PROPOSED_DIR)
    import proposed_method
    import tensorflow as tf
    encoder = tf.keras.models.load_model(V3_MODEL_PATH, compile=False)
    basis = proposed_method.DiscreteOrthogonalMomentBasis(mode='strict_orthonormal')

    v3_cd_df = extract_v3_items(cd_items, V3_CD_CACHE, encoder, basis)
    v3_fl_df = extract_v3_items(flower_all_items, V3_FLW_CACHE, encoder, basis)
    b_cd_df  = extract_base_items(cd_items, BASE_CD_CACHE)
    b_fl_df  = extract_base_items(flower_1k_items, BASE_FLW_CACHE)

    # Index arrays
    v3_cd_names = v3_cd_df.iloc[:, 0].tolist()
    v3_cd_feats = np.ascontiguousarray(v3_cd_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    faiss.normalize_L2(v3_cd_feats)
    v3_cd_map = {n: i for i, n in enumerate(v3_cd_names)}

    v3_fl_names = v3_fl_df.iloc[:, 0].tolist()
    v3_fl_feats = np.ascontiguousarray(v3_fl_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    faiss.normalize_L2(v3_fl_feats)
    v3_fl_map = {n: i for i, n in enumerate(v3_fl_names)}

    b_cd_names = b_cd_df.iloc[:, 0].tolist()
    b_cd_feats = np.ascontiguousarray(b_cd_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    b_cd_map = {n: i for i, n in enumerate(b_cd_names)}

    b_fl_names = b_fl_df.iloc[:, 0].tolist()
    b_fl_feats = np.ascontiguousarray(b_fl_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    b_fl_map = {n: i for i, n in enumerate(b_fl_names)}

    orig_keys = sorted([k for k in v3_cd_map if k.startswith('orig/') and k in b_cd_map])
    orig_bids = [os.path.basename(k)[:4] for k in orig_keys]
    bid_to_col = {bid: i for i, bid in enumerate(orig_bids)}

    strong_keys = sorted([k for k in v3_cd_map if k.startswith('strong/') and k in b_cd_map])
    atk_keys = sorted([k for k in v3_cd_map if k.startswith('atk/') and k in b_cd_map])
    fl_1k_keys = [k for _, k in flower_1k_items if k in v3_fl_map and k in b_fl_map]

    v3_orig = np.ascontiguousarray([v3_cd_feats[v3_cd_map[k]] for k in orig_keys])
    b_orig  = np.ascontiguousarray([b_cd_feats[b_cd_map[k]] for k in orig_keys])

    v3_fl1k = np.ascontiguousarray([v3_fl_feats[v3_fl_map[k]] for k in fl_1k_keys])
    b_fl1k  = np.ascontiguousarray([b_fl_feats[b_fl_map[k]] for k in fl_1k_keys])

    # Flower-vs-Flower pairs (499,500 same-domain visually-similar pairs!)
    ti_f, tj_f = np.triu_indices(len(fl_1k_keys), k=1)
    v3_neg_fl = (v3_fl1k @ v3_fl1k.T)[ti_f, tj_f]
    b_neg_fl  = cdist(b_fl1k, b_fl1k, metric='euclidean').astype(np.float32)[ti_f, tj_f]

    # Flower-vs-CopydaysOrig pairs (157,000)
    v3_neg_fo = (v3_fl1k @ v3_orig.T).ravel()
    b_neg_fo  = cdist(b_fl1k, b_orig, metric='euclidean').astype(np.float32).ravel()

    ti_o, tj_o = np.triu_indices(len(orig_keys), k=1)
    v3_neg_oo = (v3_orig @ v3_orig.T)[ti_o, tj_o]
    b_neg_oo  = cdist(b_orig, b_orig, metric='euclidean').astype(np.float32)[ti_o, tj_o]

    def evaluate_query_set(label, q_keys, get_bid_fn):
        q_cols = np.array([bid_to_col[get_bid_fn(k)] for k in q_keys], dtype=np.int32)
        v3_q = np.ascontiguousarray([v3_cd_feats[v3_cd_map[k]] for k in q_keys])
        b_q  = np.ascontiguousarray([b_cd_feats[b_cd_map[k]] for k in q_keys])

        v3_m = v3_q @ v3_orig.T
        b_m  = cdist(b_q, b_orig, metric='euclidean').astype(np.float32)

        r_idx = np.arange(len(q_keys))
        mask = np.zeros((len(q_keys), len(orig_keys)), dtype=bool)
        mask[r_idx, q_cols] = True

        v3_pos, b_pos = v3_m[r_idx, q_cols], b_m[r_idx, q_cols]
        v3_neg_qfl = (v3_q @ v3_fl1k.T).ravel()
        b_neg_qfl  = cdist(b_q, b_fl1k, metric='euclidean').astype(np.float32).ravel()

        v3_neg = np.concatenate([v3_m[~mask], v3_neg_qfl, v3_neg_fl, v3_neg_fo, v3_neg_oo])
        b_neg  = np.concatenate([b_m[~mask], b_neg_qfl, b_neg_fl, b_neg_fo, b_neg_oo])

        v3_auc, v3_eer, v3_et = roc_auc_eer(v3_pos, v3_neg, True)
        b_auc, b_eer, b_et    = roc_auc_eer(b_pos, b_neg, False)

        # Galleries: 157 only, 1,157 (Copydays + 1k Flowers), 8,346 (V3 + all 8,189 Flowers)
        q_bids = [get_bid_fn(k) for k in q_keys]
        fl1k_ids = [f"fl_{i}" for i in range(len(fl_1k_keys))]
        flall_ids = [f"fl_{i}" for i in range(len(v3_fl_names))]

        v3_ret_157  = eval_retrieval(v3_orig, orig_bids, v3_q, q_bids, 'IP')
        b_ret_157   = eval_retrieval(b_orig, orig_bids, b_q, q_bids, 'L2')
        v3_ret_1157 = eval_retrieval(np.vstack([v3_orig, v3_fl1k]), orig_bids + fl1k_ids, v3_q, q_bids, 'IP')
        b_ret_1157  = eval_retrieval(np.vstack([b_orig, b_fl1k]), orig_bids + fl1k_ids, b_q, q_bids, 'L2')
        v3_ret_8346 = eval_retrieval(np.vstack([v3_orig, v3_fl_feats]), orig_bids + flall_ids, v3_q, q_bids, 'IP')

        v3_s = [stats_at_tau(v3_pos, v3_neg, t, True) for t in [0.54, 0.60, 0.65, 0.70]]
        b_s  = [stats_at_tau(b_pos, b_neg, t, False) for t in [30.0, 33.0, 40.0, 50.0]]

        print(f"\n=== {label} (Pos={len(v3_pos):,}, Neg={len(v3_neg):,}) ===")
        print(f"V3   AUC={v3_auc:.6f} EER={v3_eer:.2f}% | Ret(157)={v3_ret_157['top1_pct']}% | Ret(1157)={v3_ret_1157['top1_pct']}% | Ret(8346)={v3_ret_8346['top1_pct']}%")
        print(f"Base AUC={b_auc:.6f} EER={b_eer:.2f}% | Ret(157)={b_ret_157['top1_pct']}% | Ret(1157)={b_ret_1157['top1_pct']}%")
        for r in v3_s:
            print(f"  V3   tau={r['threshold']:.2f}: Rec={r['recall_pct']:>6.2f}% Prec={r['precision_pct']:>6.2f}% F1={r['f1_pct']:>6.2f}% FP={r['fp']:,d} (FPR={r['fpr_pct']:.5f}%)")
        for r in b_s:
            print(f"  Base tau={r['threshold']:>4.1f}: Rec={r['recall_pct']:>6.2f}% Prec={r['precision_pct']:>6.2f}% F1={r['f1_pct']:>6.2f}% FP={r['fp']:,d} (FPR={r['fpr_pct']:.5f}%)")

        return {
            'positive_pairs': int(len(v3_pos)),
            'negative_pairs': int(len(v3_neg)),
            'roc_eer': {
                'v3': {'auc': round(v3_auc, 6), 'eer_pct': round(v3_eer, 2), 'eer_tau': round(v3_et, 4)},
                'base': {'auc': round(b_auc, 6), 'eer_pct': round(b_eer, 2), 'eer_tau': round(b_et, 2)}
            },
            'v3_sweeps': v3_s, 'base_sweeps': b_s,
            'retrieval': {
                'v3_157': v3_ret_157, 'v3_1157': v3_ret_1157, 'v3_8346': v3_ret_8346,
                'base_157': b_ret_157, 'base_1157': b_ret_1157
            },
            'v3_pos_scores': v3_pos, 'b_pos_scores': b_pos
        }

    res_strong = evaluate_query_set("Copydays Official Strong + 1k Flowers", strong_keys, lambda k: os.path.basename(k)[:4])
    res_atk    = evaluate_query_set("Copydays 10 Attacks + 1k Flowers", atk_keys, lambda k: os.path.basename(k).split('_')[0])
    res_all    = evaluate_query_set("Copydays Combined (Strong + 10 Attacks) + 1k Flowers",
                                    strong_keys + atk_keys,
                                    lambda k: os.path.basename(k)[:4] if k.startswith('strong/') else os.path.basename(k).split('_')[0])

    # Per-attack breakdown on Copydays 10 attacks
    per_atk = {}
    print("\n--- Copydays 10-Attack Breakdown ---")
    print(f"{'Atk':<6} | {'V3 (0.54)':>9} | {'V3 (0.65)':>9} | {'Base (33)':>9}")
    print("-" * 42)
    q_atks = [os.path.splitext(os.path.basename(k))[0].split('_')[1] for k in atk_keys]
    vp_all = res_atk.pop('v3_pos_scores')
    bp_all = res_atk.pop('b_pos_scores')
    res_strong.pop('v3_pos_scores'); res_strong.pop('b_pos_scores')
    res_all.pop('v3_pos_scores'); res_all.pop('b_pos_scores')

    for atk in ATK_CODES:
        am = np.array([a == atk for a in q_atks])
        per_atk[atk] = {
            'v3_054': round(float(np.mean(vp_all[am] >= 0.54) * 100.0), 2),
            'v3_065': round(float(np.mean(vp_all[am] >= 0.65) * 100.0), 2),
            'base_33': round(float(np.mean(bp_all[am] <= 33.0) * 100.0), 2),
        }
        d = per_atk[atk]
        print(f"{atk:<6} | {d['v3_054']:>8.2f}% | {d['v3_065']:>8.2f}% | {d['base_33']:>8.2f}%")

    # Also test Full 8,189 Flowers negative pair rate for V3 at tau=0.54, 0.60, 0.65, 0.70!
    print("\n--- Full 8,189 Oxford Flowers Distractor Check (V3: 33.5M flower-vs-flower pairs) ---")
    v3_fl_block_fp = {str(t): 0 for t in [0.54, 0.60, 0.65, 0.70]}
    n_fl = len(v3_fl_feats)
    total_fl_pairs = (n_fl * (n_fl - 1)) // 2
    bs_fl = 1024
    for i in range(0, n_fl, bs_fl):
        j_end = min(i + bs_fl, n_fl)
        sims = v3_fl_feats[i:j_end] @ v3_fl_feats.T
        for row_local in range(j_end - i):
            row_global = i + row_local
            row_sims = sims[row_local, row_global + 1:]
            for t in [0.54, 0.60, 0.65, 0.70]:
                v3_fl_block_fp[str(t)] += int(np.sum(row_sims >= t))

    for t in [0.54, 0.60, 0.65, 0.70]:
        fp_cnt = v3_fl_block_fp[str(t)]
        fpr_fl = (fp_cnt / total_fl_pairs) * 100.0
        # Compute Precision against Copydays Combined (1,799 queries)
        tp_c = res_all['v3_sweeps'][[0.54, 0.60, 0.65, 0.70].index(t)]['tp']
        prec_full = (tp_c / (tp_c + fp_cnt)) * 100.0 if (tp_c + fp_cnt) > 0 else 0.0
        print(f"  V3 (tau={t:.2f}): Flower-Flower FP = {fp_cnt:,d} / {total_fl_pairs:,d} (FPR={fpr_fl:.5f}%) -> Combined Prec={prec_full:.2f}%")

    report = {
        'copydays_strong': res_strong,
        'copydays_10_attacks': res_atk,
        'copydays_10_attacks_per_attack': per_atk,
        'copydays_combined': res_all,
        'full_8189_flowers_negatives': {
            'total_flower_pairs': total_fl_pairs,
            'fp_by_tau': v3_fl_block_fp
        }
    }
    with open(OUT_JSON, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved external benchmark report to: {OUT_JSON}")


if __name__ == '__main__':
    main()
