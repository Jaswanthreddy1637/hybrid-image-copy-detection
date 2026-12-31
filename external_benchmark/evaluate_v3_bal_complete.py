"""
Computes complete leakage-safe V3-Bal (equal-energy branch-normalized Conv-AE + Triple Moments)
metrics for all remaining paper tables using already-cached V3 descriptors:
  1. Validation threshold tuning on the 134 UCID validation IDs (zero test leakage)
  2. Standard UCID held-out test sweep (268 IDs, 19,832 pos / 5,330,922 neg)
  3. Copydays 10-Atk, Copydays Official Strong, and Copydays Combined (G=157, 1,157, 8,346)
  4. Hard 18-Attack UCID (4,824 queries / 1,323,786 neg) & Combined 28-Attack (24,656 queries)
  5. Full 8,189 Oxford Flowers-102 distractor false alarms (33,525,766 pairs) for V3-Bal
"""

import os
import sys
import csv
import json
import time
import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\jaswa\Downloads\Honors\MyWork\external_benchmark")
from evaluate_sota_and_build_figures import compute_curve_metrics, eval_retrieval_exact

MYWORK_DIR = r"C:\Users\jaswa\Downloads\Honors\MyWork"
MANIFEST   = os.path.join(MYWORK_DIR, "dataset_split_manifest.json")
V3_STD_CSV = os.path.join(MYWORK_DIR, "proposed_method", "v3_descriptors.csv")
V3_ADV_CSV = os.path.join(MYWORK_DIR, "advanced_attacks", "v3_test_advanced_hashes.csv")
V3_CD_CSV  = os.path.join(MYWORK_DIR, "external_benchmark", "copydays_v3_hashes.csv")
V3_FLW_CSV = os.path.join(MYWORK_DIR, "external_benchmark", "flowers_all_v3_hashes.csv")
B_FLW_CSV  = os.path.join(MYWORK_DIR, "external_benchmark", "flowers_1000_base_hashes.csv")
OUT_JSON   = os.path.join(MYWORK_DIR, "external_benchmark", "v3_bal_complete_report.json")

ATTACK_CODES = ['SN', 'SPN', 'GC', 'BA', 'CA', 'GLF', 'JC', 'IS', 'WE', 'CO']
ADV_ATTACKS = [
    'HF', 'VF', 'ROT15', 'ROT30', 'ROT45', 'ROT90',
    'CROP20', 'CROP35', 'CROP50', 'TEXT', 'BANNER',
    'MOS5', 'MOS15', 'PERSPECTIVE', 'SHEAR',
    'COLOR', 'SEPIA', 'MBLUR'
]


def to_v3_bal(raw_mat):
    g = np.ascontiguousarray(raw_mat[:, :256], dtype=np.float32)
    l = np.ascontiguousarray(raw_mat[:, 256:], dtype=np.float32)
    faiss.normalize_L2(g)
    faiss.normalize_L2(l)
    bal = np.ascontiguousarray(np.hstack([g, l]), dtype=np.float32)
    faiss.normalize_L2(bal)
    return bal


def stats_at_tau(pos, neg, tau):
    tp = int(np.sum(pos >= tau))
    fp = int(np.sum(neg >= tau))
    fn = int(len(pos) - tp)
    tn = int(len(neg) - fp)
    rec = tp / len(pos) * 100.0
    prec = tp / (tp + fp) * 100.0 if (tp + fp) > 0 else 0.0
    fpr = fp / len(neg) * 100.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        'threshold': float(tau), 'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
        'recall_pct': round(rec, 2), 'precision_pct': round(prec, 2),
        'fpr_pct': round(fpr, 5), 'f1_pct': round(f1, 2)
    }


def main():
    t0 = time.time()
    with open(MANIFEST, 'r') as f:
        man = json.load(f)
    val_ids = set(str(x) for x in man['val_ids'])
    test_ids = set(str(x) for x in man['test_ids'])

    # ---------------- 1. Stream Val (134 IDs) & Test (268 IDs) + All Originals from Standard UCID ----------------
    print("Streaming Standard UCID (val, test, and 1,338 originals)...")
    val_names, val_rows = [], []
    test_names, test_rows = [], []
    all_orig_names, all_orig_rows = [], []

    with open(V3_STD_CSV, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            fn = row[0]
            bid = fn.split('_')[0]
            is_orig = fn.endswith('_original.tif')
            if is_orig or bid in val_ids or bid in test_ids:
                vec = np.array(row[1:], dtype=np.float32)
                if is_orig:
                    all_orig_names.append(fn)
                    all_orig_rows.append(vec)
                if bid in val_ids:
                    val_names.append(fn)
                    val_rows.append(vec)
                elif bid in test_ids:
                    test_names.append(fn)
                    test_rows.append(vec)

    print(f"  Streamed in {time.time() - t0:.1f}s: val={len(val_names)}, test={len(test_names)}, all_orig={len(all_orig_names)}")

    # Validation threshold calibration (strictly on 134 val IDs)
    val_bal = to_v3_bal(np.vstack(val_rows))
    val_map = {n: i for i, n in enumerate(val_names)}
    v_origs = sorted([n for n in val_names if n.endswith('_original.tif')], key=lambda x: int(x.split('_')[0]))
    v_ocol = {n.split('_')[0]: i for i, n in enumerate(v_origs)}
    v_qs, v_qgt = [], []
    for n in sorted(val_names):
        if n.endswith('_original.tif'):
            continue
        bid = n.split('_')[0]
        if bid in v_ocol:
            v_qs.append(n)
            v_qgt.append(v_ocol[bid])
    v_qgt = np.array(v_qgt, dtype=np.int32)
    vo_f = np.vstack([val_bal[val_map[n]] for n in v_origs])
    vq_f = np.vstack([val_bal[val_map[n]] for n in v_qs])
    vm = vq_f @ vo_f.T
    vmask = np.zeros_like(vm, dtype=bool); vmask[np.arange(len(v_qs)), v_qgt] = True
    v_pos = vm[np.arange(len(v_qs)), v_qgt]
    ti_v, tj_v = np.triu_indices(len(v_origs), k=1)
    v_neg_clean = (vo_f @ vo_f.T)[ti_v, tj_v]
    v_neg_strict = np.concatenate([vm[~vmask], v_neg_clean])

    best_tau_val, best_f1_val = 0.65, -1.0
    for tau in np.round(np.arange(0.50, 0.90, 0.01), 2):
        s_clean = stats_at_tau(v_pos, v_neg_clean, tau)
        if s_clean['fp'] == 0 and s_clean['f1_pct'] > best_f1_val:
            best_f1_val = s_clean['f1_pct']
            best_tau_val = float(tau)
    best_tau_strict, best_f1_strict = 0.65, -1.0
    for tau in np.round(np.arange(0.50, 0.90, 0.01), 2):
        s_st = stats_at_tau(v_pos, v_neg_strict, tau)
        if s_st['f1_pct'] > best_f1_strict:
            best_f1_strict = s_st['f1_pct']
            best_tau_strict = float(tau)
    print(f"  Val-tuned V3-Bal tau (0 clean FP): {best_tau_val:.2f} (val F1={best_f1_val:.2f}%) | Max strict val F1 tau: {best_tau_strict:.2f} (val F1={best_f1_strict:.2f}%)")

    # Standard UCID held-out test (268 IDs, 19,832 pos / 5.33M neg)
    test_bal = to_v3_bal(np.vstack(test_rows))
    test_map = {n: i for i, n in enumerate(test_names)}
    all_orig_bal = to_v3_bal(np.vstack(all_orig_rows))
    all_orig_map = {n: i for i, n in enumerate(all_orig_names)}

    t_origs = sorted([n for n in test_names if n.endswith('_original.tif')], key=lambda x: int(x.split('_')[0]))
    t_ocol = {n.split('_')[0]: i for i, n in enumerate(t_origs)}
    t_qs, t_qgt = [], []
    for n in sorted(test_names):
        if n.endswith('_original.tif'):
            continue
        bid = n.split('_')[0]
        if bid in t_ocol:
            t_qs.append(n)
            t_qgt.append(t_ocol[bid])
    t_qgt = np.array(t_qgt, dtype=np.int32)
    to_f = np.vstack([test_bal[test_map[n]] for n in t_origs])
    tq_f = np.vstack([test_bal[test_map[n]] for n in t_qs])
    tm = tq_f @ to_f.T
    tmask = np.zeros_like(tm, dtype=bool); tmask[np.arange(len(t_qs)), t_qgt] = True
    t_pos = tm[np.arange(len(t_qs)), t_qgt]
    ti_t, tj_t = np.triu_indices(len(t_origs), k=1)
    t_neg = np.concatenate([tm[~tmask], (to_f @ to_f.T)[ti_t, tj_t]])

    std_sweeps = [stats_at_tau(t_pos, t_neg, tau) for tau in sorted(set([0.65, 0.70, 0.75, 0.80, best_tau_val, best_tau_strict]))]
    for s in std_sweeps:
        print(f"  Std UCID V3-Bal (tau={s['threshold']:.2f}): Rec={s['recall_pct']:.2f}% Prec={s['precision_pct']:.2f}% F1={s['f1_pct']:.2f}% FP={s['fp']}")

    # 1,338-gallery retrieval for Standard UCID V3-Bal
    all_orig_sorted = sorted(all_orig_names, key=lambda x: int(x.split('_')[0]))
    all_ocol = {n.split('_')[0]: i for i, n in enumerate(all_orig_sorted)}
    ao_f = np.vstack([all_orig_bal[all_orig_map[n]] for n in all_orig_sorted])
    t_qgt_1338 = np.array([all_ocol[n.split('_')[0]] for n in t_qs], dtype=np.int32)
    t1_1338, t5_1338, mrr_1338 = eval_retrieval_exact(tq_f @ ao_f.T, t_qgt_1338, True)
    print(f"  Std UCID V3-Bal (G=1,338): Top1={t1_1338:.2f}% Top5={t5_1338:.2f}% MRR={mrr_1338:.4f}")

    # ---------------- 2. Copydays 10-Atk, Strong, Combined + Full 8,189 Flowers ----------------
    cd_df = pd.read_csv(V3_CD_CSV)
    fl_df = pd.read_csv(V3_FLW_CSV)
    bfl_names = pd.read_csv(B_FLW_CSV).iloc[:, 0].tolist()

    cd_names = cd_df.iloc[:, 0].tolist()
    cd_bal = to_v3_bal(cd_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    cd_map = {n: i for i, n in enumerate(cd_names)}

    fl_names = fl_df.iloc[:, 0].tolist()
    fl_bal = to_v3_bal(fl_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    fl_map = {n: i for i, n in enumerate(fl_names)}

    cd_origs = sorted([k for k in cd_map if k.startswith('orig/')])
    cd_bids = [os.path.basename(k)[:4] for k in cd_origs]
    cd_bcol = {b: i for i, b in enumerate(cd_bids)}
    cd_strong = sorted([k for k in cd_map if k.startswith('strong/')])
    cd_atk = sorted([k for k in cd_map if k.startswith('atk/')])
    fl1k = [k for k in bfl_names if k in fl_map]

    fo_cd = np.vstack([cd_bal[cd_map[k]] for k in cd_origs])
    ff1k = np.vstack([fl_bal[fl_map[k]] for k in fl1k])
    tio, tjo = np.triu_indices(len(cd_origs), k=1)
    tif, tjf = np.triu_indices(len(fl1k), k=1)
    neg_oo = (fo_cd @ fo_cd.T)[tio, tjo]
    neg_ff = (ff1k @ ff1k.T)[tif, tjf]
    neg_fo = (ff1k @ fo_cd.T).ravel()

    def eval_cd_subset(label, keys, bid_fn):
        qgt = np.array([cd_bcol[bid_fn(k)] for k in keys], dtype=np.int32)
        fq = np.vstack([cd_bal[cd_map[k]] for k in keys])
        mqo = fq @ fo_cd.T
        mask = np.zeros_like(mqo, dtype=bool); mask[np.arange(len(keys)), qgt] = True
        pos = mqo[np.arange(len(keys)), qgt]
        mqf = fq @ ff1k.T
        neg = np.concatenate([mqo[~mask], mqf.ravel(), neg_ff, neg_fo, neg_oo])
        cm = compute_curve_metrics(pos, neg, True)
        t1_157, t5_157, mrr_157 = eval_retrieval_exact(mqo, qgt, True)
        t1_1157, t5_1157, mrr_1157 = eval_retrieval_exact(np.hstack([mqo, mqf]), qgt, True)
        # 8,346 gallery via FAISS
        gal_8346 = np.vstack([fo_cd, fl_bal])
        idx8 = faiss.IndexFlatIP(gal_8346.shape[1]); idx8.add(gal_8346)
        _, rk8 = idx8.search(fq, 10)
        t1_8346 = round(sum(1 for i, g in enumerate(qgt) if rk8[i, 0] == g) / len(qgt) * 100.0, 2)
        mrr_8346 = round(float(np.mean([1.0 / (rk8[i].tolist().index(g) + 1) if g in rk8[i].tolist() else 0.0 for i, g in enumerate(qgt)])), 4)
        sw = {str(tau): stats_at_tau(pos, neg, tau) for tau in sorted(set([0.65, 0.70, 0.72, best_tau_val, best_tau_strict]))}
        print(f"\n  [{label}] AUC={cm['roc_auc']:.4f} EER={cm['eer_pct']:.2f}% PRAUC={cm['prauc']:.4f} OptPR={cm['opt_pr_pct']:.2f}%")
        print(f"    Top-1 (157/1157/8346) = {t1_157:.2f}% / {t1_1157:.2f}% / {t1_8346:.2f}% | MRR(8346)={mrr_8346:.4f}")
        for tk, sv in sw.items():
            print(f"    tau={tk}: Rec={sv['recall_pct']:.2f}% Prec={sv['precision_pct']:.2f}% F1={sv['f1_pct']:.2f}% FP={sv['fp']}")
        return {
            'roc_auc': cm['roc_auc'], 'eer_pct': cm['eer_pct'], 'prauc': cm['prauc'],
            'opt_pr_pct': cm['opt_pr_pct'], 'max_f1_pct': cm['max_f1_pct'],
            'top1_157': t1_157, 'top1_1157': t1_1157, 'top1_8346': t1_8346,
            'mrr_157': mrr_157, 'mrr_1157': mrr_1157, 'mrr_8346': mrr_8346,
            'sweeps': sw
        }

    cd_atk_res = eval_cd_subset("Copydays 10-Atk (V3-Bal)", cd_atk, lambda k: os.path.basename(k).split('_')[0])
    cd_str_res = eval_cd_subset("Copydays Strong (V3-Bal)", cd_strong, lambda k: os.path.basename(k)[:4])
    cd_cmb_res = eval_cd_subset("Copydays Combined (V3-Bal)", cd_strong + cd_atk,
                                lambda k: os.path.basename(k)[:4] if k.startswith('strong/') else os.path.basename(k).split('_')[0])

    # Full 8,189 Flowers distractor pairs (33.5M) for V3-Bal
    n_fl = len(fl_bal)
    tot_fl = (n_fl * (n_fl - 1)) // 2
    fl_taus = sorted(set([0.65, 0.70, 0.72, 0.75, best_tau_val, best_tau_strict]))
    fl_fp = {str(t): 0 for t in fl_taus}
    for i in range(0, n_fl, 1024):
        j = min(i + 1024, n_fl)
        sims = fl_bal[i:j] @ fl_bal.T
        for rl in range(j - i):
            rg = i + rl
            rs = sims[rl, rg + 1:]
            for t in fl_taus:
                fl_fp[str(t)] += int(np.sum(rs >= t))
    print("\n  Full 8,189 Oxford Flowers FPs (V3-Bal, 33.5M pairs):", fl_fp)

    # ---------------- 3. Hard 18-Attack & Combined 28-Attack (V3-Bal) ----------------
    adv_df = pd.read_csv(V3_ADV_CSV)
    adv_names = adv_df.iloc[:, 0].tolist()
    adv_bal = to_v3_bal(adv_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    adv_map = {n: i for i, n in enumerate(adv_names)}

    a_origs = sorted([n for n in adv_names if n.endswith('_original.tif')], key=lambda x: int(x.split('_')[0]))
    a_ocol = {n.split('_')[0]: i for i, n in enumerate(a_origs)}
    a_qs, a_qgt, a_atks = [], [], []
    for n in sorted(adv_names):
        if n.endswith('_original.tif'):
            continue
        bid = n.split('_')[0]
        atk = None
        for code in ADV_ATTACKS:
            if f'_{code}_' in n:
                atk = code
                break
        if bid in a_ocol and atk is not None:
            a_qs.append(n)
            a_qgt.append(a_ocol[bid])
            a_atks.append(atk)
    a_qgt = np.array(a_qgt, dtype=np.int32)
    ao_adv = np.vstack([adv_bal[adv_map[n]] for n in a_origs])
    aq_adv = np.vstack([adv_bal[adv_map[n]] for n in a_qs])
    am = aq_adv @ ao_adv.T
    amask = np.zeros_like(am, dtype=bool); amask[np.arange(len(a_qs)), a_qgt] = True
    a_pos = am[np.arange(len(a_qs)), a_qgt]
    ti_a, tj_a = np.triu_indices(len(a_origs), k=1)
    a_neg = np.concatenate([am[~amask], (ao_adv @ ao_adv.T)[ti_a, tj_a]])
    a_cm = compute_curve_metrics(a_pos, a_neg, True)
    at1, at5, amrr = eval_retrieval_exact(am, a_qgt, True)
    a_sw = {str(tau): stats_at_tau(a_pos, a_neg, tau) for tau in sorted(set([0.65, 0.70, 0.72, best_tau_val, best_tau_strict]))}

    print(f"\n  [Hard 18-Attack V3-Bal] AUC={a_cm['roc_auc']:.4f} EER={a_cm['eer_pct']:.2f}% Top1={at1:.2f}% MRR={amrr:.4f}")
    for tk, sv in a_sw.items():
        print(f"    tau={tk}: Rec={sv['recall_pct']:.2f}% Prec={sv['precision_pct']:.2f}% F1={sv['f1_pct']:.2f}% FP={sv['fp']}")

    per_adv = {}
    tau_main = best_tau_strict
    for code in ADV_ATTACKS:
        m_c = np.array([a == code for a in a_atks])
        per_adv[code] = {
            f'tau_{tau_main:.2f}': round(float(np.mean(a_pos[m_c] >= tau_main) * 100.0), 2),
            'tau_0.65': round(float(np.mean(a_pos[m_c] >= 0.65) * 100.0), 2),
            'tau_0.70': round(float(np.mean(a_pos[m_c] >= 0.70) * 100.0), 2),
        }
    print("  Per-attack Hard 18 (V3-Bal @0.65 / @0.70 / @val_strict):")
    for code in ADV_ATTACKS:
        print(f"    {code:<12}: {per_adv[code]}")

    # Combined 28-attack (19,832 std + 4,824 adv = 24,656)
    comb_top1 = round((len(t_qs) * 100.0 + len(a_qs) * at1) / (len(t_qs) + len(a_qs)), 2)
    comb_rec = {}
    for tau in sorted(set([0.65, 0.70, 0.72, best_tau_val, best_tau_strict])):
        tp_s = int(np.sum(t_pos >= tau))
        tp_a = int(np.sum(a_pos >= tau))
        comb_rec[str(tau)] = round((tp_s + tp_a) / (len(t_pos) + len(a_pos)) * 100.0, 2)
    print(f"\n  [Combined 28-Attack V3-Bal] Top1={comb_top1:.2f}% | Combined Recall by tau={comb_rec}")

    out = {
        'val_calibration': {
            'tau_zero_clean_fp': best_tau_val,
            'val_f1_zero_clean_fp': best_f1_val,
            'tau_max_strict_val_f1': best_tau_strict,
            'val_f1_max_strict': best_f1_strict,
        },
        'standard_ucid_v3_bal_sweeps': std_sweeps,
        'standard_ucid_v3_bal_1338_gallery': {'top1_pct': t1_1338, 'top5_pct': t5_1338, 'mrr': mrr_1338},
        'copydays_10_atk_v3_bal': cd_atk_res,
        'copydays_strong_v3_bal': cd_str_res,
        'copydays_combined_v3_bal': cd_cmb_res,
        'flowers_8189_v3_bal_fp': {'total_pairs': tot_fl, 'fp_by_tau': fl_fp},
        'hard_18_attack_v3_bal': {
            'roc_auc': a_cm['roc_auc'], 'eer_pct': a_cm['eer_pct'],
            'top1_pct': at1, 'top5_pct': at5, 'mrr': amrr,
            'sweeps': a_sw, 'per_attack': per_adv
        },
        'combined_28_attack_v3_bal': {
            'top1_pct': comb_top1,
            'recall_by_tau': comb_rec
        }
    }
    with open(OUT_JSON, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved complete V3-Bal report to: {OUT_JSON}")


if __name__ == '__main__':
    main()
