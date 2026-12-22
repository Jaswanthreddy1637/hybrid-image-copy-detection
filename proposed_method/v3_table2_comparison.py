"""
Computes Base-Paper Table 2 style statistics (Min, Max, Mean, SD) across all 10 attacks
on the 268 held-out test identities (19,832 queries) for:
  1. Proposed V3 (Cosine Similarity, higher is more similar, max=1.0)
  2. Base Paper Reimplementation (L2 Hash Distance, lower is more similar, min=0.0)
  3. Published Base Paper Table 2 (Yu et al., ACM TOMM 2024)
"""

import os
import json
import numpy as np
import pandas as pd
import faiss

MYWORK_DIR = r"C:\Users\jaswa\Downloads\Honors\MyWork"
V3_CSV     = os.path.join(MYWORK_DIR, "proposed_method", "v3_descriptors.csv")
BASE_CSV   = os.path.join(MYWORK_DIR, "base_paper", "base_method_matlab_hashes.csv")
MANIFEST   = os.path.join(MYWORK_DIR, "dataset_split_manifest.json")
OUT_JSON   = os.path.join(MYWORK_DIR, "proposed_method", "v3_table2_comparison.json")

ATTACK_CODES = ['SN', 'SPN', 'GC', 'BA', 'CA', 'GLF', 'JC', 'IS', 'WE', 'CO']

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


def get_attack(fname):
    for a in ATTACK_CODES:
        if f'_{a}_' in fname:
            return a
    return None


def main():
    with open(MANIFEST, 'r') as f:
        test_ids = set(str(x) for x in json.load(f)['test_ids'])

    v3_df = pd.read_csv(V3_CSV)
    v3_names = v3_df.iloc[:, 0].tolist()
    v3_feats = np.ascontiguousarray(v3_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    faiss.normalize_L2(v3_feats)
    v3_map = {n: i for i, n in enumerate(v3_names)}

    base_df = pd.read_csv(BASE_CSV)
    base_names = base_df.iloc[:, 0].tolist()
    base_feats = np.ascontiguousarray(base_df.iloc[:, 1:].to_numpy(dtype=np.float32))
    base_map = {n: i for i, n in enumerate(base_names)}

    v3_vals = {a: [] for a in ATTACK_CODES}
    base_vals = {a: [] for a in ATTACK_CODES}

    for n in v3_names:
        bid = n.split('_')[0]
        if bid not in test_ids or n.endswith('_original.tif'):
            continue
        atk = get_attack(n)
        orig = f"{bid}_original.tif"
        if atk and orig in v3_map and n in base_map and orig in base_map:
            sim = float(np.dot(v3_feats[v3_map[n]], v3_feats[v3_map[orig]]))
            dist = float(np.linalg.norm(base_feats[base_map[n]] - base_feats[base_map[orig]]))
            v3_vals[atk].append(sim)
            base_vals[atk].append(dist)

    out = {}
    print(f"{'Atk':<4} | {'Pub Avg±SD':>14} | {'Reimpl Avg±SD':>15} | {'V3 Sim Avg±SD':>15} | {'V3 Min..Max':>15}")
    print("-" * 76)
    for atk in ATTACK_CODES:
        v = np.array(v3_vals[atk])
        b = np.array(base_vals[atk])
        pub = PAPER_TABLE_2[atk]
        out[atk] = {
            'published_base_l2': pub,
            'reimpl_base_l2': {
                'min': round(float(b.min()), 2),
                'max': round(float(b.max()), 2),
                'avg': round(float(b.mean()), 2),
                'sd': round(float(b.std()), 2)
            },
            'proposed_v3_cosine_sim': {
                'min': round(float(v.min()), 4),
                'max': round(float(v.max()), 4),
                'avg': round(float(v.mean()), 4),
                'sd': round(float(v.std()), 4)
            }
        }
        r = out[atk]['reimpl_base_l2']
        p = out[atk]['proposed_v3_cosine_sim']
        print(f"{atk:<4} | {pub['avg']:>5.2f} ± {pub['sd']:<5.2f} | {r['avg']:>6.2f} ± {r['sd']:<6.2f} | {p['avg']:>6.4f} ± {p['sd']:<6.4f} | {p['min']:.3f}..{p['max']:.3f}")

    with open(OUT_JSON, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_JSON}")


if __name__ == '__main__':
    main()
