"""
Multi-Seed Stability Check for FB-NSLA v3 (Centered Attack-Subspace + Chronological Lock)
Evaluates Final Accuracy, Attack PR-AUC, Mean CF, and Max CF (mean +/- std) across seeds.
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fb_nsla_v3_real import FBNSLAv3, load_nsl_kdd, load_unsw_nb15, binary_pr_auc, compute_cf
from test_fb_nsla_cicids2017 import load_cicids2017_4day


def eval_dataset(name, loader_fn, seeds, r_max=24, **loader_kw):
    accs_all, prs_all, mcf_all, xcf_all = [], [], [], []
    for seed in seeds:
        tasks, in_dim = loader_fn(seed=seed, **loader_kw)
        T = len(tasks)
        model = FBNSLAv3(in_dim=in_dim, hid_dim=64, r_max=r_max, b_mem=200, tau_lock=0.88, p_lock=0.85, seed=seed)
        R = np.zeros((T, T))
        prs = []
        for t in range(T):
            X_tr, y_tr, _, _ = tasks[t]
            model.fit_task(t, X_tr, y_tr, rank_alloc=6, epochs=25, lr=0.008)
            accs, prs = [], []
            for j in range(t + 1):
                _, _, X_te, y_te = tasks[j]
                p = model.predict_proba(X_te)
                accs.append(100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te))
                prs.append(binary_pr_auc(y_te, p))
            R[t, : t + 1] = accs
        m_cf, x_cf = compute_cf(R)
        accs_all.append(float(np.mean(R[-1])))
        prs_all.append(float(np.mean(prs)))
        mcf_all.append(m_cf)
        xcf_all.append(x_cf)
        print(f"  [{name} seed={seed:3d}] Acc={accs_all[-1]:6.2f}% | PR-AUC={prs_all[-1]:.4f} | Mean CF={m_cf:5.2f} pp | Max CF={x_cf:5.2f} pp", flush=True)

    print(
        f"SUMMARY {name:12s} (n={len(seeds)} seeds) | "
        f"Acc: {np.mean(accs_all):.2f} +/- {np.std(accs_all):.2f}% | "
        f"PR-AUC: {np.mean(prs_all):.4f} +/- {np.std(prs_all):.4f} | "
        f"Mean CF: {np.mean(mcf_all):.2f} +/- {np.std(mcf_all):.2f} pp | "
        f"Max CF: {np.mean(xcf_all):.2f} +/- {np.std(xcf_all):.2f} pp\n",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["all", "nsl_unsw", "cic"], default="all")
    args = p.parse_args()

    if args.dataset in ("all", "nsl_unsw"):
        eval_dataset("NSL-KDD", load_nsl_kdd, [42, 7, 123, 256, 999], r_max=24)
        eval_dataset("UNSW-NB15", load_unsw_nb15, [42, 7, 123, 256, 999], r_max=24)
    if args.dataset in ("all", "cic"):
        eval_dataset("CIC-IDS2017", load_cicids2017_4day, [42, 7, 123], r_max=18)