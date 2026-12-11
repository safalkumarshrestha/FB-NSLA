"""
Q1 Reviewer-Proofing Experiments:
1. Parameter-Matched Baselines (DER++ and SOUL-Base with hid_dim matched to FB-NSLA v3 ~5.3k-6.5k params)
2. Reversed Task-Order Permutation Check on NSL-KDD (U2R -> R2L -> Probe -> DoS)
3. Exact Precision & Operating-Point Comparison (FB-NSLA v3 vs. DER++)
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fb_nsla_v3_real import FBNSLAv3, load_nsl_kdd, load_unsw_nb15, binary_pr_auc, compute_cf
from run_paper_experiments import CLBaselineMLP, compute_soc_metrics
from run_q1_significance_and_soul import SOULBaseMLP


def eval_model(model, tasks, is_nsla=False):
    T = len(tasks)
    R = np.zeros((T, T))
    for t in range(T):
        X_tr, y_tr, _, _ = tasks[t]
        if is_nsla:
            model.fit_task(t, X_tr, y_tr, rank_alloc=6, epochs=25, lr=0.008)
        else:
            model.fit_task(t, X_tr, y_tr, epochs=25, lr=0.008)
        for j in range(t + 1):
            _, _, X_te, y_te = tasks[j]
            p = model.predict_proba(X_te)
            R[t, j] = 100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te)
    mcf, xcf = compute_cf(R)
    f1s, tprs, fprs, precs, prs = [], [], [], [], []
    for j in range(T):
        _, _, X_te, y_te = tasks[j]
        p = model.predict_proba(X_te)
        pred = (p >= 0.5).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y_te == 1)))
        fp = int(np.sum((pred == 1) & (y_te == 0)))
        prec = 100.0 * tp / max(1, tp + fp)
        _, mf1, tpr, fpr = compute_soc_metrics(y_te, p)
        f1s.append(mf1); tprs.append(tpr); fprs.append(fpr); precs.append(prec); prs.append(binary_pr_auc(y_te, p))
    return {
        "params": model.param_count(),
        "acc": float(np.mean(R[-1])),
        "pr": float(np.mean(prs)),
        "f1": float(np.mean(f1s)),
        "prec": float(np.mean(precs)),
        "tpr": float(np.mean(tprs)),
        "fpr": float(np.mean(fprs)),
        "mcf": mcf,
        "xcf": xcf,
    }


def main():
    print("=== 1. Parameter-Matched DER++ & SOUL-Base vs. FB-NSLA v3 ===", flush=True)
    configs = [
        ("NSL-KDD", load_nsl_kdd, 120),   # 120*(52+2)+1 = 6481 vs NSLA 6436
        ("UNSW-NB15", load_unsw_nb15, 128),  # 128*(39+2)+1 = 5249 vs NSLA 5292
    ]
    for dname, loader_fn, hid_match in configs:
        tasks, ind = loader_fn(42)
        m_nsla = FBNSLAv3(ind, hid_dim=64, r_max=24, b_mem=200, tau_lock=0.88, p_lock=0.85, seed=42)
        m_der = CLBaselineMLP(ind, hid_dim=hid_match, mode="derpp", b_mem=200, seed=42)
        m_soul = SOULBaseMLP(ind, hid_dim=hid_match, b_mem=200, seed=42)
        for name, mod, is_n in [
            ("FB-NSLA v3", m_nsla, True),
            (f"DER++ (h={hid_match})", m_der, False),
            (f"SOUL-Base (h={hid_match})", m_soul, False),
        ]:
            res = eval_model(mod, tasks, is_nsla=is_n)
            print(
                f"{dname:9s} | {name:18s} | P={res['params']:4d} | Acc={res['acc']:5.2f}% | "
                f"PR={res['pr']:.4f} | F1={res['f1']:5.2f}% | Prec={res['prec']:5.2f}% | "
                f"TPR={res['tpr']:5.2f}% | FPR={res['fpr']:4.2f}% | CF={res['mcf']:5.2f}/{res['xcf']:5.2f} pp",
                flush=True,
            )

    print("\n=== 2. Reversed Task-Order Check on NSL-KDD (U2R -> R2L -> Probe -> DoS) ===", flush=True)
    tasks_nsl, ind_nsl = load_nsl_kdd(42)
    rev_tasks = list(reversed(tasks_nsl))
    m_nsla_rev = FBNSLAv3(ind_nsl, hid_dim=64, r_max=24, b_mem=200, tau_lock=0.88, p_lock=0.85, seed=42)
    m_der_rev = CLBaselineMLP(ind_nsl, hid_dim=120, mode="derpp", b_mem=200, seed=42)
    for name, mod, is_n in [("FB-NSLA v3 (Rev)", m_nsla_rev, True), ("DER++ (Rev, h=120)", m_der_rev, False)]:
        res = eval_model(mod, rev_tasks, is_nsla=is_n)
        print(
            f"{name:20s} | P={res['params']:4d} | Acc={res['acc']:5.2f}% | "
            f"F1={res['f1']:5.2f}% | TPR={res['tpr']:5.2f}% | FPR={res['fpr']:4.2f}% | "
            f"CF={res['mcf']:5.2f}/{res['xcf']:5.2f} pp",
            flush=True,
        )


if __name__ == "__main__":
    main()