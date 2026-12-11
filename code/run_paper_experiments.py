"""
Complete Paper Experimental Suite:
  1. Strong CL Baselines (LwF, GPM, DER++ with B=200) + FB-NSLA v3 across NSL-KDD, UNSW-NB15, CIC-IDS2017
     with Accuracy, Attack PR-AUC, Macro-F1, TPR, FPR, Mean CF, Max CF, and Inference Latency (us/flow).
  2. Sensitivity Ablation on tau_lock and p_lock (NSL-KDD & UNSW-NB15).
  3. T=8 Real-Traffic Rank-Recycling Stress Test on UNSW-NB15 (r_max=24, rank_alloc=6 -> 7*6=42 > 24).
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fb_nsla_v3_real import FBNSLAv3, load_nsl_kdd, load_unsw_nb15, sigmoid, binary_pr_auc, compute_cf
from test_fb_nsla_cicids2017 import load_cicids2017_4day


def compute_soc_metrics(y_true, probs, thr=0.5):
    pred = (probs >= thr).astype(np.int64)
    tp = np.sum((pred == 1) & (y_true == 1))
    tn = np.sum((pred == 0) & (y_true == 0))
    fp = np.sum((pred == 1) & (y_true == 0))
    fn = np.sum((pred == 0) & (y_true == 1))
    acc = 100.0 * (tp + tn) / max(1, len(y_true))
    tpr = 100.0 * tp / max(1, tp + fn)
    fpr = 100.0 * fp / max(1, fp + tn)
    f1_pos = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    f1_neg = (2.0 * tn) / max(1, 2 * tn + fn + fp)
    macro_f1 = 50.0 * (f1_pos + f1_neg)
    return acc, macro_f1, tpr, fpr


class CLBaselineMLP:
    """Unified MLP supporting LwF, GPM, and DER++ (B_mem=200) under <= 8,000 params."""

    def __init__(self, in_dim, hid_dim=64, mode="derpp", b_mem=200, seed=42):
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.mode = mode  # "lwf", "gpm", "derpp"
        self.b_mem = b_mem
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_dim), (in_dim, hid_dim))
        self.b1 = np.zeros(hid_dim)
        self.Wh = rng.normal(0, np.sqrt(2.0 / hid_dim), (hid_dim, 1))
        self.bh = np.zeros(1)

        # GPM state
        self.U1 = np.zeros((in_dim, 0), dtype=np.float64)
        self.P1 = np.eye(in_dim, dtype=np.float64)
        # LwF teacher
        self.old_params = None
        # DER++ buffer
        self.mem_x, self.mem_y, self.mem_z = [], [], []

    def param_count(self):
        return self.W1.size + self.b1.size + self.Wh.size + self.bh.size

    def _logits(self, X, params=None):
        W1, b1, Wh, bh = (self.W1, self.b1, self.Wh, self.bh) if params is None else params
        pre = X @ W1 + b1
        h = np.maximum(0.0, pre)
        return (h @ Wh + bh).ravel(), pre, h

    def predict_proba(self, X):
        return sigmoid(self._logits(X)[0])

    def fit_task(self, task_id, X, y, epochs=25, lr=0.008, batch_size=256):
        rng = np.random.default_rng(100 + task_id)
        n = len(X)
        pos_w = min(6.0, max(1.0, float(np.sum(y == 0) / max(1, np.sum(y == 1)))))
        m = {k: 0.0 for k in ["W1", "b1", "Wh", "bh"]}
        v = {k: 0.0 for k in ["W1", "b1", "Wh", "bh"]}
        step = 0

        if self.mode == "derpp" and len(self.mem_x) > 0:
            Xm = np.vstack(self.mem_x)
            ym = np.concatenate(self.mem_y)
            zm = np.concatenate(self.mem_z)
        else:
            Xm = ym = zm = None

        for _ in range(epochs):
            idx = rng.permutation(n)
            for start in range(0, n, batch_size):
                step += 1
                b = idx[start : start + batch_size]
                Xb, yb = X[b], y[b]
                logits, pre, h = self._logits(Xb)
                probs = sigmoid(logits)
                w = np.where(yb == 1, pos_w, 1.0)
                dl = (w * (probs - yb) / len(Xb))[:, None]

                if self.mode == "lwf" and self.old_params is not None:
                    z_old, _, _ = self._logits(Xb, self.old_params)
                    p_old = sigmoid(z_old)
                    dl += 0.5 * ((probs - p_old) / len(Xb))[:, None]

                grads = {"Wh": h.T @ dl, "bh": np.sum(dl, axis=0)}
                dp = (dl @ self.Wh.T) * (pre > 0)
                grads["W1"] = Xb.T @ dp
                grads["b1"] = np.sum(dp, axis=0)

                if self.mode == "derpp" and Xm is not None:
                    mb = rng.choice(len(Xm), min(64, len(Xm)), replace=False)
                    Xmb, ymb, zmb = Xm[mb], ym[mb], zm[mb]
                    lm, prem, hm = self._logits(Xmb)
                    pm = sigmoid(lm)
                    dlm = (0.5 * (pm - ymb) + 0.5 * (lm - zmb))[:, None] / len(Xmb)
                    grads["Wh"] += hm.T @ dlm
                    grads["bh"] += np.sum(dlm, axis=0)
                    dpm = (dlm @ self.Wh.T) * (prem > 0)
                    grads["W1"] += Xmb.T @ dpm
                    grads["b1"] += np.sum(dpm, axis=0)

                if self.mode == "gpm" and self.U1.shape[1] > 0:
                    grads["W1"] = self.P1 @ grads["W1"]

                for k, param in [("W1", self.W1), ("b1", self.b1), ("Wh", self.Wh), ("bh", self.bh)]:
                    g = np.clip(grads[k], -5.0, 5.0)
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * (g ** 2)
                    param -= lr * (m[k] / (1.0 - 0.9 ** step)) / (np.sqrt(v[k] / (1.0 - 0.999 ** step)) + 1e-8)

        if self.mode == "lwf":
            self.old_params = (self.W1.copy(), self.b1.copy(), self.Wh.copy(), self.bh.copy())
        elif self.mode == "gpm":
            sub = rng.choice(len(X), min(256, len(X)), replace=False)
            Xs = X[sub].T
            X_res = Xs - self.U1 @ (self.U1.T @ Xs) if self.U1.shape[1] > 0 else Xs
            U_new, S_new, _ = np.linalg.svd(X_res, full_matrices=False)
            tot = np.sum(S_new ** 2)
            max_cols = max(0, self.in_dim - 10)
            if tot > 1e-8 and self.U1.shape[1] < max_cols:
                cum = np.cumsum(S_new ** 2) / tot
                k = min(int(np.searchsorted(cum, 0.80)) + 1, max_cols - self.U1.shape[1])
                if k > 0:
                    self.U1, _ = np.linalg.qr(np.hstack([self.U1, U_new[:, :k]]))
            self.P1 = np.eye(self.in_dim) - self.U1 @ self.U1.T
        elif self.mode == "derpp":
            cap = self.b_mem // 4
            sel = rng.choice(len(X), min(cap, len(X)), replace=False)
            self.mem_x.append(X[sel])
            self.mem_y.append(y[sel])
            self.mem_z.append(self._logits(X[sel])[0])


def evaluate_suite(name, tasks, in_dim, r_max=24):
    T = len(tasks)
    hid_base = 80 if in_dim == 78 else 64
    models = [
        ("LwF", CLBaselineMLP(in_dim, hid_dim=hid_base, mode="lwf", seed=42), False),
        ("GPM", CLBaselineMLP(in_dim, hid_dim=hid_base, mode="gpm", seed=42), False),
        ("DER++ (B=200)", CLBaselineMLP(in_dim, hid_dim=hid_base, mode="derpp", b_mem=200, seed=42), False),
        ("FB-NSLA v3", FBNSLAv3(in_dim, hid_dim=64, r_max=r_max, b_mem=200, tau_lock=0.88, p_lock=0.85, seed=42), True),
    ]
    print(f"=== {name} (T={T}, in_dim={in_dim}) ===", flush=True)
    for mname, model, is_nsla in models:
        R = np.zeros((T, T))
        for t in range(T):
            X_tr, y_tr, _, _ = tasks[t]
            if is_nsla:
                ra = 4 if "r=4" in mname else 6
                model.fit_task(t, X_tr, y_tr, rank_alloc=ra, epochs=25, lr=0.008)
            else:
                model.fit_task(t, X_tr, y_tr, epochs=25, lr=0.008)
            for j in range(t + 1):
                _, _, X_te, y_te = tasks[j]
                p = model.predict_proba(X_te)
                R[t, j] = 100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te)

        m_cf, x_cf = compute_cf(R)
        f1s, tprs, fprs, prs = [], [], [], []
        tot_flows = 0
        t0 = time.perf_counter()
        for j in range(T):
            _, _, X_te, y_te = tasks[j]
            tot_flows += len(X_te)
            p = model.predict_proba(X_te)
            _, mf1, tpr, fpr = compute_soc_metrics(y_te, p)
            f1s.append(mf1); tprs.append(tpr); fprs.append(fpr); prs.append(binary_pr_auc(y_te, p))
        us_per_flow = 1e6 * (time.perf_counter() - t0) / max(1, tot_flows)
        print(
            f"{mname:14s} | P={model.param_count():4d} | Acc={np.mean(R[-1]):6.2f}% | "
            f"PR={np.mean(prs):.4f} | F1={np.mean(f1s):6.2f}% | TPR={np.mean(tprs):6.2f}% | "
            f"FPR={np.mean(fprs):5.2f}% | CF={m_cf:5.2f}/{x_cf:5.2f} pp | {us_per_flow:5.2f} us/flow",
            flush=True,
        )
    print("", flush=True)


def run_8task_unsw_recycling(seed=42):
    rng = np.random.default_rng(seed)
    df = pd.read_csv("artifacts/file_generation/ttl=63d/intermediate/unsw_nb15/UNSW_NB15_training-set.csv")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    y_cat = df["attack_cat"].astype(str).str.strip().to_numpy()
    X_all = df.drop(columns=["id", "label", "attack_cat"], errors="ignore").select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
    skewed = np.abs(X_all).max(axis=0) > 100.0
    X_all[:, skewed] = np.log1p(np.maximum(0.0, X_all[:, skewed]))
    mean, std = X_all.mean(0, keepdims=True), np.maximum(X_all.std(0, keepdims=True), 1e-6)
    X_all = np.clip((X_all - mean) / std, -10.0, 10.0)

    n_idx = np.where(y_cat == "Normal")[0]
    rng.shuffle(n_idx)
    sp = np.array_split(n_idx, 8)
    fams = [{"Generic"}, {"Exploits"}, {"DoS"}, {"Fuzzers"}, {"Reconnaissance"}, {"Analysis"}, {"Backdoor"}, {"Shellcode", "Worms"}]
    tasks = []
    for t, fam in enumerate(fams):
        idx = np.concatenate([sp[t], np.where(np.isin(y_cat, list(fam)))[0]])
        rng.shuffle(idx)
        X, y = X_all[idx], (y_cat[idx] != "Normal").astype(np.int64)
        s = int(0.8 * len(X))
        tasks.append((X[:s], y[:s], X[s:], y[s:]))

    print("=== 8-Task Real UNSW-NB15 Rank-Recycling Stress Test (r_max=24, rank_alloc=6 -> 7*6=42 > 24) ===")
    for mname, model, is_nsla in [
        ("DER++ (B=200)", CLBaselineMLP(X_all.shape[1], hid_dim=64, mode="derpp", b_mem=200, seed=42), False),
        ("FB-NSLA v3 (r=6)", FBNSLAv3(X_all.shape[1], hid_dim=64, r_max=24, b_mem=200, tau_lock=0.88, p_lock=0.85, seed=42), True),
        ("FB-NSLA v3 (r=4)", FBNSLAv3(X_all.shape[1], hid_dim=64, r_max=24, b_mem=200, tau_lock=0.88, p_lock=0.85, seed=42), True),
    ]:
        T = len(tasks)
        R = np.zeros((T, T))
        for t in range(T):
            X_tr, y_tr, _, _ = tasks[t]
            if is_nsla:
                ra = 4 if "r=4" in mname else 6
                model.fit_task(t, X_tr, y_tr, rank_alloc=ra, epochs=25, lr=0.008)
            else:
                model.fit_task(t, X_tr, y_tr, epochs=25, lr=0.008)
            for j in range(t + 1):
                _, _, X_te, y_te = tasks[j]
                p = model.predict_proba(X_te)
                R[t, j] = 100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te)
        m_cf, x_cf = compute_cf(R)
        print(f"{mname:14s} | Params={model.param_count():4d}/8000 | Final Acc={np.mean(R[-1]):6.2f}% | Mean CF={m_cf:5.2f} pp | Max CF={x_cf:5.2f} pp", flush=True)


def run_ablation():
    nsl_tasks, nsl_dim = load_nsl_kdd(42)
    unsw_tasks, unsw_dim = load_unsw_nb15(42)
    print("=== Sensitivity Ablation (tau_lock, p_lock) ===", flush=True)
    for tau, pl in [(0.82, 0.85), (0.88, 0.85), (0.92, 0.85), (0.88, None), (0.88, 0.80), (0.88, 0.90)]:
        for dname, tasks, ind in [("NSL-KDD", nsl_tasks, nsl_dim), ("UNSW-NB15", unsw_tasks, unsw_dim)]:
            T = len(tasks)
            model = FBNSLAv3(ind, hid_dim=64, r_max=24, b_mem=200, tau_lock=tau, p_lock=pl, seed=42)
            R = np.zeros((T, T))
            for t in range(T):
                X_tr, y_tr, _, _ = tasks[t]
                ra = 4 if "r=4" in mname else 6
                model.fit_task(t, X_tr, y_tr, rank_alloc=ra, epochs=25, lr=0.008)
                for j in range(t + 1):
                    _, _, X_te, y_te = tasks[j]
                    p = model.predict_proba(X_te)
                    R[t, j] = 100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te)
            m_cf, x_cf = compute_cf(R)
            print(f"{dname:10s} tau={tau:.2f} pl={str(pl):4s} | Acc={np.mean(R[-1]):6.2f}% | Mean CF={m_cf:5.2f} pp | Max CF={x_cf:5.2f} pp", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["nsl_unsw", "cic", "stress", "ablation"], required=True)
    args = ap.parse_args()
    if args.part == "nsl_unsw":
        t1, d1 = load_nsl_kdd(42)
        evaluate_suite("NSL-KDD", t1, d1, r_max=24)
        t2, d2 = load_unsw_nb15(42)
        evaluate_suite("UNSW-NB15", t2, d2, r_max=24)
    elif args.part == "cic":
        t3, d3 = load_cicids2017_4day(42)
        evaluate_suite("CIC-IDS2017", t3, d3, r_max=18)
    elif args.part == "stress":
        run_8task_unsw_recycling(42)
    elif args.part == "ablation":
        run_ablation()