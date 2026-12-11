"""
Real 4-Day Chronological CIC-IDS2017 Continual Learning Benchmark:
  Task 0: Tuesday WorkingHours (FTP-Patator, SSH-Patator Brute Force)
  Task 1: Thursday Morning (Web Attack: Brute Force, XSS, SQL Injection)
  Task 2: Friday Morning (Botnet ARES)
  Task 3: Friday Afternoon (DDoS LOIT)
Compares Naive Fine-Tuning, Replay + EWC (B=200), and FB-NSLA v3 (Centered + Lock).
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fb_nsla_v3_real import FBNSLAv3, sigmoid, binary_pr_auc, compute_cf


def load_cicids2017_4day(seed=42, max_per_day=120000):
    rng = np.random.default_rng(seed)
    base = "artifacts/file_generation/ttl=63d/intermediate/cicids2017"
    files = [
        "Tuesday-WorkingHours.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    ]
    raw_tasks = []
    feat_cols = None
    for fn in files:
        df = pd.read_csv(os.path.join(base, fn), low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        if feat_cols is None:
            feat_cols = [c for c in df.columns if c != "Label" and pd.api.types.is_numeric_dtype(df[c])]
        if len(df) > max_per_day:
            # Keep all attacks + stratified benign subsample
            atk_df = df[df["Label"].astype(str).str.strip().str.upper() != "BENIGN"]
            ben_df = df[df["Label"].astype(str).str.strip().str.upper() == "BENIGN"]
            n_ben = max(1000, max_per_day - len(atk_df))
            if len(ben_df) > n_ben:
                ben_df = ben_df.sample(n=n_ben, random_state=seed)
            df = pd.concat([atk_df, ben_df], ignore_index=True)

        X = df[feat_cols].to_numpy(dtype=np.float64)
        y = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(np.int64).to_numpy()
        idx = rng.permutation(len(X))
        X, y = X[idx], y[idx]
        raw_tasks.append((X, y))

    # Fit log1p + normalization strictly on Task 0 (no future leakage)
    X0 = raw_tasks[0][0]
    skewed = np.abs(X0).max(axis=0) > 100.0
    for i in range(len(raw_tasks)):
        Xi, yi = raw_tasks[i]
        Xi[:, skewed] = np.log1p(np.maximum(0.0, Xi[:, skewed]))
        raw_tasks[i] = (Xi, yi)

    mean = raw_tasks[0][0].mean(axis=0, keepdims=True)
    std = np.maximum(raw_tasks[0][0].std(axis=0, keepdims=True), 1e-6)

    tasks = []
    for Xi, yi in raw_tasks:
        Xi = np.clip((Xi - mean) / std, -10.0, 10.0)
        s = int(0.8 * len(Xi))
        tasks.append((Xi[:s], yi[:s], Xi[s:], yi[s:]))
    return tasks, len(feat_cols)


class BaselineMLP:
    def __init__(self, in_dim, hid_dim=80, b_mem=200, ewc_lambda=0.0, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_dim), (in_dim, hid_dim))
        self.b1 = np.zeros(hid_dim)
        self.Wh = rng.normal(0, np.sqrt(2.0 / hid_dim), (hid_dim, 1))
        self.bh = np.zeros(1)
        self.b_mem = b_mem
        self.ewc_lambda = ewc_lambda
        self.mem_x, self.mem_y = [], []
        self.fisher = None
        self.old_params = None

    def param_count(self):
        return self.W1.size + self.b1.size + self.Wh.size + self.bh.size

    def predict_proba(self, X):
        h = np.maximum(0.0, X @ self.W1 + self.b1)
        return sigmoid((h @ self.Wh + self.bh).ravel())

    def fit_task(self, task_id, X, y, epochs=25, lr=0.008, batch_size=256):
        rng = np.random.default_rng(100 + task_id)
        if len(self.mem_x) > 0 and self.ewc_lambda > 0:
            X_aug = np.vstack([X] + self.mem_x)
            y_aug = np.concatenate([y] + self.mem_y)
        else:
            X_aug, y_aug = X, y

        n = len(X_aug)
        pos_w = min(6.0, max(1.0, float(np.sum(y_aug == 0) / max(1, np.sum(y_aug == 1)))))
        m = {k: 0.0 for k in ["W1", "b1", "Wh", "bh"]}
        v = {k: 0.0 for k in ["W1", "b1", "Wh", "bh"]}
        step = 0
        for _ in range(epochs):
            idx = rng.permutation(n)
            for start in range(0, n, batch_size):
                step += 1
                b = idx[start : start + batch_size]
                Xb, yb = X_aug[b], y_aug[b]
                pre = Xb @ self.W1 + self.b1
                h = np.maximum(0.0, pre)
                probs = sigmoid((h @ self.Wh + self.bh).ravel())
                w = np.where(yb == 1, pos_w, 1.0)
                dl = (w * (probs - yb) / len(Xb))[:, None]
                grads = {"Wh": h.T @ dl, "bh": np.sum(dl, axis=0)}
                dp = (dl @ self.Wh.T) * (pre > 0)
                grads["W1"] = Xb.T @ dp
                grads["b1"] = np.sum(dp, axis=0)
                for k, param in [("W1", self.W1), ("b1", self.b1), ("Wh", self.Wh), ("bh", self.bh)]:
                    if self.fisher is not None and self.ewc_lambda > 0:
                        grads[k] += self.ewc_lambda * self.fisher[k] * (param - self.old_params[k])
                    g = np.clip(grads[k], -5.0, 5.0)
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * (g ** 2)
                    param -= lr * (m[k] / (1.0 - 0.9 ** step)) / (np.sqrt(v[k] / (1.0 - 0.999 ** step)) + 1e-8)

        if self.ewc_lambda > 0:
            sub = rng.choice(len(X), min(512, len(X)), replace=False)
            Xs, ys = X[sub], y[sub]
            pre = Xs @ self.W1 + self.b1
            h = np.maximum(0.0, pre)
            ps = sigmoid((h @ self.Wh + self.bh).ravel())
            dl = ((ps - ys) / len(Xs))[:, None]
            dp = (dl @ self.Wh.T) * (pre > 0)
            self.fisher = {
                "W1": (Xs.T @ dp) ** 2,
                "b1": np.sum(dp, axis=0) ** 2,
                "Wh": (h.T @ dl) ** 2,
                "bh": np.sum(dl, axis=0) ** 2,
            }
            self.old_params = {"W1": self.W1.copy(), "b1": self.b1.copy(), "Wh": self.Wh.copy(), "bh": self.bh.copy()}
            cap = self.b_mem // 4
            sel = rng.choice(len(X), min(cap, len(X)), replace=False)
            self.mem_x.append(X[sel])
            self.mem_y.append(y[sel])


def run_benchmark():
    tasks, in_dim = load_cicids2017_4day(seed=42)
    T = len(tasks)
    print(f"CIC-IDS2017 4-Day Stream | in_dim={in_dim} | Task sizes: {[len(t[0])+len(t[2]) for t in tasks]}")
    print(f"Attack ratios: {[round(float(np.mean(t[1])), 4) for t in tasks]}\n")

    configs = [
        ("Naive Fine-Tuning", BaselineMLP(in_dim, hid_dim=80, ewc_lambda=0.0, seed=42), False),
        ("Replay + EWC (B=200)", BaselineMLP(in_dim, hid_dim=80, b_mem=200, ewc_lambda=0.05, seed=42), False),
        ("FB-NSLA v3 (Centered+Lock)", FBNSLAv3(in_dim, hid_dim=64, r_max=18, b_mem=200, tau_lock=0.88, p_lock=0.85, seed=42), True),
    ]

    for name, model, is_nsla in configs:
        R = np.zeros((T, T))
        for t in range(T):
            X_tr, y_tr, _, _ = tasks[t]
            if is_nsla:
                model.fit_task(t, X_tr, y_tr, rank_alloc=6, epochs=25, lr=0.008)
            else:
                model.fit_task(t, X_tr, y_tr, epochs=25, lr=0.008)
            accs, prs = [], []
            for j in range(t + 1):
                _, _, X_te, y_te = tasks[j]
                p = model.predict_proba(X_te)
                accs.append(100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te))
                prs.append(binary_pr_auc(y_te, p))
            R[t, : t + 1] = accs
        m_cf, x_cf = compute_cf(R)
        print(
            f"{name:28s} | Params: {model.param_count():4d}/8000 | "
            f"Final Acc: {np.mean(R[-1]):6.2f}% | PR-AUC: {np.mean(prs):.4f} | "
            f"Mean CF: {m_cf:5.2f} pp | Max CF: {x_cf:5.2f} pp"
        )
        print(np.round(R, 2), "\n")


if __name__ == "__main__":
    run_benchmark()