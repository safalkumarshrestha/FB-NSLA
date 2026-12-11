"""
FB-NSLA + Open-World Semi-Supervised CL (PyTorch Implementation)
Designed for Domain-Incremental & Open-World Network Intrusion Detection (CICIDS-2017, UNSW-NB15).

Combines:
  - Fixed parameter budget (R_max rank pool + frozen Task-1 backbone)
  - Constant O(1) prototype/replay memory (|M| <= B_mem)
  - Exact null-space projection (P_perp = I - U_old @ U_old.T) + isolated task slices
  - Open-world confidence + memory-vote auto-labeling & teacher-student distillation
  - Chronological CSV DataLoader for CICIDS-2017 / UNSW-NB15
"""

import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# 1. Chronological NIDS CSV Loader (CICIDS-2017 / UNSW-NB15)
# ---------------------------------------------------------------------------
def load_nids_csv_task(
    csv_path: str,
    label_col: str = "Label",
    benign_token: str = "BENIGN",
    drop_cols: Optional[List[str]] = None,
    scaler_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Loads a single day/domain CSV, binarizes labels (0=benign, 1=attack), and standardizes."""
    df = pd.read_csv(csv_path)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    y_raw = df[label_col].astype(str).str.strip()
    y = (y_raw != benign_token).astype(np.int64).to_numpy()

    cols_to_drop = [label_col] + (drop_cols or [])
    X_df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors="ignore")
    X = X_df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)

    if scaler_stats is None:
        mean = X.mean(axis=0, keepdims=True)
        std = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
        scaler_stats = (mean, std)
    else:
        mean, std = scaler_stats

    X_norm = (X - mean) / std
    return X_norm, y, scaler_stats


def make_semi_supervised_split(
    X: np.ndarray,
    y: np.ndarray,
    labeled_ratio: float = 0.20,
    batch_size: int = 512,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """Splits a task into labeled (<= 20%) and unlabeled DataLoaders."""
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_lab = max(1, int(n * labeled_ratio))

    lab_idx, unlab_idx = idx[:n_lab], idx[n_lab:]
    ds_lab = TensorDataset(torch.from_numpy(X[lab_idx]), torch.from_numpy(y[lab_idx]))
    ds_unlab = TensorDataset(torch.from_numpy(X[unlab_idx]))
    return (
        DataLoader(ds_lab, batch_size=batch_size, shuffle=True),
        DataLoader(ds_unlab, batch_size=batch_size, shuffle=True),
    )


# ---------------------------------------------------------------------------
# 2. Fixed-Budget Null-Space Low-Rank Adapter Layer
# ---------------------------------------------------------------------------
class FBNSLALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, r_max: int = 24, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r_max = r_max

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

        self.A_pool = nn.Parameter(torch.zeros(r_max, in_features), requires_grad=False)
        self.B_pool = nn.Parameter(torch.zeros(out_features, r_max), requires_grad=False)

        self.register_buffer("U_old", torch.zeros(in_features, 0))
        self.register_buffer("P_perp", torch.eye(in_features))
        self.used_rank = 0
        self.task_slices: List[Tuple[int, int]] = [(0, 0)]
        self.active_slice: Optional[Tuple[int, int]] = None

    def freeze_base(self) -> None:
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def allocate_task_slice(self, rank_alloc: int = 3) -> Tuple[int, int]:
        if self.used_rank + rank_alloc <= self.r_max:
            s, e = self.used_rank, self.used_rank + rank_alloc
            self.used_rank = e
        else:
            norms = [torch.norm(self.B_pool[:, s:e]).item() for (s, e) in self.task_slices[1:]]
            recycle_idx = int(torch.tensor(norms).argmin().item()) + 1
            s, e = self.task_slices[recycle_idx]

        self.task_slices.append((s, e))
        with torch.no_grad():
            a_init = torch.randn(e - s, self.in_features, device=self.A_pool.device) * 0.1
            self.A_pool[s:e].copy_(a_init @ self.P_perp)
            self.B_pool[:, s:e].normal_(0.0, 0.1)

        self.A_pool.requires_grad_(True)
        self.B_pool.requires_grad_(True)
        self.active_slice = (s, e)
        return s, e

    @torch.no_grad()
    def project_and_mask_grads(self) -> None:
        if self.active_slice is None:
            return
        s, e = self.active_slice
        if self.A_pool.grad is not None:
            grad_a = torch.zeros_like(self.A_pool.grad)
            grad_a[s:e] = self.A_pool.grad[s:e] @ self.P_perp
            self.A_pool.grad.copy_(grad_a)
        if self.B_pool.grad is not None:
            grad_b = torch.zeros_like(self.B_pool.grad)
            grad_b[:, s:e] = self.B_pool.grad[:, s:e]
            self.B_pool.grad.copy_(grad_b)

    @torch.no_grad()
    def enforce_null_space(self) -> None:
        if self.active_slice is not None:
            s, e = self.active_slice
            self.A_pool[s:e].copy_(self.A_pool[s:e] @ self.P_perp)

    @torch.no_grad()
    def update_subspace(self, x_samples: torch.Tensor, energy_thresh: float = 0.85, min_free_dims: int = 8) -> None:
        x_t = x_samples.T
        x_res = x_t - self.U_old @ (self.U_old.T @ x_t) if self.U_old.shape[1] > 0 else x_t
        U_new, S_new, _ = torch.linalg.svd(x_res, full_matrices=False)
        total_e = torch.sum(S_new ** 2).item()
        max_cols = max(0, self.in_features - min_free_dims)
        if total_e > 1e-8 and self.U_old.shape[1] < max_cols:
            cum_e = torch.cumsum(S_new ** 2, dim=0) / total_e
            k = int(torch.searchsorted(cum_e, energy_thresh).item()) + 1
            k = min(k, max_cols - self.U_old.shape[1])
            if k > 0:
                u_cat = torch.cat([self.U_old, U_new[:, :k]], dim=1)
                q, _ = torch.linalg.qr(u_cat)
                self.U_old = q
        self.P_perp.copy_(torch.eye(self.in_features, device=self.P_perp.device) - self.U_old @ self.U_old.T)

    def forward(self, x: torch.Tensor, task_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if len(self.task_slices) <= 1:
            return out

        if task_ids is None and self.active_slice is not None:
            s, e = self.active_slice
            if e > s:
                return out + F.relu(x @ self.A_pool[s:e].T) @ self.B_pool[:, s:e].T
            return out

        if task_ids is not None:
            out = out.clone()
            for t_idx in torch.unique(task_ids):
                t = int(t_idx.item())
                if t == 0:
                    continue
                s, e = self.task_slices[t]
                if e > s:
                    mask = task_ids == t_idx
                    out[mask] += F.relu(x[mask] @ self.A_pool[s:e].T) @ self.B_pool[:, s:e].T
        return out


# ---------------------------------------------------------------------------
# 3. FB-NSLA Network with Open-World Memory Agreement Auto-Labeler
# ---------------------------------------------------------------------------
class FBNSLANet(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 128, r_max: int = 24, b_mem: int = 500):
        super().__init__()
        self.in_dim = in_dim
        self.b_mem = b_mem
        self.adapter_layer = FBNSLALinear(in_dim, hid_dim, r_max=r_max)
        self.head = nn.Linear(hid_dim, 1)

        self.tau_lock = 0.88
        self.p_lock = 0.85
        self.register_buffer("mu_ben", torch.zeros(1, in_dim))
        self.has_mu_ben = False
        self.slice_heads = nn.ModuleList()
        self.task_atk_mem_norm: List[torch.Tensor] = []
        self.task_subspaces: List[torch.Tensor] = []
        self.mem_x: Optional[torch.Tensor] = None
        self.mem_y: Optional[torch.Tensor] = None

    @torch.no_grad()
    def route_tasks(self, x: torch.Tensor) -> torch.Tensor:
        t_cur = len(self.task_atk_mem_norm)
        if t_cur <= 1:
            return torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        x_n = F.normalize(x, dim=1)
        routed = torch.full((x.shape[0],), -1, dtype=torch.long, device=x.device)
        for j, atk_mem in enumerate(self.task_atk_mem_norm):
            claim = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
            if len(atk_mem) > 0:
                max_sim = torch.max(x_n @ atk_mem.to(x.device).T, dim=1).values
                claim = max_sim >= self.tau_lock
            if self.p_lock is not None:
                t_ids = torch.full((x.shape[0],), j, dtype=torch.long, device=x.device)
                hj = F.relu(self.adapter_layer(x, task_ids=t_ids))
                hd = self.head if (j == 0 or len(self.slice_heads) == 0) else self.slice_heads[j - 1]
                pj = torch.sigmoid(hd(hj).squeeze(-1))
                claim = claim | (pj >= self.p_lock)
            routed[(routed == -1) & claim] = j
        unclaimed = routed == -1
        if torch.any(unclaimed):
            xu = x[unclaimed] - self.mu_ben.to(x.device) if self.has_mu_ben else x[unclaimed]
            x_norm2 = torch.clamp(torch.sum(xu ** 2, dim=1, keepdim=True), min=1e-8)
            scores = torch.cat(
                [torch.sum((xu @ v.to(x.device)) ** 2, dim=1, keepdim=True) / x_norm2 for v in self.task_subspaces],
                dim=1,
            )
            routed[unclaimed] = torch.argmax(scores, dim=1)
        return routed

    def forward(self, x: torch.Tensor, training_task: bool = False) -> torch.Tensor:
        if training_task:
            h = F.relu(self.adapter_layer(x, task_ids=None))
            active_head = self.slice_heads[-1] if len(self.slice_heads) > 0 else self.head
            return active_head(h).squeeze(-1)
        task_ids = self.route_tasks(x)
        h = F.relu(self.adapter_layer(x, task_ids=task_ids))
        if len(self.slice_heads) == 0:
            return self.head(h).squeeze(-1)
        out = torch.empty(x.shape[0], device=x.device, dtype=h.dtype)
        for t_idx in torch.unique(task_ids):
            t = int(t_idx.item())
            mask = task_ids == t_idx
            hd = self.head if t == 0 else self.slice_heads[t - 1]
            out[mask] = hd(h[mask]).squeeze(-1)
        return out

    @torch.no_grad()
    def open_world_autolabel(
        self,
        x_unlabeled: torch.Tensor,
        conf_thresh: float = 0.90,
        cos_dist_thresh: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        SOUL-style two-step agreement check for unlabeled open-world traffic:
          1. Confidence filter: |p - 0.5| >= (conf_thresh - 0.5)
          2. Cosine-distance majority vote against bounded Prototype Buffer M
        Returns (x_agreed, y_agreed, x_novel_unknown).
        """
        probs = torch.sigmoid(self.forward(x_unlabeled, training_task=False))
        preds = (probs >= 0.5).long()
        conf = torch.maximum(probs, 1.0 - probs)
        high_conf = conf >= conf_thresh

        if self.mem_x is None or not torch.any(high_conf):
            return (
                torch.empty((0, self.in_dim), device=x_unlabeled.device),
                torch.empty((0,), dtype=torch.long, device=x_unlabeled.device),
                x_unlabeled,
            )

        x_cand = x_unlabeled[high_conf]
        y_cand = preds[high_conf]

        # Cosine distance to bounded memory exemplars
        x_n = F.normalize(x_cand, dim=1)
        m_n = F.normalize(self.mem_x.to(x_unlabeled.device), dim=1)
        cos_sim = x_n @ m_n.T
        cos_dist = 1.0 - cos_sim

        within = cos_dist < cos_dist_thresh
        mem_votes = torch.zeros_like(y_cand, dtype=torch.float32)
        has_neighbor = torch.any(within, dim=1)

        m_y = self.mem_y.to(x_unlabeled.device).float()
        for i in range(len(x_cand)):
            if has_neighbor[i]:
                mem_votes[i] = m_y[within[i]].mean()
        mem_pred = (mem_votes >= 0.5).long()

        agreed = has_neighbor & (mem_pred == y_cand)
        novel_mask = torch.ones(len(x_unlabeled), dtype=torch.bool, device=x_unlabeled.device)
        hc_indices = torch.where(high_conf)[0]
        novel_mask[hc_indices[agreed]] = False

        return x_cand[agreed], y_cand[agreed], x_unlabeled[novel_mask]

    @torch.no_grad()
    def finalize_task(self, x_task: torch.Tensor, y_task: torch.Tensor, per_task_cap: int = 64) -> None:
        if len(self.task_subspaces) == 0:
            self.adapter_layer.freeze_base()
            self.head.weight.requires_grad_(False)
            self.head.bias.requires_grad_(False)

        atk_idx = torch.where(y_task == 1)[0]
        ben_idx = torch.where(y_task == 0)[0]
        if not self.has_mu_ben and len(ben_idx) > 0:
            self.mu_ben.copy_(x_task[ben_idx].mean(dim=0, keepdim=True).to(self.mu_ben.device))
            self.has_mu_ben = True
        n_atk = min(len(atk_idx), per_task_cap // 2)
        n_ben = min(len(ben_idx), per_task_cap - n_atk)
        sel = torch.cat([
            atk_idx[torch.randperm(len(atk_idx))[:n_atk]],
            ben_idx[torch.randperm(len(ben_idx))[:n_ben]],
        ])
        x_sel, y_sel = x_task[sel], y_task[sel]

        if self.mem_x is None:
            self.mem_x, self.mem_y = x_sel, y_sel
        else:
            self.mem_x = torch.cat([self.mem_x, x_sel], dim=0)
            self.mem_y = torch.cat([self.mem_y, y_sel], dim=0)
            if len(self.mem_x) > self.b_mem:
                keep = torch.randperm(len(self.mem_x))[: self.b_mem]
                self.mem_x, self.mem_y = self.mem_x[keep], self.mem_y[keep]

        x_atk = x_task[atk_idx[:n_atk]]
        self.task_atk_mem_norm.append(F.normalize(x_atk, dim=1).detach() if len(x_atk) > 0 else torch.empty((0, self.in_dim)))
        x_atk_c = (x_atk - self.mu_ben.to(x_atk.device)) if (len(x_atk) > 0 and self.has_mu_ben) else x_sel
        u_t, _, _ = torch.linalg.svd(x_atk_c.T, full_matrices=False)
        self.task_subspaces.append(u_t[:, : min(8, u_t.shape[1])].detach())
        self.adapter_layer.update_subspace(x_sel)


# ---------------------------------------------------------------------------
# 4. Semi-Supervised Training with Teacher-Student Distillation
# ---------------------------------------------------------------------------
def train_fb_nsla_semi_supervised(
    model: FBNSLANet,
    task_id: int,
    lab_loader: DataLoader,
    unlab_loader: Optional[DataLoader] = None,
    epochs: int = 30,
    lr: float = 1e-3,
    pos_weight: float = 5.0,
    distill_weight: float = 0.5,
    rank_alloc: int = 3,
    device: str = "cpu",
) -> None:
    model.to(device)
    teacher = copy.deepcopy(model).eval() if task_id > 0 else None
    if task_id > 0:
        model.adapter_layer.allocate_task_slice(rank_alloc=rank_alloc)
        new_hd = copy.deepcopy(model.head).to(device)
        for p in new_hd.parameters():
            p.requires_grad_(True)
        model.slice_heads.append(new_hd)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    all_x, all_y = [], []
    model.train()
    unlab_iter = iter(unlab_loader) if unlab_loader is not None else None

    for _ in range(epochs):
        for xb, yb in lab_loader:
            xb, yb = xb.to(device), yb.to(device).float()
            all_x.append(xb.detach())
            all_y.append(yb.detach().long())

            optimizer.zero_grad()
            logits = model(xb, training_task=(task_id > 0))
            loss = criterion(logits, yb)

            if teacher is not None and unlab_iter is not None:
                try:
                    (xu,) = next(unlab_iter)
                except StopIteration:
                    unlab_iter = iter(unlab_loader)
                    (xu,) = next(unlab_iter)
                xu = xu.to(device)
                with torch.no_grad():
                    t_probs = torch.sigmoid(teacher(xu, training_task=False))
                s_logits = model(xu, training_task=True)
                loss = loss + distill_weight * F.binary_cross_entropy_with_logits(s_logits, t_probs)

            loss.backward()
            if task_id > 0:
                model.adapter_layer.project_and_mask_grads()
            optimizer.step()
            if task_id > 0:
                model.adapter_layer.enforce_null_space()

    x_cat = torch.cat(all_x, dim=0)[:2000]
    y_cat = torch.cat(all_y, dim=0)[:2000]
    model.finalize_task(x_cat, y_cat)


# ---------------------------------------------------------------------------
# 5. End-to-End Chronological Runner (Seen + Open-World Tasks, AUT & CF)
# ---------------------------------------------------------------------------
def binary_pr_auc_torch(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    total_pos = int(np.sum(y_true == 1))
    if total_pos == 0:
        return 0.0
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / total_pos
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def compute_aut(scores: List[float]) -> float:
    if len(scores) < 2:
        return float(scores[0]) if scores else 0.0
    return float(sum(0.5 * (scores[k] + scores[k + 1]) for k in range(len(scores) - 1)) / (len(scores) - 1))


@torch.no_grad()
def evaluate_tasks(
    model: FBNSLANet,
    test_sets: List[Tuple[np.ndarray, np.ndarray]],
    upto_task: int,
    device: str = "cpu",
) -> Tuple[List[float], List[float]]:
    model.eval()
    accs, pr_aucs = [], []
    for j in range(upto_task + 1):
        X_te, y_te = test_sets[j]
        xt = torch.from_numpy(X_te).to(device)
        probs = torch.sigmoid(model(xt, training_task=False)).cpu().numpy()
        preds = (probs >= 0.5).astype(np.int64)
        accs.append(100.0 * float(np.mean(preds == y_te)))
        pr_aucs.append(binary_pr_auc_torch(y_te, probs))
    return accs, pr_aucs


def run_chronological_nids(
    csv_paths: List[str],
    seen_tasks: int = 2,
    labeled_ratio: float = 0.20,
    r_max: int = 24,
    b_mem: int = 500,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:
    scaler_stats = None
    tasks_data, test_sets = [], []

    for p in csv_paths:
        X, y, scaler_stats = load_nids_csv_task(p, scaler_stats=scaler_stats)
        split = int(0.8 * len(X))
        tasks_data.append((X[:split], y[:split]))
        test_sets.append((X[split:], y[split:]))

    in_dim = tasks_data[0][0].shape[1]
    model = FBNSLANet(in_dim=in_dim, hid_dim=128, r_max=r_max, b_mem=b_mem)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"FB-NSLA Initialized | Params: {total_params:,} | Buffer Cap: {b_mem} | Device: {device}")

    T = len(tasks_data)
    R = np.zeros((T, T))
    pr_history: List[List[float]] = []

    for t, (X_tr, y_tr) in enumerate(tasks_data):
        if t < seen_tasks:
            # Closed-world partially labeled task
            lab_loader, unlab_loader = make_semi_supervised_split(X_tr, y_tr, labeled_ratio=labeled_ratio)
        else:
            # Open-world task: auto-label via confidence + memory vote, request analyst for gap
            xt = torch.from_numpy(X_tr).to(device)
            x_agree, y_agree, x_novel = model.open_world_autolabel(xt)
            target_lab = max(1, int(len(X_tr) * labeled_ratio))
            gap = max(0, target_lab - len(x_agree))
            if gap > 0 and len(x_novel) > 0:
                # Simulate analyst labeling only the remaining budget gap from novel pool
                # (In production, route x_novel[:gap] to security analyst)
                idx_novel = np.arange(min(gap, len(X_tr)))
                x_lab = torch.cat([x_agree.cpu(), torch.from_numpy(X_tr[idx_novel])], dim=0)
                y_lab = torch.cat([y_agree.cpu(), torch.from_numpy(y_tr[idx_novel])], dim=0)
            else:
                x_lab, y_lab = x_agree.cpu(), y_agree.cpu()

            lab_loader = DataLoader(TensorDataset(x_lab, y_lab), batch_size=512, shuffle=True)
            unlab_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr)), batch_size=512, shuffle=True)

        train_fb_nsla_semi_supervised(model, t, lab_loader, unlab_loader, device=device)
        accs, prs = evaluate_tasks(model, test_sets, t, device=device)
        R[t, : t + 1] = accs
        pr_history.append(prs)
        print(f"After Task {t + 1}: Avg Acc = {np.mean(accs):.2f}% | Avg PR-AUC = {np.mean(prs):.4f}")

    forgetting = [np.max(R[j : T - 1, j]) - R[T - 1, j] for j in range(T - 1)]
    diag_pr = [pr_history[t][t] for t in range(T)]
    print(f"\nMean CF: {np.mean(forgetting):.2f} pp | Max CF: {np.max(forgetting):.2f} pp | AUT(PR-AUC): {compute_aut(diag_pr):.4f}")
    print("Accuracy Matrix R[after_task, eval_task] (%):")
    print(np.round(R, 2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run FB-NSLA on chronological NIDS CSVs.")
    parser.add_argument("--csvs", nargs="+", required=True, help="Ordered list of day/domain CSV paths.")
    parser.add_argument("--seen", type=int, default=2, help="Number of initial closed-world tasks.")
    parser.add_argument("--ratio", type=float, default=0.20, help="Target labeled ratio (<= 0.20).")
    args = parser.parse_args()
    run_chronological_nids(args.csvs, seen_tasks=args.seen, labeled_ratio=args.ratio)