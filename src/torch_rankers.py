"""PyTorch rankers: pairwise logistic (linear) and ListNet (MLP), padded query batches."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler


def fit_scaler(train_candidates: pd.DataFrame, feature_cols: list[str]) -> StandardScaler:
    return StandardScaler().fit(train_candidates[feature_cols].to_numpy(dtype=np.float32))


def build_padded(candidates: pd.DataFrame, feature_cols: list[str], scaler: StandardScaler) -> dict:
    """Sort by (query_id, bm25_rank), scale, and pad each query to the same length."""
    cand = candidates.sort_values(["query_id", "bm25_rank"]).reset_index(drop=True)
    X = scaler.transform(cand[feature_cols].to_numpy(dtype=np.float32)).astype(np.float32)
    qids = []
    row_order = []
    for qid, g in cand.groupby("query_id", sort=True):
        qids.append(str(qid))
        row_order.append(g.index.to_numpy())
    max_len = max(len(ix) for ix in row_order)
    Q, d = len(qids), X.shape[1]
    Xp = np.zeros((Q, max_len, d), dtype=np.float32)
    mask = np.zeros((Q, max_len), dtype=bool)
    grades = np.zeros((Q, max_len), dtype=np.float32)
    for qi, ix in enumerate(row_order):
        n = len(ix)
        Xp[qi, :n] = X[ix]
        mask[qi, :n] = True
        grades[qi, :n] = cand.loc[ix, "rel"].to_numpy(dtype=np.float32)
    return {
        "X": torch.from_numpy(Xp),
        "mask": torch.from_numpy(mask),
        "grades": torch.from_numpy(grades),
        "qids": qids,
        "row_order": row_order,
        "max_len": max_len,
        "cand": cand,
        "d": d,
    }


def padded_scores_to_row_scores(meta: dict, scores: np.ndarray) -> np.ndarray:
    """Map padded scores (Q, L) back to an array aligned with meta['cand'] rows."""
    out = np.zeros(len(meta["cand"]), dtype=float)
    for qi, ix in enumerate(meta["row_order"]):
        out[ix] = scores[qi, : len(ix)]
    return out


class LinearScorer(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x).squeeze(-1)


class MLPListNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 16):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(F.relu(self.lin1(x))).squeeze(-1)


def pairwise_logistic_loss(scores: torch.Tensor, grades: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean -log sigmoid(s_i - s_j) over ordered pairs with grade_i > grade_j."""
    valid = mask.unsqueeze(2) & mask.unsqueeze(1) & (grades.unsqueeze(2) > grades.unsqueeze(1))
    if not bool(valid.any()):
        return scores.sum() * 0.0
    diff = scores.unsqueeze(2) - scores.unsqueeze(1)
    return -F.logsigmoid(diff[valid]).mean()


def listnet_loss(scores: torch.Tensor, grades: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-query cross-entropy between softmax(scores) and gain distribution (2^rel - 1)."""
    gains = torch.where(mask, torch.pow(2.0, grades) - 1.0, torch.zeros_like(grades))
    target = gains / gains.sum(dim=1, keepdim=True).clamp_min(1e-12)
    logits = scores.masked_fill(~mask, -1e9)
    logp = F.log_softmax(logits, dim=1)
    return -(target * logp).sum(dim=1).mean()


def _fit(
    model: nn.Module,
    loss_fn,
    train_meta: dict,
    val_meta: dict,
    val_metric_fn,
    seed: int,
    lr: float,
    weight_decay: float,
    epochs: int,
    patience: int,
    threads: int,
) -> tuple[nn.Module, dict]:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = None
    best_metric = -1.0
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        scores = model(train_meta["X"])
        loss = loss_fn(scores, train_meta["grades"], train_meta["mask"])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_scores = model(val_meta["X"]).cpu().numpy()
        row_scores = padded_scores_to_row_scores(val_meta, val_scores)
        metric = float(val_metric_fn(val_meta["cand"], row_scores))
        history.append({"epoch": epoch, "train_loss": round(float(loss.detach()), 4), "val_ndcg10": round(metric, 4)})
        if metric > best_metric + 1e-6:
            best_metric = metric
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_ndcg10": round(best_metric, 4),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "history": history,
    }
    return model, info


def train_pairwise_logistic(
    train_meta: dict,
    val_meta: dict,
    val_metric_fn,
    seed: int = 28,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
    epochs: int = 120,
    patience: int = 15,
    threads: int = 1,
) -> tuple[nn.Module, dict]:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)  # seed before parameter initialisation
    model = LinearScorer(train_meta["d"])
    return _fit(model, pairwise_logistic_loss, train_meta, val_meta, val_metric_fn, seed, lr, weight_decay, epochs, patience, threads)


def train_listnet(
    train_meta: dict,
    val_meta: dict,
    val_metric_fn,
    seed: int = 28,
    hidden: int = 16,
    lr: float = 0.02,
    weight_decay: float = 1e-4,
    epochs: int = 150,
    patience: int = 15,
    threads: int = 1,
) -> tuple[nn.Module, dict]:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)  # seed before parameter initialisation
    model = MLPListNet(train_meta["d"], hidden=hidden)
    return _fit(model, listnet_loss, train_meta, val_meta, val_metric_fn, seed, lr, weight_decay, epochs, patience, threads)
