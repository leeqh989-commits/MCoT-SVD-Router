"""
Issue 4 / Table 1 (A1) Minimalist CPU Verification Script:
30% Random-Masked Sparse Matrix Completion comparing Row-Centered Truncated SVD vs. Raw Mean/Zero-Imputed Baseline.

Usage with your real offline 6x200 binary correctness matrix S:
    python scripts/analysis/sparse_svd_completion.py --matrix path/to/S_mathvista.npy --rank 4 --mask-rate 0.30 --trials 50
    python scripts/analysis/sparse_svd_completion.py --matrix path/to/S_scienceqa.csv --rank 3 --mask-rate 0.30 --trials 50

Supports .npy, .csv (L x K binary values), or .json (2D list).
Runs entirely on CPU in < 1 second.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np


def load_binary_matrix(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.load(path).astype(float)
    if ext == ".json":
        return np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=float)
    if ext == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = [list(map(float, r)) for r in csv.reader(f) if r]
        return np.asarray(rows, dtype=float)
    raise ValueError(f"Unsupported matrix format: {ext} (use .npy, .csv, or .json)")


def iterative_svd_complete(
    S_obs: np.ndarray, mask: np.ndarray, rank: int, max_iter: int = 30
) -> np.ndarray:
    """Row-centered iterative truncated SVD completion on missing entries (mask == True)."""
    obs = ~mask
    row_means = np.sum(S_obs * obs, axis=1, keepdims=True) / np.maximum(np.sum(obs, axis=1, keepdims=True), 1.0)
    X = np.where(obs, S_obs, row_means)
    for _ in range(max_iter):
        centered = X - row_means
        U, s, Vt = np.linalg.svd(centered, full_matrices=False)
        recon = row_means + (U[:, :rank] * s[:rank]) @ Vt[:rank, :]
        X = np.where(obs, S_obs, recon)
        row_means = np.mean(X, axis=1, keepdims=True)
    return recon


def evaluate_sparse_completion(
    S: np.ndarray, rank: int, mask_rate: float = 0.30, trials: int = 50, seed: int = 20260929
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    L, K = S.shape
    rmse_svd, rmse_rowmean, rmse_colmean = [], [], []
    acc_svd, acc_rowmean = [], []

    for _ in range(trials):
        mask = rng.random((L, K)) < mask_rate
        # Ensure every row and column keeps at least one observed entry
        for l in range(L):
            if np.all(mask[l]):
                mask[l, rng.integers(0, K)] = False
        for j in range(K):
            if np.all(mask[:, j]):
                mask[rng.integers(0, L), j] = False

        obs = ~mask
        S_obs = np.where(obs, S, 0.0)

        # Baseline 1: Row-mean imputation (no cross-model low-rank structure)
        row_mean = np.sum(S_obs, axis=1, keepdims=True) / np.sum(obs, axis=1, keepdims=True)
        pred_row = np.broadcast_to(row_mean, (L, K))

        # Baseline 2: Column-mean imputation (no model specialization)
        col_mean = np.sum(S_obs, axis=0, keepdims=True) / np.sum(obs, axis=0, keepdims=True)
        pred_col = np.broadcast_to(col_mean, (L, K))

        # Ours: Row-centered truncated SVD completion at rank k
        pred_svd = np.clip(iterative_svd_complete(S_obs, mask, rank=rank), 0.0, 1.0)

        y_true = S[mask]
        rmse_svd.append(float(np.sqrt(np.mean((pred_svd[mask] - y_true) ** 2))))
        rmse_rowmean.append(float(np.sqrt(np.mean((pred_row[mask] - y_true) ** 2))))
        rmse_colmean.append(float(np.sqrt(np.mean((pred_col[mask] - y_true) ** 2))))
        acc_svd.append(float(np.mean((pred_svd[mask] >= 0.5) == (y_true >= 0.5))))
        acc_rowmean.append(float(np.mean((pred_row[mask] >= 0.5) == (y_true >= 0.5))))

    return {
        "rank": rank,
        "mask_rate": mask_rate,
        "trials": trials,
        "rmse_svd_mean": float(np.mean(rmse_svd)),
        "rmse_svd_std": float(np.std(rmse_svd)),
        "rmse_rowmean_mean": float(np.mean(rmse_rowmean)),
        "rmse_colmean_mean": float(np.mean(rmse_colmean)),
        "binary_acc_svd_pct": float(np.mean(acc_svd) * 100.0),
        "binary_acc_rowmean_pct": float(np.mean(acc_rowmean) * 100.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="30% sparse-masked SVD completion verification")
    parser.add_argument("--matrix", type=Path, default=None, help="Path to real LxK binary matrix (.npy/.csv/.json)")
    parser.add_argument("--rank", type=int, default=4, help="Truncated SVD rank k (4 for MathVista, 3 for ScienceQA)")
    parser.add_argument("--mask-rate", type=float, default=0.30, help="Fraction of entries masked (default: 0.30)")
    parser.add_argument("--trials", type=int, default=50, help="Number of random mask trials")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic sanity check (NOT paper data)")
    args = parser.parse_args()

    if args.self_test or args.matrix is None:
        # Synthetic smoke test ONLY to verify numerical correctness of the script
        rng = np.random.default_rng(42)
        U_true = rng.normal(size=(6, 3))
        V_true = rng.normal(size=(200, 3))
        S_syn = (U_true @ V_true.T + 0.5 > 0.0).astype(float)
        res = evaluate_sparse_completion(S_syn, rank=3, mask_rate=args.mask_rate, trials=10)
        print("[SELF-TEST ONLY - SYNTHETIC DATA]", json.dumps(res, indent=2))
        return

    S = load_binary_matrix(args.matrix)
    res = evaluate_sparse_completion(S, rank=args.rank, mask_rate=args.mask_rate, trials=args.trials)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
