"""B04 offline spectrum + 20x160-anchor stability (plan section 4.2).

Zero API.  Reads the existing rank spaces under
outputs/pilot/b04_rank_20261109/phase1/<ds>/r<r> and writes
tables/b04_spectrum.csv and tables/b04_stability.csv.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
B04 = ROOT / "outputs/pilot/b04_rank_20261109/phase1"
OUT = ROOT / "outputs/formal/selected_analysis_test200_20261111"
DATASETS = ("mathvista", "scienceqa")
RANKS = (1, 2, 3, 4, 5, 6)
SEED = 20261111
N_PERTURB = 20
SUB_SIZE = 160


def row_center(S: np.ndarray) -> np.ndarray:
    return S - S.mean(axis=1, keepdims=True)


def subspace_angle_deg(U_full: np.ndarray, U_sub: np.ndarray) -> tuple[float, float]:
    s = np.linalg.svd(U_full.T @ U_sub, compute_uv=False)
    ang = np.degrees(np.arccos(np.clip(s, 0.0, 1.0)))
    return float(ang.mean()), float(ang.max())


def top5_overlap(Z_full: np.ndarray, Z_sub: np.ndarray, cols: np.ndarray,
                 k: int = 5) -> float:
    A = Z_full[cols]
    B = Z_sub
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    ca = An @ An.T
    cb = Bn @ Bn.T
    np.fill_diagonal(ca, -np.inf)
    np.fill_diagonal(cb, -np.inf)
    ta = np.argsort(-ca, axis=1)[:, :k]
    tb = np.argsort(-cb, axis=1)[:, :k]
    return float(np.mean([len(set(ta[i]) & set(tb[i])) / k for i in range(len(A))]))


def write_csv(path: Path, header: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fmt(x, nd=4):
    return "--" if x is None else f"{x:.{nd}f}"


def main() -> int:
    rng = np.random.default_rng(SEED)
    spect_rows, stab_rows, summary_rows = [], [], []
    for ds in DATASETS:
        base = B04 / ds
        S = np.load(base / "r1" / "S_ans.npy").astype(np.float64)
        n_items = S.shape[1]
        Sc = row_center(S)
        U_all, s_all, _ = np.linalg.svd(Sc, full_matrices=False)
        energy = s_all ** 2 / np.sum(s_all ** 2)
        cum = np.cumsum(energy)
        for i, (sig, e, c) in enumerate(zip(s_all, energy, cum), start=1):
            spect_rows.append([ds, i, fmt(sig, 4), fmt(100 * e, 3),
                               fmt(100 * c, 3)])
        # shared 20 subsets of 160 anchor columns, all ranks reuse them
        subsets = [rng.choice(n_items, size=SUB_SIZE, replace=False)
                   for _ in range(N_PERTURB)]
        qids = None
        try:
            import json
            anchors = json.loads((base / "r1" / "anchor_questions.json")
                                 .read_text(encoding="utf-8"))
            qids = [str(a.get("qid")) for a in anchors]
        except Exception:
            qids = None
        for r in RANKS:
            d = base / f"r{r}"
            U_full = np.load(d / "Uk.npy").astype(np.float64)
            Z_full = np.load(d / "Z.npy").astype(np.float64)
            per = []
            for p, cols in enumerate(subsets, start=1):
                S_sub = Sc[:, cols]
                U_s, s_s, Vt_s = np.linalg.svd(S_sub, full_matrices=False)
                U_sub = U_s[:, :r]
                Z_sub = Vt_s[:r].T * s_s[:r]
                ang_mean, ang_max = subspace_angle_deg(U_full, U_sub)
                ov = top5_overlap(Z_full, Z_sub, cols)
                per.append((ang_mean, ang_max, ov))
                subset_txt = "|".join(qids[i] for i in cols) if qids else \
                    "|".join(str(i) for i in cols)
                stab_rows.append([
                    ds, r, p, subset_txt,
                    fmt(ang_mean, 3), fmt(ang_max, 3), fmt(ov, 4),
                    "未实现（可选补充）",
                ])
            arr = np.asarray(per)
            summary_rows.append([
                ds, r, N_PERTURB,
                fmt(float(arr[:, 0].mean()), 3), fmt(float(arr[:, 0].std()), 3),
                fmt(float(arr[:, 1].mean()), 3), fmt(float(arr[:, 1].max()), 3),
                fmt(float(arr[:, 2].mean()), 4), fmt(float(arr[:, 2].std()), 4),
                fmt(float(arr[:, 2].min()), 4), fmt(float(arr[:, 2].max()), 4),
                ("r6夹角按定义为0，非独立稳定性证据" if r == 6 else
                 "r1为1维，cosine仅反映符号，邻域重合解释有限" if r == 1 else ""),
            ])

    write_csv(OUT / "tables/b04_spectrum.csv",
              ["dataset", "singular_index", "sigma", "energy_pct",
               "cumulative_energy_pct"], spect_rows)
    write_csv(OUT / "tables/b04_stability.csv",
              ["dataset", "r", "perturbation", "subset_qids",
               "angle_mean_deg", "angle_max_deg", "top5_overlap",
               "local_selection_agreement"], stab_rows)
    write_csv(OUT / "plot_data/b04_stability_summary.csv",
              ["dataset", "r", "n_perturb", "angle_mean_deg", "angle_mean_std",
               "angle_max_deg_mean", "angle_max_deg_max",
               "top5_overlap_mean", "top5_overlap_std",
               "top5_overlap_min", "top5_overlap_max", "note"],
              summary_rows)
    print(f"[B04] wrote spectrum ({len(spect_rows)} rows) and "
          f"stability ({len(stab_rows)} rows) under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
