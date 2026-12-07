"""Plot the formal-200 selected ablation from plot_data/*.csv (plan section 8).

Reads only CSVs written by scripts/analysis/summarize_selected_ablation200.py
and writes figures/{name}.pdf/.svg/.png plus captions.md.  No model calls.

    C:/Users/Lee/anaconda3/python.exe scripts/plot_selected_ablation200.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "outputs/formal/selected_ablation_test200_20261109"
PD = NEW / "plot_data"
FIG = NEW / "figures"

DATASETS = ("mathvista", "scienceqa")
DS_LABEL = {"mathvista": "MathVista", "scienceqa": "ScienceQA"}
ORDER = ["A01_Raw", "A03_Random", "A04_kappa0", "R", "S", "A10_NoProbe"]
MODELS = ["Qwen3.8-Flash", "GLM-4.5V", "Qwen3-VL-Plus",
          "Qwen3-VL-30B-A3B", "DeepSeek-Flash", "Qwen3.5-Omni-Plus"]
COLORS = {"A01_Raw": "#0072B2", "A03_Random": "#D55E00", "A04_kappa0": "#009E73",
          "R": "#CC79A7", "S": "#E69F00", "A10_NoProbe": "#56B4E9",
          "J": "#333333", "Base": "#999999", "A01_matchedLR": "#0072B2"}
SHAPES = {"A01_Raw": "o", "A03_Random": "s", "A04_kappa0": "^", "R": "D",
          "S": "v", "A10_NoProbe": "P"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def read_csv(name: str) -> list[dict]:
    path = PD / name
    if not path.is_file():
        print(f"[plot] missing {path}")
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return None if x in ("", None, "--") else float(x)
    except ValueError:
        return None


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote figures/{name}.pdf/.svg/.png")


def fig_paired_deltas() -> None:
    rows = read_csv("paired_deltas.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    lim = 0.0
    for ax, ds in zip(axes, DATASETS):
        pts = [r for r in rows if r["dataset"] == ds and fnum(r["delta_pp"]) is not None]
        ys = {arm: i for i, arm in enumerate(ORDER)}
        for r in pts:
            arm = r["arm"]
            if arm not in ys:
                continue
            x, lo, hi = fnum(r["delta_pp"]), fnum(r["ci_lo"]), fnum(r["ci_hi"])
            if x is None:
                continue
            ax.plot([lo, hi], [ys[arm]] * 2, color=COLORS[arm], lw=1.2, zorder=1)
            ax.plot(x, ys[arm], marker=SHAPES[arm], color=COLORS[arm], ms=5, zorder=2)
            lim = max(lim, abs(lo), abs(hi))
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(ORDER)))
        ax.set_yticklabels(ORDER)
        ax.invert_yaxis()
        ax.set_title(DS_LABEL[ds])
        ax.set_xlabel("Delta accuracy (pp); positive = variant better")
        ax.grid(axis="x", alpha=0.3)
    if lim:
        for ax in axes:
            ax.set_xlim(-lim * 1.15, lim * 1.15)
    fig.suptitle("Paired accuracy differences vs reference "
                 "(A01: Raw vs matched-LR; others: variant vs J)", y=1.02)
    fig.tight_layout()
    save(fig, "paired_ablation_deltas")


def fig_a01() -> None:
    rows = read_csv("a01_raw_vs_lr.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    x = np.arange(len(rows))
    w = 0.34
    lr = [fnum(r["LR_acc"]) for r in rows]
    raw = [fnum(r["Raw_acc"]) for r in rows]
    ax.bar(x - w / 2, lr, w, label="A01 matched-LR", color=COLORS["A01_matchedLR"],
           edgecolor="black", lw=0.5)
    ax.bar(x + w / 2, raw, w, label="A01 Raw", color="white",
           edgecolor=COLORS["A01_Raw"], hatch="//", lw=0.8)
    for xi, (a, b) in enumerate(zip(lr, raw)):
        if a is not None:
            ax.text(xi - w / 2, a + 0.4, f"{a:.1f}", ha="center", va="bottom", fontsize=7)
        if b is not None:
            ax.text(xi + w / 2, b + 0.4, f"{b:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABEL[r["dataset"]] for r in rows])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("A01 capability representation: Raw vs matched low-rank")
    fig.tight_layout()
    save(fig, "a01_raw_vs_lr")


def fig_a03() -> None:
    diag = read_csv("a03_anchor_strategy.csv")
    acc = read_csv("a03_accuracy.csv")
    if not diag and not acc:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axes[0]
    if acc:
        x = np.arange(len(acc))
        w = 0.34
        c = [fnum(r["cluster_acc"]) for r in acc]
        rnd = [fnum(r["random_acc"]) for r in acc]
        ax.bar(x - w / 2, c, w, label="clustered anchors", color="#009E73",
               edgecolor="black", lw=0.5)
        ax.bar(x + w / 2, rnd, w, label="random anchors", color="white",
               edgecolor="#D55E00", hatch="//", lw=0.8)
        for xi, (a, b) in enumerate(zip(c, rnd)):
            if a is not None:
                ax.text(xi - w / 2, a + 0.4, f"{a:.1f}", ha="center", va="bottom", fontsize=7)
            if b is not None:
                ax.text(xi + w / 2, b + 0.4, f"{b:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([DS_LABEL[r["dataset"]] for r in acc])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("A03 anchor strategy: accuracy")
        ax.legend(frameon=False, loc="lower right")
    ax = axes[1]
    if diag:
        groups = {}
        for row in diag:
            groups.setdefault(row["dataset"], {})[row["strategy"]] = fnum(
                row["mean_nearest_dist_200"])
        x = np.arange(len(DATASETS))
        w = 0.34
        c = [groups.get(ds, {}).get("cluster") for ds in DATASETS]
        rnd = [groups.get(ds, {}).get("random") for ds in DATASETS]
        ax.bar(x - w / 2, c, w, label="clustered", color="#009E73",
               edgecolor="black", lw=0.5)
        ax.bar(x + w / 2, rnd, w, label="random", color="white",
               edgecolor="#D55E00", hatch="//", lw=0.8)
        for xi, (a, b) in enumerate(zip(c, rnd)):
            if a is not None:
                ax.text(xi - w / 2, a + 0.002, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
            if b is not None:
                ax.text(xi + w / 2, b + 0.002, f"{b:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(DATASETS)
        ax.set_ylabel("Mean nearest-anchor distance")
        ax.set_title("Coverage (K=200, seed 20261109)")
        ax.legend(frameon=False)
    fig.suptitle("A03 random vs clustered anchors (single seed; no seed error bar)", y=1.02)
    fig.tight_layout()
    save(fig, "a03_anchor_strategy")


def fig_a04() -> None:
    rows = read_csv("a04_demo_effect.csv")
    if not rows:
        return
    cats = ["same_demo_same_answer", "same_demo_answer_changed_same_correct",
            "demo_changed_same_correct", "fixed", "broke"]
    labels = ["same demo\nsame answer", "same demo\nanswer changed\nstill correct",
              "demo changed\nsame correct", "fixed", "broke"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(len(rows))
    w = 0.16
    colors = ["#BBBBBB", "#66CCEE", "#999933", "#009E73", "#D55E00"]
    for j, (cat, lab, col) in enumerate(zip(cats, labels, colors)):
        vals = [fnum(r.get(cat)) or 0.0 for r in rows]
        ax.bar(x + (j - 2) * w, vals, w, label=lab, color=col,
               edgecolor="black", lw=0.4)
        for xi, v in enumerate(vals):
            if v:
                ax.text(xi + (j - 2) * w, v + 0.5, str(int(v)), ha="center",
                        va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABEL[r["dataset"]] for r in rows])
    ax.set_ylabel("Questions (n=200)")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    ax.set_title("A04 kappa=0: selection changes and correctness flips")
    fig.tight_layout()
    save(fig, "a04_demo_effect")


def fig_a05_a06() -> None:
    rows = read_csv("a05_a06_components.csv")
    if not rows:
        return
    arms = ["Base", "R", "S", "J"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        d = {r["arm"]: fnum(r["acc"]) for r in rows if r["dataset"] == ds}
        vals = [d.get(a) for a in arms]
        xs = np.arange(len(arms))
        ax.plot(xs, vals, color="black", lw=0.8, zorder=1)
        for k, (a, v) in enumerate(zip(arms, vals)):
            if v is None:
                continue
            ax.plot(k, v, marker=["o", "s", "^", "D"][k],
                    color={"Base": "#999999", "R": "#CC79A7",
                           "S": "#E69F00", "J": "#333333"}[a], ms=6)
            ax.text(k, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels(arms)
        ax.set_title(DS_LABEL[ds])
        ax.set_ylim(70, 100)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle("Host components: Base / R / S / J (fixed formal results)", y=1.02)
    fig.tight_layout()
    save(fig, "a05_a06_components")


def fig_model_usage() -> None:
    rows = read_csv("model_usage.csv")
    if not rows:
        return
    arms = ["Base", "R", "S", "J"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    mcolors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for ax, ds in zip(axes, DATASETS):
        data = {(r["arm"], r["model"]): fnum(r["share"]) or 0.0
                for r in rows if r["dataset"] == ds}
        bottom = np.zeros(len(arms))
        for mi, m in enumerate(MODELS):
            vals = np.array([data.get((a, m), 0.0) for a in arms])
            ax.bar(np.arange(len(arms)), vals, bottom=bottom, label=m,
                   color=mcolors[mi], edgecolor="white", lw=0.4)
            bottom += vals
        ax.set_xticks(np.arange(len(arms)))
        ax.set_xticklabels(arms)
        ax.set_ylim(0, 1)
        ax.set_title(DS_LABEL[ds])
    axes[0].set_ylabel("Share of 200 questions")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Model usage by arm (Base/S fixed backbone; R/J routed)", y=1.02)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save(fig, "model_usage")


def fig_a10_acc_cost() -> None:
    rows = read_csv("a10_accuracy_cost.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for ds in DATASETS:
        for r in rows:
            if r["dataset"] != ds:
                continue
            x, y = fnum(r["cost_units_q"]), fnum(r["acc"])
            if x is None or y is None:
                continue
            marker = {"J": "D", "A10_NoProbe": "o", "Base": "s"}[r["arm"]]
            color = COLORS.get(r["arm"], "#333333")
            filled = ds == "mathvista"
            ax.scatter(x, y, marker=marker, s=34, color=color if filled else "white",
                       edgecolor=color, linewidth=1.2,
                       label=f"{DS_LABEL[ds]} {r['arm']}")
            offsets = {"J": (6, -7), "A10_NoProbe": (-52, 8), "Base": (6, -12)}
            ax.annotate(r["arm"].replace("A10_NoProbe", "NoProbe"), (x, y),
                        textcoords="offset points",
                        xytext=offsets.get(r["arm"], (4, 3)), fontsize=6)
    ax.set_xlabel("Cost units / question")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A10 probe removal: cost vs accuracy")
    ax.grid(alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=6, bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    save(fig, "a10_accuracy_cost")


def fig_a10_calls() -> None:
    rows = read_csv("a10_calls_tokens.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axes[0]
    x = np.arange(len(rows))
    w = 0.35
    p = [fnum(r["probe_calls_q"]) or 0.0 for r in rows]
    h = [fnum(r["host_calls_q"]) or 0.0 for r in rows]
    ax.bar(x - w / 2, p, w, label="probe calls", color="#56B4E9",
           edgecolor="black", lw=0.4)
    ax.bar(x + w / 2, h, w, label="host calls", color="#777777",
           edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{DS_LABEL[r['dataset']]}\n{r['arm']}" for r in rows],
                       fontsize=6)
    ax.set_ylabel("Calls / question")
    ax.set_title("Calls per question")
    ax = axes[1]
    pt = [fnum(r["probe_tokens_q"]) or 0.0 for r in rows]
    ht = [fnum(r["host_tokens_q"]) or 0.0 for r in rows]
    ax.bar(x - w / 2, pt, w, label="probe tokens", color="#56B4E9",
           edgecolor="black", lw=0.4)
    ax.bar(x + w / 2, ht, w, label="host tokens", color="#777777",
           edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{DS_LABEL[r['dataset']]}\n{r['arm']}" for r in rows],
                       fontsize=6)
    ax.set_ylabel("Tokens / question")
    ax.set_title("Token split per question")
    handles, labels = [], []
    for ax_i in axes:
        h, l = ax_i.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               fontsize=7, bbox_to_anchor=(0.5, -0.10))
    fig.suptitle("A10: probe vs host resource split (200 questions per dataset)", y=1.02)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "a10_calls_tokens")


CAPTIONS = """# 正式 200 题选定消融：图注

所有图均读取 `plot_data/*.csv`，单次运行（rep01），Cantor 宿主，每数据集 200 题。
Base/R/S/J 复用 `formal_v5_fix_20261023` 的正式结果；A01/A04/A10 来自
`selected_ablation_test200_20261109` 原空间 4 组，A03 为同目录随机锚点 J。
Δ 与 95% 区间均为同题配对 bootstrap（seed 20261109，20000 次重采样，
2.5/97.5 分位），不覆盖锚点抽样、probe 重生成或供应商版本变化。

1. **paired_ablation_deltas**：两个数据集分面；纵轴 A01_Raw、A03_Random、A04_kappa0、
   R、S、A10_NoProbe，横轴为配对 Δ 准确率（pp），点为估计值、横线为 95% CI，
   0 竖线为参考。A01_Raw 的参考是 A01 匹配低秩（matched-LR），其余参考生产 J。
   正值为该变体更好。
2. **a01_raw_vs_lr**：A01 路由端能力表示 Raw vs 匹配低秩的准确率（%）。Raw 只改
   路由端能力分，不等同整套系统 Raw；两柱配对参考同为 200 题。
3. **a03_anchor_strategy**：左为聚类锚点与随机锚点（K=200、rank=4/3、seed=20261109）
   的准确率，右为 200 题到最近锚点的平均语义距离（覆盖代理）。覆盖距离与准确率
   量纲不同；单 seed，无 seed 误差条，不能据此断言机制因果。
4. **a04_demo_effect**：κ=0 相对生产 J 的选例变化与正确性翻转，统一分母 200。
   “fixed/broke”为参考错→对 / 参考对→错；其余为同对错下的选例/答案变化。
5. **a05_a06_components**：Base/R/S/J 的正式准确率（%），两数据集分面；固定纵轴
   便于比较，数值标在点旁。R/S 复用旧正式结果。
6. **model_usage**：各实验臂的 6 模型使用份额。Base/S 为固定 backbone，R/J 为
   路由结果；堆叠和为 1。
7. **a10_accuracy_cost**：成本（cost units/题，相对单位，非货币）与准确率散点；
   实心为 MathVista、空心为 ScienceQA，点旁标注方法。图中不使用端到端 P95
   （无可靠记录）。
8. **a10_calls_tokens**：J 与 A10_NoProbe 的每题调用与 token 拆分（probe/host）。
   NoProbe 的 probe 调用记为 0；未预写“无损”结论。
"""


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_paired_deltas()
    fig_a01()
    fig_a03()
    fig_a04()
    fig_a05_a06()
    fig_model_usage()
    fig_a10_acc_cost()
    fig_a10_calls()
    (NEW / "captions.md").write_text(CAPTIONS, encoding="utf-8")
    print(f"[plot] wrote {NEW / 'captions.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
