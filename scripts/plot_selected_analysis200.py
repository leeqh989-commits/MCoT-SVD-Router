"""Plot B01/B04/B07/B09 deliverables from plot_data/tables (plan 2026-11-11).

    C:/Users/Lee/anaconda3/python.exe scripts/plot_selected_analysis200.py

Writes figures/{name}.pdf/.svg/.png and figures/captions.md under
outputs/formal/selected_analysis_test200_20261111/.  No model calls.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/formal/selected_analysis_test200_20261111"
PD = OUT / "plot_data"
TBL = OUT / "tables"
FIG = OUT / "figures"

DATASETS = ("mathvista", "scienceqa")
DS_LABEL = {"mathvista": "MathVista", "scienceqa": "ScienceQA"}
DS_COLOR = {"mathvista": "#0072B2", "scienceqa": "#D55E00"}
GROUPS = ["agree_correct", "agree_wrong", "disagree", "undecidable"]
GROUP_LABEL_EN = {
    "agree_correct": "agree-correct", "agree_wrong": "agree-wrong",
    "disagree": "disagree", "undecidable": "undecidable",
}
GROUP_LABEL_ZH = {
    "agree_correct": "一致且正确", "agree_wrong": "一致且错误（共同错误）",
    "disagree": "不一致", "undecidable": "不可判",
}
GROUP_LABEL_BY_ZH = {v: k for k, v in GROUP_LABEL_ZH.items()}
ARMS = ["Base", "R", "S", "J", "A10_NoProbe"]
ARM_COLOR = {"Base": "#999999", "R": "#CC79A7", "S": "#E69F00",
             "J": "#333333", "A10_NoProbe": "#56B4E9"}
ARM_MARK = {"Base": "o", "R": "D", "S": "v", "J": "o", "A10_NoProbe": "P"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
FIG.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def save(fig, name: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {name}")


# --------------------------------------------------------------------------
# B01
# --------------------------------------------------------------------------
def plot_b01_four_cells():
    rows = read_csv(TBL / "b01_four_cells.csv")
    if not rows:
        return
    cells = [("A00_Base", "fixed model\nfixed demos"),
             ("A01_S", "fixed model\ndynamic demos"),
             ("A10_R", "dynamic model\nfixed demos"),
             ("A11_J", "dynamic model\ndynamic demos")]
    grid = {}
    for r in rows:
        grid[(r["数据集"], r["单元"])] = (int(r["Correct"]), fnum(r["Acc%"]))
    vmin, vmax = 80.0, 100.0
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    im = None
    for ax, ds in zip(axes, DATASETS):
        mat = np.array([[grid[(ds, c[0])][1] for c in cells[:2]],
                        [grid[(ds, c[0])][1] for c in cells[2:]]])
        im = ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["fixed demos", "dynamic demos"], fontsize=7)
        ax.set_yticks([0, 1])
        if ds == DATASETS[0]:
            ax.set_yticklabels(["fixed model", "dynamic model"], fontsize=7)
        else:
            ax.set_yticklabels([])
        for i, row in enumerate(np.array([[grid[(ds, c[0])] for c in cells[:2]],
                                          [grid[(ds, c[0])] for c in cells[2:]]])):
            for j in range(2):
                corr, acc = row[j]
                ax.text(j, i, f"{int(corr)}/200\n{acc:.1f}%", ha="center",
                        va="center", fontsize=8,
                        color="white" if (acc - vmin) / (vmax - vmin) > 0.55 else "#222222")
        ax.set_title(f"{DS_LABEL[ds]} (n=200)")
    fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02, label="Accuracy (%)")
    fig.suptitle("B01 2x2 model-routing x demo-routing cells", y=1.02)
    save(fig, "b01_four_cells")


def plot_b01_interaction():
    rows = read_csv(PD / "b01_interaction.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    for i, r in enumerate(rows):
        est, lo, hi = fnum(r["estimate_pp"]), fnum(r["ci_low_pp"]), fnum(r["ci_high_pp"])
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o",
                    color=DS_COLOR[r["dataset"]], capsize=3)
        ax.text(hi + 0.4, i, f"{est:+.1f}pp", va="center", fontsize=7)
    ax.axvline(0, color="#666666", lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([DS_LABEL[r["dataset"]] for r in rows])
    ax.set_xlabel("Interaction (pp), paired bootstrap 95% CI")
    ax.set_title("J - R - S + Base")
    save(fig, "b01_interaction")


# --------------------------------------------------------------------------
# B04
# --------------------------------------------------------------------------
def plot_b04_rank_accuracy():
    rows = read_csv(PD / "b04_rank_accuracy.csv")
    rows = [r for r in rows if fnum(r.get("acc_pct")) is not None]
    if not rows:
        print("[plot] b04_rank_accuracy skipped (no completed ranks)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    for ax, ds in zip(axes, DATASETS):
        sub = sorted([r for r in rows if r["dataset"] == ds], key=lambda r: int(r["r"]))
        x = [int(r["r"]) for r in sub]
        y = [fnum(r["acc_pct"]) for r in sub]
        lo = [fnum(r["acc_ci_low"]) for r in sub]
        hi = [fnum(r["acc_ci_high"]) for r in sub]
        ax.errorbar(x, y, yerr=[np.array(y) - np.array(lo),
                                np.array(hi) - np.array(y)],
                    fmt="o-", color=DS_COLOR[ds], capsize=3, lw=1.2, ms=4)
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 1.0, f"{yi:.1f}", ha="center", fontsize=6.5)
        ref = [r for r in sub if r.get("is_reference") == "1"]
        if ref:
            ax.axvline(int(ref[0]["r"]), color="#777777", ls="--", lw=0.8)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("SVD rank r")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{DS_LABEL[ds]} (n=200 per point)")
        ax.grid(alpha=0.25)
    fig.suptitle("B04 rank scan; error bars are question-level 95% CI", y=1.02)
    save(fig, "b04_rank_accuracy")


def plot_b04_energy_reconstruction():
    energy = read_csv(PD / "b04_energy_reconstruction.csv")
    if not energy:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ds in DATASETS:
        sub = sorted([r for r in energy if r["dataset"] == ds], key=lambda r: int(r["r"]))
        x = [int(r["r"]) for r in sub]
        axes[0].plot(x, [fnum(r["energy_pct"]) for r in sub], "o-",
                     color=DS_COLOR[ds], label=DS_LABEL[ds], ms=4)
        axes[1].plot(x, [fnum(r["reconstruction_mse"]) for r in sub], "o-",
                     color=DS_COLOR[ds], label=DS_LABEL[ds], ms=4)
    axes[0].set_xlabel("SVD rank r")
    axes[0].set_ylabel("Cumulative energy (%)")
    axes[0].set_title("Energy retained")
    axes[1].set_xlabel("SVD rank r")
    axes[1].set_ylabel("Reconstruction MSE")
    axes[1].set_title("Row-centered reconstruction error")
    for ax in axes:
        ax.set_xticks(range(1, 7))
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("B04 spectrum (separate panels, no dual axis)", y=1.02)
    save(fig, "b04_energy_reconstruction")


def plot_b04_stability():
    rows = read_csv(PD / "b04_stability_summary.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
    for ds in DATASETS:
        sub = sorted([r for r in rows if r["dataset"] == ds], key=lambda r: int(r["r"]))
        x = [int(r["r"]) for r in sub]
        axes[0].plot(x, [fnum(r["angle_mean_deg"]) for r in sub], "o-",
                     color=DS_COLOR[ds], label=f"{DS_LABEL[ds]} mean", ms=4)
        axes[0].plot(x, [fnum(r["angle_max_deg_mean"]) for r in sub], "s--",
                     color=DS_COLOR[ds], label=f"{DS_LABEL[ds]} mean max",
                     ms=4, alpha=0.75)
        axes[1].plot(x, [fnum(r["top5_overlap_mean"]) for r in sub], "o-",
                     color=DS_COLOR[ds], label=DS_LABEL[ds], ms=4)
    axes[0].set_ylabel("Subspace angle (deg)")
    axes[0].set_title("Subspace angle: mean vs mean of max")
    axes[1].set_ylabel("Top-5 neighbor overlap")
    axes[1].set_title("Local-neighborhood stability")
    for ax in axes:
        ax.set_xlabel("SVD rank r")
        ax.set_xticks(range(1, 7))
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=6.5)
    fig.text(0.5, -0.04, "r=6 angle is 0 by definition; r=1 cosine is sign-only",
             ha="center", fontsize=6.5, color="#666666")
    fig.tight_layout()
    save(fig, "b04_stability")


# --------------------------------------------------------------------------
# B07
# --------------------------------------------------------------------------
def plot_b07_group_sizes():
    rows = read_csv(PD / "b07_group_sizes.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    width = 0.6
    for ax, ds in zip(axes, DATASETS):
        sub = {r["group"]: r for r in rows if r["dataset"] == ds}
        xs = np.arange(len(GROUPS))
        vals = [int(sub[GROUP_LABEL_ZH[g]]["n"]) if GROUP_LABEL_ZH[g] in sub else 0
                for g in GROUPS]
        bars = ax.bar(xs, vals, width, color=[DS_COLOR[ds]] * len(GROUPS), alpha=0.85)
        for b, v, g in zip(bars, vals, GROUPS):
            share = sub[GROUP_LABEL_ZH[g]]["share_pct"] if GROUP_LABEL_ZH[g] in sub else "0"
            ax.text(b.get_x() + b.get_width() / 2, v + 2,
                    f"n={v}\n({share}%)", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(["agree\ncorrect", "agree\nwrong", "disagree", "n/a*"],
                           fontsize=7)
        ax.set_ylabel("Questions")
        ax.set_ylim(0, max(vals) * 1.28 if max(vals) else 10)
        ax.set_title(f"{DS_LABEL[ds]} (total 200)")
    fig.suptitle("B07 probe-agreement groups", y=1.02)
    save(fig, "b07_group_sizes")


def plot_b07_group_accuracy():
    rows = read_csv(PD / "b07_group_accuracy.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    arms = ["J", "R", "NoProbe"]
    key = {"J": "J_acc", "R": "R_acc", "NoProbe": "NoProbe_acc"}
    for ax, ds in zip(axes, DATASETS):
        sub = {GROUP_LABEL_BY_ZH.get(r["group"], r["group"]): r
               for r in rows if r["dataset"] == ds}
        xs = np.arange(len(GROUPS))
        w = 0.26
        for j, arm in enumerate(arms):
            vals, ns = [], []
            for g in GROUPS:
                r = sub.get(g)
                vals.append(fnum(r[key[arm]]) if r and r[key[arm]] not in ("", "--") else 0.0)
                ns.append(int(r["n"]) if r else 0)
            pos = xs + (j - 1) * w
            arm_key = "A10_NoProbe" if arm == "NoProbe" else arm
            ax.bar(pos, vals, w, color=ARM_COLOR.get(arm_key, "#333333"),
                   label=arm, alpha=0.85)
            for p, v, n in zip(pos, vals, ns):
                if n == 0:
                    ax.text(p, 1, "n=0", ha="center", va="bottom",
                            fontsize=6, rotation=90, color="#888888")
        ax.set_xticks(xs)
        labels = []
        for g in GROUPS:
            n = int(sub[g]["n"]) if g in sub else 0
            short = {"agree_correct": "agree\ncorrect", "agree_wrong": "agree\nwrong",
                     "disagree": "disagree", "undecidable": "n/a*"}[g]
            labels.append(f"{short}\n(n={n})")
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 110)
        ax.set_title(DS_LABEL[ds])
        ax.legend(frameon=False, ncol=3, fontsize=6.5,
                  loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.text(0.5, -0.02, "* n/a = undecidable (<2 valid probe slots or unmappable GT)",
             ha="center", fontsize=6.5, color="#666666")
    fig.suptitle("Accuracy within probe-agreement groups", y=1.02)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "b07_group_accuracy")


# --------------------------------------------------------------------------
# B09
# --------------------------------------------------------------------------
def plot_b09_accuracy_cost():
    rows = [r for r in read_csv(PD / "b09_accuracy_cost.csv")
            if r["arm"] in ARMS]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, ds in zip(axes, DATASETS):
        for r in rows:
            if r["dataset"] != ds:
                continue
            acc, cost = fnum(r["acc_pct"]), fnum(r["cost_per_q"])
            ax.scatter(cost, acc, color=ARM_COLOR.get(r["arm"], "#333333"),
                       marker=ARM_MARK.get(r["arm"], "o"), s=36)
            ax.annotate(r["arm"], (cost, acc), xytext=(4, 3),
                        textcoords="offset points", fontsize=6.5)
        ax.set_xlabel("Cost units per question")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(DS_LABEL[ds])
        ax.grid(alpha=0.25)
    fig.suptitle("Accuracy vs recorded cost (fixed settings; no budget curve)", y=1.02)
    save(fig, "b09_accuracy_cost")


def plot_b09_cost_stack():
    rows = [r for r in read_csv(PD / "b09_cost_stack.csv") if r["arm"] in ARMS]
    if not rows:
        return
    segs = [("probe", "probe", "#56B4E9"), ("decision", "decision", "#009E73"),
            ("expert", "expert", "#E69F00"), ("synthesis", "synthesis", "#CC79A7"),
            ("unallocated", "unallocated", "#BBBBBB")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for ax, ds in zip(axes, DATASETS):
        sub = {r["arm"]: r for r in rows if r["dataset"] == ds}
        xs = np.arange(len(ARMS))
        bottom = np.zeros(len(ARMS))
        for field, label, color in segs:
            vals = np.array([fnum(sub[a][field]) if a in sub and
                             fnum(sub[a][field]) is not None else 0.0 for a in ARMS])
            ax.bar(xs, vals, 0.6, bottom=bottom, color=color, label=label)
            bottom += vals
        ax.set_xticks(xs)
        ax.set_xticklabels(ARMS, rotation=15)
        ax.set_ylabel("Cost units per question")
        ax.set_title(DS_LABEL[ds])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, frameon=False, fontsize=6.5,
               loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Cost breakdown (probe + host stages + unallocated)", y=1.02)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "b09_cost_stack")


def plot_b09_calls_tokens():
    rows = read_csv(PD / "b09_calls_tokens.csv")
    rows = [r for r in rows if r["arm"] in ("J", "A10_NoProbe")]
    if not rows:
        return
    labels = ["J", "A10_NoProbe"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
    for col, ds in enumerate(DATASETS):
        sub = {r["arm"]: r for r in rows if r["dataset"] == ds}
        xs = np.arange(2)
        probe_c = [fnum(sub[a]["probe_calls"]) if a in sub else 0 for a in labels]
        host_c = [fnum(sub[a]["host_calls"]) if a in sub else 0 for a in labels]
        probe_t = [fnum(sub[a]["probe_tokens"]) if a in sub else 0 for a in labels]
        host_t = [fnum(sub[a]["host_tokens"]) if a in sub else 0 for a in labels]
        ax = axes[0, col]
        ax.bar(xs, probe_c, 0.55, color="#56B4E9", label="probe")
        ax.bar(xs, host_c, 0.55, bottom=probe_c, color="#333333", label="host")
        ax.set_ylabel("Calls per question")
        ax.set_title(DS_LABEL[ds])
        ax = axes[1, col]
        ax.bar(xs, probe_t, 0.55, color="#56B4E9", label="probe")
        ax.bar(xs, host_t, 0.55, bottom=probe_t, color="#333333", label="host")
        ax.set_ylabel("Tokens per question")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        for a in axes[:, col]:
            a.grid(alpha=0.2, axis="y")
        axes[0, col].legend(frameon=False, fontsize=6.5)
    fig.suptitle("J vs NoProbe: calls (top) and tokens (bottom), probe/host split",
                 y=1.01)
    fig.tight_layout()
    save(fig, "b09_calls_tokens")


def plot_b09_latency_note():
    lines = [
        "# B09 latency: insufficient trustworthy samples",
        "",
        "正式 Base/R/S/J 旧run只有每题累计服务时间，没有逐请求时间戳，",
        "无法与 Kernel-Power 506/507 待机窗口做可靠配对；因此主延迟分布不画图，",
        "避免把跨待机慢题当服务性能。",
        "",
        "已有可信子集的仅为新run（A10/A01/A04及B04新秩）：",
        "其逐请求 time_utc 与 latency 可标记跨待机请求，但正式J没有同口径样本，",
        "所以不做 J vs NoProbe 延迟比较。",
        "",
        "原始 P50/P95 与待机筛选后的 n 见 `tables/b09_latency_quality.csv`。",
        "延迟均为 probe+host 累计服务时间，非端到端墙钟。",
        "",
    ]
    (FIG / "b09_latency_insufficient.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print("[plot] b09_latency note (insufficient trustworthy samples)")


CAPTIONS = """# 图注（B01/B04/B07/B09，正式200题）

所有图的数据来源为 `outputs/formal/selected_analysis_test200_20261111/plot_data/`，
由 `scripts/analysis/summarize_selected_analysis200.py` 与
`scripts/analysis/b04_spectrum_stability.py` 生成；绘图脚本为
`scripts/plot_selected_analysis200.py`。Cantor，test200，rep01；除B04新秩外均为复用结果。

- `b01_four_cells`：模型路由×示例路由四格热图，两数据集同一色标；格内为
  Correct/200 与 Acc%。Base/S/R/J 复用 formal_v5，无新推理。
- `b01_interaction`：d_i=y_J−y_R−y_S+y_Base 的均值及配对bootstrap 95%CI
  （20000次，seed 20261111，同一qid索引整体重采样）；单位pp。交互CI为主，
  不对交互值套McNemar。
- `b04_rank_accuracy`：横r=1–6，纵Acc%，误差条为逐题绝对Acc的95%CI；
  竖虚线为当前参考秩（MathVista r4、ScienceQA r3，复用正式J）。相对参考秩的
  差值区间不画成绝对Acc误差条。r6为全秩SVD点，不是路由Raw。
- `b04_energy_reconstruction`：左累计能量、右行中心化重构MSE，分面绘制，
  不使用双轴。
- `b04_stability`：20次固定seed、不放回160/200锚点重采样（所有r共用列索引）；
  左为子空间夹角均值（上须为20次平均最大角），右为top5邻居重合率。
  r=6夹角为0是定义结果，不作独立稳定性证据；r=1为1维，cosine只反映符号。
- `b07_group_sizes`：按probe有效归一化答案分四组；一槽无效只排除该槽，
  组n之和为200。
- `b07_group_accuracy`：组内J/R/NoProbe准确率；小组n<5不解释区间，
  空组标n=0。共同错误组标题保留“共同错误”，不把未校准confidence叫正确概率。
- `b09_accuracy_cost`：固定设置下每题cost units与Acc%散点；cost units=
  模型因子×tokens/1000，不是货币账单；不连接成预算响应曲线。
- `b09_cost_stack`：probe、decision、expert、synthesis及未分配cost堆叠。
- `b09_calls_tokens`：J与A10 NoProbe的调用（左柱）与tokens（右柱），
  probe/host分段；judge成本单列，不计入在线答题成本。
- `b09_latency`：未生成。正式J无逐请求时间戳，不能可靠剔除待机；说明见
  `figures/b09_latency_insufficient.md`，原始P50/P95见`tables/b09_latency_quality.csv`。

共同限制：单rep、单套固定probe，不提供多种子标准差；κ0第二套2×2、预算扫描、
多生成种子未做；B04离线20次扰动不是20份生成样本。
"""


def main() -> int:
    plot_b01_four_cells()
    plot_b01_interaction()
    plot_b04_rank_accuracy()
    plot_b04_energy_reconstruction()
    plot_b04_stability()
    plot_b07_group_sizes()
    plot_b07_group_accuracy()
    plot_b09_accuracy_cost()
    plot_b09_cost_stack()
    plot_b09_calls_tokens()
    plot_b09_latency_note()
    (FIG / "captions.md").write_text(CAPTIONS, encoding="utf-8")
    print(f"[plot] wrote figures under {FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
