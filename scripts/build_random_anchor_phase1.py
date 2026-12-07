# -*- coding: utf-8 -*-
"""
构建消融 E-A1「随机锚点」的独立离线产物 (M4 随机 → M5 → M6)。

为什么单独一个脚本, 而不给 run_phase1.py 加开关
------------------------------------------------
`run_phase1.py` 会走 **M7 `build_demo_repository`**, 那一步对全部 800 道训练题
**各调一次 Cantor 四阶段推理** (`run_phase1.py:95`), 并**覆盖 demo_cantor_traces.json**。
而这一次消融**完全不需要重建 demo trace**:
  · 候选池仍是同一批 800 道训练题 (200 个锚点 ⊂ 800 条 demo, 已核验);
  · demo 的文本/语义向量/profile 与"选哪 200 个当锚点"无关;
  · 受锚点影响的只有 `demo_svd_coords` —— 用 scripts/recompute_demo_svd_coords.py 零 API 重算。
所以这里只做 M4→M5→M6, 把 M7 整个跳过, 省下 800 次四阶段调用 (约 8~20 小时)。

产物写到**另一个目录**, 绝不碰 outputs/phase1。

用法
----
    # ① 先离线自检: 不调任何 API, 只造锚点 + 核对一致性 + 报覆盖率对比
    python scripts/build_random_anchor_phase1.py --out-dir outputs/phase1_randanchor --dry-run

    # ② 真跑 (M5 会调 API)
    python scripts/build_random_anchor_phase1.py --out-dir outputs/phase1_randanchor

    # ③ 之后两条命令 (见脚本结尾打印)
    $env:MCOT_PHASE1_DIR="outputs/phase1_randanchor"
    python scripts/recompute_demo_svd_coords.py
    python scripts/run_phase2.py --groups B5 --out-dir outputs/phase2_randanchor_B5

成本 (实测口径)
---------------
    M5 = 6 模型 × 200 锚点 = **1200 次零样本 VLM 调用**
       + 每次调用后还有一次 **AI 判分**调用 (qwen-plus, JUDGE_API_CONFIG) ≈ 1200 次
    合计约 2400 次单阶段调用; 并发 4 → 估计 1~1.5 小时。
    (M5 的判分代码 _judge_answer 在 m5_model_evaluator.py:264)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

# ---- 与锚点无关、必须原样搬过去的产物 (全部零 API) ----
# test_profiles.json 尤其关键: TEST_PROFILE_CACHE 定义在 PHASE1_DIR 下,
# 不搬过去 → M13 会回退到实时 probe 调用 (600 次), 而且**查询侧 profile 会与
# 现批次不一致** (probe 在 temperature=0 下也不确定), 对照组就不干净了。
COPY_AS_IS = [
    "test_profiles.json",       # ★ 查询侧 profile 缓存, 必须逐字节一致
    "demo_cantor_traces.json",  # demo 池 (800 条) 不变
    "demo_semantic_vecs.npy",   # demo 语义向量 (同时就是 800 条训练题的 CLIP 编码)
    "demo_profiles.json",       # demo 侧 profile (800 条)
    "train_questions.json",     # 训练池 (800 条) 及其顺序
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="构建 E-A1 随机锚点的离线产物")
    p.add_argument("--out-dir", required=True, help="新产物目录 (不能等于源目录)")
    p.add_argument("--src-dir", default=os.path.join(ROOT, "outputs", "phase1"),
                   help="源 Phase1 目录 (默认 outputs/phase1)")
    p.add_argument("--anchor-strategy", choices=["random", "centroid"], default="random",
                   help="random = 均匀随机 (E-A1 字面版, 覆盖变差 11%%); "
                        "centroid = 全局质心最近的 K 个 (强操纵版, 覆盖变差 67%%)")
    p.add_argument("--seed", type=int, default=20260919, help="随机种子 (锚点抽样)")
    p.add_argument("--k", type=int, default=None, help="锚点数 (默认取 config.DEFAULT_ANCHOR_K)")
    p.add_argument("--svd-k", type=int, default=4,
                   help="SVD 维度, **必须固定** (默认 4) —— 否则换 S_ans 后自动选 k 会变, "
                        "一条消融变成两条")
    p.add_argument("--workers", type=int, default=None, help="M5 并发数 (默认读 config)")
    p.add_argument("--dry-run", action="store_true",
                   help="只造锚点 + 核对一致性 + 报覆盖率对比, **不调任何 API**")
    p.add_argument("--force", action="store_true", help="目标目录非空时也继续")
    return p


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(ROOT, path))


def same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def main(argv: List[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    a = build_parser().parse_args(argv)

    out_dir = resolve(a.out_dir)
    src_dir = resolve(a.src_dir)

    print("=" * 104)
    print("E-A1「随机锚点」离线产物构建")
    print("=" * 104)
    print(f"  源目录   : {src_dir}")
    print(f"  目标目录 : {out_dir}")
    print(f"  种子     : {a.seed}   SVD k (固定): {a.svd_k}   dry-run: {a.dry_run}")

    # ---------------- 守卫 ----------------
    if same_path(out_dir, src_dir):
        print("\n❌ 目标目录与源目录相同 —— 会覆盖主实验依赖的基线产物, 已拒绝。")
        return 2
    if same_path(out_dir, os.path.join(ROOT, "outputs", "phase1")):
        print("\n❌ 目标目录就是 outputs/phase1, 已拒绝。")
        return 2
    if not os.path.isdir(src_dir):
        print(f"\n❌ 源目录不存在: {src_dir}")
        return 2
    for f in COPY_AS_IS:
        if not os.path.isfile(os.path.join(src_dir, f)):
            print(f"\n❌ 源目录缺少必需文件: {f}")
            return 2

    os.makedirs(out_dir, exist_ok=True)
    existing = [f for f in os.listdir(out_dir) if not f.endswith(".bak")]
    if existing and not a.force:
        print(f"\n⚠ 目标目录非空 ({len(existing)} 项) —— 不覆盖已有产物。")
        print(f"  现有: {sorted(existing)[:10]}")
        print(f"  若确认要覆盖 (例如 dry-run 之后正式跑), 请加 --force:")
        print(f"    python scripts\\build_random_anchor_phase1.py "
              f"--out-dir {os.path.relpath(out_dir, ROOT)} "
              f"--anchor-strategy {a.anchor_strategy} --force")
        return 2

    # ---------------- 1) 搬运与锚点无关的产物 ----------------
    print("\n[1/5] 搬运与锚点无关的产物 (零 API)...")
    for f in COPY_AS_IS:
        s, d = os.path.join(src_dir, f), os.path.join(out_dir, f)
        shutil.copy2(s, d)
        print(f"   {f:<28} {os.path.getsize(d):>12,} B")

    # ---------------- 2) 载入训练池 + 校验嵌入对齐 ----------------
    print("\n[2/5] 载入训练池并校验嵌入对齐...")
    train = json.load(open(os.path.join(out_dir, "train_questions.json"), encoding="utf-8"))
    train_ids = [q["qid"] for q in train]
    dsv = np.load(os.path.join(out_dir, "demo_semantic_vecs.npy")).astype(np.float64)
    demos = json.load(open(os.path.join(out_dir, "demo_cantor_traces.json"), encoding="utf-8"))
    demo_ids = [d["question"]["qid"] for d in demos]

    print(f"   训练题 {len(train_ids)}   demo_semantic_vecs {dsv.shape}   demo traces {len(demo_ids)}")
    if dsv.shape[0] != len(train_ids):
        print("   ❌ demo_semantic_vecs 行数与训练题数不一致")
        return 3
    if demo_ids != train_ids:
        print("   ❌ demo traces 的 qid 顺序 != train_questions 顺序 —— 行序错位, 拒绝继续")
        return 3
    print("   ✅ 训练题 / 语义向量 / demo 三者的行序完全一致")

    # 用**已落盘的** anchor_embeddings 反证 dsv 就是训练题的 CLIP 编码:
    #   若 anchor_embeddings == dsv[anchor_indices] 逐位相同, 则可零编码地取随机锚点嵌入。
    old_aq = json.load(open(os.path.join(src_dir, "anchor_questions.json"), encoding="utf-8"))
    old_aemb = np.load(os.path.join(src_dir, "anchor_embeddings.npy")).astype(np.float64)
    old_idx = [train_ids.index(q["qid"]) for q in old_aq]
    sub = dsv[old_idx]
    if sub.shape != old_aemb.shape or not np.array_equal(sub, old_aemb):
        print("   ❌ 现锚点嵌入 != demo_semantic_vecs[现锚点索引] —— 无法零编码复用, 拒绝继续")
        print(f"      形状 {sub.shape} vs {old_aemb.shape}, "
              f"最大差 {np.max(np.abs(sub - old_aemb)) if sub.shape == old_aemb.shape else 'n/a'}")
        return 3
    print("   ✅ 现锚点嵌入 == demo_semantic_vecs[现锚点索引] (逐位相同)")
    print("      → 随机锚点的嵌入可以直接切片取, 不需要重新 CLIP 编码")

    # ---------------- 3) M4 随机抽锚点 ----------------
    from config import DEFAULT_ANCHOR_K, N_TRAIN_SUBSET
    from src.common.data_structures import Question
    from src.offline.m4_anchor_selector import AnchorSelector
    from src.utils.io_helper import IOHelper

    K = a.k if a.k else (DEFAULT_ANCHOR_K or 200)
    print(f"\n[3/5] M4 抽锚点 (K={K}, strategy={a.anchor_strategy})...")

    class _PrecomputedEncoder:
        """喂给 M4 的 shim: 直接返回落盘的 800×768 嵌入, 不重新编码。

        这样 M4 的抽样与覆盖率计算走的是**同一段已测过的代码**,
        同时保证锚点嵌入与训练集行序严格对齐。
        """

        def encode(self, questions):
            if len(questions) != dsv.shape[0]:
                raise ValueError(
                    f"shim 只覆盖全部训练题: 传入 {len(questions)} != {dsv.shape[0]}"
                )
            return dsv

    qs = [Question.from_dict(q) for q in train]
    res4 = AnchorSelector(K=K, seed=a.seed, strategy=a.anchor_strategy).select(
        qs, _PrecomputedEncoder()
    )
    rng_idx = np.asarray(res4["anchor_indices"])
    cov_rand = res4["coverage_metrics"]

    # 同一套代码算一遍"聚类代表性锚点"的覆盖率, 供直接对照
    emb_u = dsv / (np.linalg.norm(dsv, axis=1, keepdims=True) + 1e-12)
    anc_u = old_aemb / (np.linalg.norm(old_aemb, axis=1, keepdims=True) + 1e-12)
    nd_clu = 1.0 - (emb_u @ anc_u.T).max(axis=1)
    cov_clu = {
        "mean_nearest_distance": float(nd_clu.mean()),
        "outlier_rate": float((nd_clu > 0.5).mean()),
    }

    _label = "均匀随机" if a.anchor_strategy == "random" else "全局质心最近"
    print(f"   {_label}锚点: 索引 {len(rng_idx)} 个, 无重复 = "
          f"{len(set(rng_idx.tolist())) == len(rng_idx)}")
    ov = len(set(rng_idx.tolist()) & set(old_idx))
    print(f"   与现锚点重合  : {ov}/{K}" +
          (f"  (均匀随机抽 200/800 的期望重合 ≈ {K * K / len(train_ids):.0f})"
           if a.anchor_strategy == "random" else ""))
    print()
    print(f"   {'覆盖率指标':<28}{'聚类代表性(现)':>18}{'本策略(E-A1)':>18}{'变差':>10}")
    for key in ("mean_nearest_distance", "outlier_rate"):
        c, r = cov_clu[key], cov_rand[key]
        rel = f"{(r - c) / c * 100:>9.1f}%" if c > 0 else f"{'—':>10}"
        print(f"   {key:<28}{c:>18.4f}{r:>18.4f}{rel}")
    print(f"   {'anchor_mean_pairwise_distance':<28}{'—':>18}"
          f"{cov_rand.get('anchor_mean_pairwise_distance', float('nan')):>18.4f}{'—':>10}")
    print("   ↑ 这两项一定会变差 —— 这是『消融确实生效』的证据, 不是 bug;")
    print("     它们的相对变化量就是本次消融的『操纵强度』, 必须写进报告。")

    IOHelper.save_json([q.to_dict() for q in res4["anchor_questions"]],
                       os.path.join(out_dir, "anchor_questions.json"))
    IOHelper.save_array(res4["anchor_embeddings"],
                        os.path.join(out_dir, "anchor_embeddings.npy"))
    IOHelper.save_array(res4["cluster_labels"],
                        os.path.join(out_dir, "cluster_labels.npy"))
    print(f"\n   已写 anchor_questions.json / anchor_embeddings.npy / cluster_labels.npy")

    if a.dry_run:
        man = {
            "ablation": f"E-A1 anchor strategy = {a.anchor_strategy}",
            "strategy": a.anchor_strategy, "seed": a.seed,
            "K": K, "svd_k_pinned": a.svd_k, "train_pool": len(train_ids),
            "overlap_with_cluster_anchors": len(set(rng_idx.tolist()) & set(old_idx)),
            "coverage_random": {k: (None if v != v else v) for k, v in cov_rand.items()},
            "coverage_cluster_current": cov_clu,
            "dry_run": True,
        }
        IOHelper.save_json(man, os.path.join(out_dir, "build_manifest.json"))
        print("\n" + "=" * 104)
        print("[dry-run] 到此为止, 没有调用任何 API。")
        print("=" * 104)
        print("  产物已生成, 可直接检查。正式跑 (会重抽同样的锚点, 需要 --force 覆盖) :")
        print(f"    python scripts\\build_random_anchor_phase1.py "
              f"--out-dir {os.path.relpath(out_dir, ROOT)} "
              f"--anchor-strategy {a.anchor_strategy} --force")
        return 0

    # ---------------- 4) M5 多模型评测 ----------------
    from config import BACKBONE_MODELS, PROBE_MODELS, SVD_CVR_THRESHOLD
    from src.offline.m5_model_evaluator import ModelEvaluator

    print(f"\n[4/5] M5 多模型评测 ({len(BACKBONE_MODELS)} 模型 × {K} 锚点)")
    print(f"   *** 真实 API 调用: 约 {len(BACKBONE_MODELS) * K} 次零样本 "
          f"+ 约 {len(BACKBONE_MODELS) * K} 次 AI 判分 ***")
    print(f"   *** 预计 1~1.5 小时; 期间请勿断网 (网络抖动会导致静默错答) ***")
    t0 = time.time()
    ev = ModelEvaluator(max_workers=a.workers).evaluate(
        res4["anchor_questions"]
    )
    print(f"   耗时 {(time.time() - t0) / 60:.1f} min, S_ans 均值 {ev['S_ans'].mean():.3f}")

    S_new = ev["S_ans"]
    S_old = np.load(os.path.join(src_dir, "S_ans.npy"))
    print("\n   S_ans 逐模型正确率 (新随机锚点 vs 现聚类锚点):")
    print(f"     {'模型':<26}{'现(聚类)':>10}{'新(随机)':>10}{'差':>9}")
    for l, m in enumerate(BACKBONE_MODELS):
        o = float(S_old[l].mean()) if l < S_old.shape[0] else float("nan")
        nw = float(S_new[l].mean())
        print(f"     {m['name']:<26}{o:>10.3f}{nw:>10.3f}{nw - o:>+9.3f}")
    # 探针槽的 ERROR 计数 (M5 把异常吞成 answer="ERROR", 不报错, 必须自己查)
    err = 0
    for pr in ev["anchor_profiles"]:
        for i, ans in enumerate(pr.get("answers", [])):
            if not str(ans).strip() or "ERROR" in str(ans)[:200].upper():
                err += 1
    print(f"   探针槽位异常(空/ERROR)数: {err} / {K * len(PROBE_MODELS)}")
    if err > K * len(PROBE_MODELS) * 0.05:
        print("   ⚠ 异常比例 >5% —— 先查网络/额度, 不要直接用它跑实验")

    IOHelper.save_array(S_new, os.path.join(out_dir, "S_ans.npy"))
    IOHelper.save_json(ev["anchor_profiles"], os.path.join(out_dir, "anchor_profiles.json"))
    if ev.get("profile_panel"):
        IOHelper.save_json(ev["profile_panel"],
                           os.path.join(out_dir, "anchor_profiles.panel.json"))

    # ---------------- 5) M6 SVD (k 固定) ----------------
    from src.offline.m6_svd_space import svd_decompose

    print(f"\n[5/5] M6 SVD 分解 (k 固定为 {a.svd_k}; 同时报自动选出的 k)...")
    auto = svd_decompose(S_new, k=None, cvr_threshold=SVD_CVR_THRESHOLD)
    fixed = svd_decompose(S_new, k=a.svd_k, cvr_threshold=SVD_CVR_THRESHOLD)
    print(f"   自动 k (CVR≥{SVD_CVR_THRESHOLD}) = {auto['k_selected']}   "
          f"本次固定 k = {fixed['k_selected']}")
    if auto["k_selected"] != fixed["k_selected"]:
        print(f"   ⚠ 自动 k 与固定的 {a.svd_k} 不同 —— 保持固定值以确保"
              f"『只有锚点变了』这一个差别 (自动值仅作诊断记录)")
    P, Z = fixed["P"], fixed["Z"]
    print(f"   P{P.shape}  Z{Z.shape}  CVR={fixed['cvr'][fixed['k_selected']-1]:.3f}")

    IOHelper.save_array(P, os.path.join(out_dir, "P.npy"))
    IOHelper.save_array(Z, os.path.join(out_dir, "Z.npy"))
    IOHelper.save_array(fixed["Uk"], os.path.join(out_dir, "Uk.npy"))
    IOHelper.save_array(fixed["Vk"], os.path.join(out_dir, "Vk.npy"))
    IOHelper.save_array(fixed["sigma_k"], os.path.join(out_dir, "sigma_k.npy"))

    man = {
        "ablation": (f"E-A1 anchor strategy: cluster-representative -> "
                     f"{a.anchor_strategy}"),
        "strategy": a.anchor_strategy, "seed": a.seed, "K": K,
        "svd_k_pinned": int(fixed["k_selected"]), "svd_k_auto": int(auto["k_selected"]),
        "train_pool": len(train_ids),
        "overlap_with_cluster_anchors": len(set(rng_idx.tolist()) & set(old_idx)),
        "coverage_random": {k: (None if v != v else v) for k, v in cov_rand.items()},
        "coverage_cluster_current": cov_clu,
        "s_ans_mean_new": float(S_new.mean()),
        "s_ans_mean_current": float(S_old.mean()),
        "probe_slot_errors": err,
        "note": ("demo_svd_coords 尚未重算; 请在本目录下运行 "
                 "scripts/recompute_demo_svd_coords.py"),
    }
    IOHelper.save_json(man, os.path.join(out_dir, "build_manifest.json"))

    print("\n" + "=" * 104)
    print("✅ 离线部分完成。接下来两条命令 (注意先设环境变量):")
    print("=" * 104)
    rel = os.path.relpath(out_dir, ROOT)
    tag = a.anchor_strategy
    print(f'  $env:MCOT_PHASE1_DIR="{rel}"')
    print("  python scripts\\recompute_demo_svd_coords.py                    # 零 API")
    print(f"  python scripts\\run_phase2.py --groups B5 "
          f"--out-dir outputs\\phase2_anchor_{tag}_B5   # 200 次 Cantor")
    print()
    print("  跑完后把本清单拷到结果目录, 总表才能自动标出这是哪条消融:")
    print(f"  copy {rel}\\build_manifest.json outputs\\phase2_anchor_{tag}_B5\\")
    print("  然后并入总表:")
    print(f"  python scripts\\analysis\\consolidate_all_results.py "
          f"--extra anchor_{tag}=outputs\\phase2_anchor_{tag}_B5")
    print()
    print(f"  产物清单: {sorted(f for f in os.listdir(out_dir) if not f.endswith('.bak'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
