# -*- coding: utf-8 -*-
"""
构建 SVD 维度消融 (k=1/2/3/…) 的独立离线产物 —— **零 API**。

为什么这条消融特别划算
----------------------
P 和 Z 都是从同一份 S_ans 现算出来的, `svd_decompose(S, k=…)` 是纯 numpy。
所以换 k **不需要任何 API 调用**; 唯一的在线成本是之后跑一遍 B5 的 200 次 Cantor。

唯一要小心的连带影响
--------------------
Z 的维数变了以后, **demo_svd_coords 必须跟着重算** ——
否则 M10 里 `_cosine_similarity(z_hat(1维), demo_coord(4维))` 会直接
`ValueError: shapes (1,) and (4,) not aligned`。
本脚本调用 `scripts/recompute_demo_svd_coords.recompute(...)` 零 API 重算它,
复用那边的全部体检与写盘守卫。

产物写到**另一个目录**, 绝不碰 outputs/phase1。之后用环境变量指过去:
    $env:MCOT_PHASE1_DIR="outputs\\phase1_k1"
    python scripts\\run_phase2.py --groups B5 --out-dir outputs\\phase2_k1_B5

用法
----
    # ① 零 API 自检 (会顺带报"这个 k 会把路由改动多少题")
    python scripts/build_svd_k_phase1.py --k 1 --out-dir outputs/phase1_k1 --dry-run
    # ② 真写盘 (仍然零 API)
    python scripts/build_svd_k_phase1.py --k 1 --out-dir outputs/phase1_k1 --force
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

# 与 k 无关、原样搬过去的产物
COPY_AS_IS = [
    "test_profiles.json",          # ★ 查询侧 profile 缓存, 必须逐字节一致
    "S_ans.npy",                   # ★ 模型×锚点评分矩阵 —— k 就是从这里算出来的
    "anchor_profiles.json",        # 锚点的 probe profile (与 k 无关)
    "anchor_questions.json",
    "anchor_embeddings.npy",
    "cluster_labels.npy",
    "demo_cantor_traces.json",     # demo 池不变
    "demo_semantic_vecs.npy",
    "demo_profiles.json",          # demo 侧 profile (重算坐标时要它)
    "train_questions.json",
]
OPTIONAL = ["anchor_profiles.panel.json"]


def main(argv: List[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    ap = argparse.ArgumentParser(description="构建 k 消融的离线产物 (零 API)")
    ap.add_argument("--k", type=int, required=True, help="目标 SVD 维度")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--src-dir", default=os.path.join(ROOT, "outputs", "phase1"))
    ap.add_argument("--dry-run", action="store_true", help="只体检 + 报路由扰动, 不写盘")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    out_dir = a.out_dir if os.path.isabs(a.out_dir) else os.path.abspath(
        os.path.join(ROOT, a.out_dir))
    src_dir = os.path.abspath(a.src_dir)
    norm = lambda p: os.path.normcase(os.path.abspath(p))  # noqa: E731

    print("=" * 100)
    print(f"SVD 维度消融产物构建   k={a.k}")
    print("=" * 100)
    print(f"  源目录   : {src_dir}")
    print(f"  目标目录 : {out_dir}")
    print(f"  dry-run  : {a.dry_run}")

    if norm(out_dir) == norm(src_dir) or norm(out_dir) == norm(
            os.path.join(ROOT, "outputs", "phase1")):
        print("\n❌ 目标目录是基线目录, 已拒绝。")
        return 2
    miss = [f for f in COPY_AS_IS if not os.path.isfile(os.path.join(src_dir, f))]
    if miss:
        print(f"\n❌ 源目录缺文件: {miss}")
        return 2
    os.makedirs(out_dir, exist_ok=True)
    existing = [f for f in os.listdir(out_dir) if not f.endswith(".bak")]
    if existing and not a.force:
        print(f"\n⚠ 目标目录非空 ({len(existing)} 项)。加 --force 覆盖。")
        print(f"    python scripts\\build_svd_k_phase1.py --k {a.k} "
              f"--out-dir {os.path.relpath(out_dir, ROOT)} --force")
        return 2

    from config import (BACKBONE_MODELS, PROBE_MODELS, MODELSCORE_ETA,
                        MODELSCORE_LAMBDA, MODELSCORE_MU, SVD_MAPPER_NEIGHBOR_K,
                        SVD_CVR_THRESHOLD)
    from src.offline.m6_svd_space import svd_decompose
    from src.online.m9_svd_mapper import estimate_svd_coordinate
    from src.online.m11_model_router import compute_model_scores
    from src.offline.m1_dataloader import load_dataset
    from src.utils.io_helper import IOHelper
    import importlib.util

    names = [m["name"] for m in BACKBONE_MODELS]
    probe_names = [m["name"] for m in PROBE_MODELS]

    # ---------- 1) 搬运 ----------
    print("\n[1/4] 搬运与 k 无关的产物...")
    for f in COPY_AS_IS + OPTIONAL:
        s = os.path.join(src_dir, f)
        if not os.path.isfile(s):
            if f in OPTIONAL:
                continue
            print(f"   ❌ 缺 {f}")
            return 3
        shutil.copy2(s, os.path.join(out_dir, f))
        print(f"   {f:<28} {os.path.getsize(os.path.join(out_dir, f)):>12,} B")

    # ---------- 2) M6 用指定 k 重算 P / Z ----------
    S = np.load(os.path.join(out_dir, "S_ans.npy")).astype(np.float64)
    L, K = S.shape
    print(f"\n[2/4] M6 SVD 分解 (S_ans{S.shape}) ...")
    auto = svd_decompose(S, k=None, cvr_threshold=SVD_CVR_THRESHOLD)
    if a.k > min(L, K):
        print(f"   ❌ k={a.k} 超过秩上限 min(L,K)={min(L, K)}")
        return 3
    r = svd_decompose(S, k=a.k)
    P, Z = r["P"], r["Z"]
    print(f"   自动 k (CVR≥{SVD_CVR_THRESHOLD}) = {auto['k_selected']}   本次 k = {r['k_selected']}")
    print(f"   该 k 的累积方差解释 = {r['cvr'][-1] * 100:.1f}%   "
          f"重构 MSE = {r['reconstruction_error']:.6f}")

    if not a.dry_run:
        IOHelper.save_array(P, os.path.join(out_dir, "P.npy"))
        IOHelper.save_array(Z, os.path.join(out_dir, "Z.npy"))
        IOHelper.save_array(r["Uk"], os.path.join(out_dir, "Uk.npy"))
        IOHelper.save_array(r["Vk"], os.path.join(out_dir, "Vk.npy"))
        IOHelper.save_array(r["sigma_k"], os.path.join(out_dir, "sigma_k.npy"))
        print(f"   已写 P{P.shape} Z{Z.shape} Uk/Vk/sigma_k")

    # ---------- 3) 重算 demo 坐标 (零 API) ----------
    print("\n[3/4] 重算 demo_svd_coords (零 API, 复用 recompute_demo_svd_coords)...")
    spec = importlib.util.spec_from_file_location(
        "recompute_demo_svd_coords",
        os.path.join(ROOT, "scripts", "recompute_demo_svd_coords.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    products_out = {
        "demo_cantor_traces": os.path.join(out_dir, "demo_cantor_traces.json"),
        "demo_profiles": os.path.join(out_dir, "demo_profiles.json"),
        "demo_semantic_vecs": os.path.join(out_dir, "demo_semantic_vecs.npy"),
        "demo_svd_coords": os.path.join(out_dir, "demo_svd_coords.npy"),
        "anchor_profiles": os.path.join(out_dir, "anchor_profiles.json"),
        "anchor_embeddings": os.path.join(out_dir, "anchor_embeddings.npy"),
        "svd_Z": os.path.join(out_dir, "Z.npy"),
    }
    if a.dry_run:
        # dry-run 时 Z.npy 还没落盘 → 临时落到内存文件, 让体检照常跑
        tmp = os.path.join(out_dir, "_tmp_Z_for_dryrun.npy")
        np.save(tmp, Z)
        products_out["svd_Z"] = tmp
    rc = mod.recompute(products_out, neighbor_k=SVD_MAPPER_NEIGHBOR_K,
                       strict=True, dry_run=a.dry_run)
    if a.dry_run and os.path.isfile(os.path.join(out_dir, "_tmp_Z_for_dryrun.npy")):
        os.remove(os.path.join(out_dir, "_tmp_Z_for_dryrun.npy"))
    if rc != 0:
        print("   ❌ demo 坐标重算失败")
        return 4

    # ---------- 4) 离线报"这个 k 会把路由改动多少题" ----------
    print("\n[4/4] 离线路由对比 (零 API) —— 这条消融的操纵强度")
    _, test_q = load_dataset("mathvista")
    cache = json.load(open(os.path.join(out_dir, "test_profiles.json"),
                           encoding="utf-8"))["profiles"]
    aps = json.load(open(os.path.join(out_dir, "anchor_profiles.json"), encoding="utf-8"))
    SrcZ = np.load(os.path.join(src_dir, "Z.npy")).astype(np.float64)
    SrcP = np.load(os.path.join(src_dir, "P.npy")).astype(np.float64)
    qids = [q.qid for q in test_q if q.qid in cache]

    def route(Pm: np.ndarray, Zm: np.ndarray) -> List[str]:
        out = []
        for qid in qids:
            prof = cache[qid]
            z = estimate_svd_coordinate(prof, aps, Zm,
                                        neighbor_k=min(SVD_MAPPER_NEIGHBOR_K, Zm.shape[0]))
            sc = compute_model_scores(
                z_hat=z, profile=prof, model_capability_vectors=Pm,
                model_configs=BACKBONE_MODELS, eta=MODELSCORE_ETA,
                lambda_=MODELSCORE_LAMBDA, mu=MODELSCORE_MU,
                probe_model_names=probe_names,
            )
            out.append(names[int(np.argmax(sc))])
        return out

    base = route(SrcP, SrcZ)
    new = route(P, Z)
    agree = sum(1 for x, y in zip(base, new) if x == y)
    print(f"   基准 (k={SrcZ.shape[1]}) 骨干分布 : "
          f"{dict(Counter(base).most_common())}")
    print(f"   本次 (k={a.k}) 骨干分布        : "
          f"{dict(Counter(new).most_common())}")
    print(f"   **与基准一致 {agree}/{len(qids)}  → 换模型 {len(qids) - agree} 题**")
    print(f"   参考刻度: E-A3(能力项置零, 实测 −6.5pp, p=0.035) 换 116/200;")
    print(f"             去SVD(原始评分) 换 38/200。")

    man = {
        "ablation": f"SVD dimension k={a.k}",
        "k": int(r["k_selected"]), "k_auto": int(auto["k_selected"]),
        "cvr_at_k": float(r["cvr"][-1]),
        "reconstruction_mse": float(r["reconstruction_error"]),
        "routing_agree_with_baseline": agree,
        "routing_changed": len(qids) - agree,
        "baseline_k": int(SrcZ.shape[1]),
        "backbone_dist_new": dict(Counter(new)),
        "backbone_dist_baseline": dict(Counter(base)),
        "dry_run": a.dry_run,
    }
    IOHelper.save_json(man, os.path.join(out_dir, "build_manifest.json"))

    if a.dry_run:
        print("\n" + "=" * 100)
        print("[dry-run] 未写盘 (Z/P/demo 坐标均未落盘)。")
        print("=" * 100)
        print(f"  正式生成 (仍然零 API):")
        print(f"    python scripts\\build_svd_k_phase1.py --k {a.k} "
              f"--out-dir {os.path.relpath(out_dir, ROOT)} --force")
    else:
        print("\n" + "=" * 100)
        print("✅ 离线产物完成 (全程零 API)。接下来在线跑 B5 (200 次 Cantor):")
        print("=" * 100)
        print(f'  $env:MCOT_PHASE1_DIR="{os.path.relpath(out_dir, ROOT)}"')
        print(f"  python scripts\\run_phase2.py --groups B5 "
              f"--out-dir outputs\\phase2_k{a.k}_B5")
        print()
        print("  跑完后把本清单拷到结果目录, 总表才能自动标出这是哪条消融:")
        print(f"  copy {os.path.relpath(out_dir, ROOT)}\\build_manifest.json "
              f"outputs\\phase2_k{a.k}_B5\\")
        print("  然后并入总表:")
        print(f"  python scripts\\analysis\\consolidate_all_results.py "
              f"--extra k{a.k}=outputs\\phase2_k{a.k}_B5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
