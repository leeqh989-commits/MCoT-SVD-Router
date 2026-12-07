"""
Phase1 管道 — 离线准备阶段
依次执行: M1→M2→M4→M5→M6→M7
所有中间产物自动保存到 outputs/phase1/
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    N_TRAIN_SUBSET, N_TEST_SUBSET,
    DEFAULT_ANCHOR_K, SVD_CVR_THRESHOLD,
    DEMO_COORD_SOURCE, DEMO_COORD_STRICT, SVD_MAPPER_NEIGHBOR_K,
    PHASE1_PRODUCTS as DEFAULT_PHASE1_PRODUCTS, BACKBONE_MODELS, PROBE_MODELS,
)
from src.utils.io_helper import IOHelper
from src.common.data_structures import Question


def run_phase1(
    dataset: str = "mathvista",
    construction_file: str | None = None,
    model_pool_size: int = 6,
    skip_m7: bool = False,
    phase1_dir: str | None = None,
):
    model_list = BACKBONE_MODELS[:model_pool_size]
    if model_pool_size not in {3, 6}:
        raise ValueError("model_pool_size must be 3 or 6")
    phase1_dir = phase1_dir or os.path.dirname(DEFAULT_PHASE1_PRODUCTS["train_questions"])
    PHASE1_PRODUCTS = {
        key: os.path.join(phase1_dir, os.path.basename(path))
        for key, path in DEFAULT_PHASE1_PRODUCTS.items()
    }
    os.makedirs(phase1_dir, exist_ok=True)
    print("=" * 60)
    print(
        f"Phase 1: dataset={dataset}, construction={construction_file}, "
        f"pool={model_pool_size}, K={DEFAULT_ANCHOR_K}"
    )
    print("=" * 60)

    # ============ M1: 数据加载 ============
    print("\n[M1] 加载数据...")
    from src.offline.m1_dataloader import load_dataset
    _, test_q = load_dataset(dataset)
    if construction_file:
        with open(construction_file, encoding="utf-8") as stream:
            train_q = [Question.from_dict(item) for item in json.load(stream)]
    else:
        train_q, _ = load_dataset(dataset)
    print(f"  {dataset} → construction={len(train_q)}, test={len(test_q)}")
    IOHelper.save_json(
        [q.to_dict() for q in train_q],
        PHASE1_PRODUCTS["train_questions"]
    )

    # ============ M2: 多模态语义编码 ============
    print("\n[M2] CLIP 多模态编码 (图片+文本)...")
    from src.offline.m2_multimodal_encoder import MultimodalEncoder
    encoder = MultimodalEncoder()
    sem_vecs = encoder.encode(train_q)
    print(f"  semantic_vecs: {sem_vecs.shape}")

    # ============ M4: 锚点聚类 ============
    print(f"\n[M4] 锚点聚类 (K={DEFAULT_ANCHOR_K})...")
    from src.offline.m4_anchor_selector import AnchorSelector
    result4 = AnchorSelector(K=DEFAULT_ANCHOR_K).select(train_q, encoder)
    anchor_q = result4["anchor_questions"]
    anchor_emb = result4["anchor_embeddings"]
    cov = result4["coverage_metrics"]
    print(f"  anchors={len(anchor_q)}, mean_nearest_dist={cov['mean_nearest_distance']:.3f}")

    IOHelper.save_json(
        [q.to_dict() for q in anchor_q],
        PHASE1_PRODUCTS["anchor_questions"]
    )
    IOHelper.save_array(anchor_emb, PHASE1_PRODUCTS["anchor_embeddings"])
    IOHelper.save_array(result4["cluster_labels"], PHASE1_PRODUCTS["cluster_labels"])

    # ============ M5: 多模型评测 (最耗时: L×K 次 API) ============
    print(f"\n[M5] 多模型评测 ({len(model_list)}模型 × {len(anchor_q)}题)")
    print(f"  *** 注意：这是真实 API 调用，需要确保 API key 已配置 (.env) ***")
    from src.offline.m5_model_evaluator import ModelEvaluator
    t0 = time.time()
    result5 = ModelEvaluator(
        model_list=model_list,
        probe_model_names=[m["name"] for m in PROBE_MODELS],
    ).evaluate(anchor_q)
    elapsed = (time.time() - t0) / 60
    print(f"  耗时: {elapsed:.1f}min, S_ans 均值: {result5['S_ans'].mean():.3f}")

    IOHelper.save_array(result5["S_ans"], PHASE1_PRODUCTS["S_ans"])
    IOHelper.save_json(result5["anchor_profiles"], PHASE1_PRODUCTS["anchor_profiles"])
    # 口径指纹单独存 sidecar: anchor_profiles.json 本体是裸 list (12 处加载点),
    # 包一层 dict 会让所有加载点失效。
    if result5.get("profile_panel"):
        IOHelper.save_json(result5["profile_panel"],
                           PHASE1_PRODUCTS["anchor_profiles_panel"])

    # ============ M6: SVD 分解 ============
    print("\n[M6] SVD 能力空间分解...")
    from src.offline.m6_svd_space import svd_decompose
    result6 = svd_decompose(
        result5["S_ans"], k=None, cvr_threshold=SVD_CVR_THRESHOLD
    )
    P, Z, k = result6["P"], result6["Z"], result6["k_selected"]
    P_route, model_bias = result6["P_route"], result6["model_bias"]
    print(f"  k={k}, P{P.shape}, Z{Z.shape}, cvr={result6['cvr'][k-1]:.3f}")

    IOHelper.save_array(P, PHASE1_PRODUCTS["svd_P"])
    IOHelper.save_array(P_route, PHASE1_PRODUCTS["svd_P_route"])
    IOHelper.save_array(model_bias, PHASE1_PRODUCTS["model_bias"])
    IOHelper.save_array(Z, PHASE1_PRODUCTS["svd_Z"])
    IOHelper.save_array(result6["Uk"], PHASE1_PRODUCTS["svd_U"])
    IOHelper.save_array(result6["Vk"], PHASE1_PRODUCTS["svd_V"])
    IOHelper.save_array(result6["sigma_k"], PHASE1_PRODUCTS["svd_Sigma"])

    if skip_m7:
        print("\n[M7] skipped by --skip-m7; M1-M6 outputs are complete.")
        return {"train_q": train_q, "test_q": test_q, "anchor_q": anchor_q,
                "anchor_emb": anchor_emb, "anchor_profiles": result5["anchor_profiles"],
                "P": P, "P_route": P_route, "model_bias": model_bias,
                "Z": Z, "k": k, "model_list": model_list, "encoder": encoder}

    # ============ M7: Demo 仓库构建 ============
    print(f"\n[M7] Demo 仓库构建 ({len(train_q)} 训练题)")
    print(f"  *** 每道题调用 Cantor 推理 API，耗时较长 ***")
    from src.offline.m7_demo_repository import build_demo_repository
    from src.online.cantor_engine import CantorEngine

    # demo 的 SVD 坐标来源 (2026-09 修正): 默认用 probe profile → M9(top-k)
    demo_profiles = None
    if DEMO_COORD_SOURCE == "profile":
        _p = PHASE1_PRODUCTS["demo_profiles"]
        if not os.path.isfile(_p):
            raise FileNotFoundError(
                f"[M7] DEMO_COORD_SOURCE='profile' 需要 {_p}，但文件不存在。\n"
                f"      请先运行:  python scripts/collect_demo_profiles.py\n"
                f"      (临时复现旧行为可把 config.DEMO_COORD_SOURCE 改为 'semantic')"
            )
        demo_profiles = IOHelper.load_json(_p).get("profiles", {})
        print(f"  已加载 demo profile: {len(demo_profiles)} 条 "
              f"(coord_source=profile, neighbor_k={SVD_MAPPER_NEIGHBOR_K})")
    else:
        print(f"  ⚠ coord_source='semantic' (旧行为, 坐标会塌缩, 仅供回归对照)")

    t0 = time.time()
    retriever = build_demo_repository(
        train_questions=train_q,
        anchor_embeddings=anchor_emb,
        anchor_svd_coords=Z,
        encoder=encoder,
        cantor_engine=CantorEngine(),
        coord_source=DEMO_COORD_SOURCE,
        demo_profiles=demo_profiles,
        anchor_profiles=result5["anchor_profiles"],
        neighbor_k=SVD_MAPPER_NEIGHBOR_K,
        strict=DEMO_COORD_STRICT,
        model_capability_vectors=P,
        model_names=[m["name"] for m in model_list],
    )
    elapsed = (time.time() - t0) / 60
    print(f"  {len(retriever)} demos, 耗时: {elapsed:.1f}min")

    _sc = np.linalg.norm(Z, axis=1).mean()
    _dc = np.linalg.norm(retriever.get_svd_coords(), axis=1).mean()
    print(f"  健康检查: demo ‖z_r‖/锚点尺度 = {_dc/_sc:.1%} "
          f"({'✅' if 0.60 <= _dc/_sc <= 1.00 else '❌ 疑似塌缩'})")

    IOHelper.save_array(retriever.get_svd_coords(), PHASE1_PRODUCTS["demo_svd_coords"])
    IOHelper.save_array(retriever.get_semantic_vecs(), PHASE1_PRODUCTS["demo_semantic_vecs"])
    IOHelper.save_json(
        [d.to_dict() for d in retriever.demos],
        PHASE1_PRODUCTS["demo_cantor_traces"]
    )

    # ============ 完成 ============
    phase1_out = os.path.dirname(PHASE1_PRODUCTS["train_questions"])
    print(f"\n{'='*60}")
    print(f"Phase 1 完成! 产物保存至: {phase1_out}")
    print(f"{'='*60}")

    return {
        "train_q": train_q,
        "test_q": test_q,
        "anchor_q": anchor_q,
        "anchor_emb": anchor_emb,
        "anchor_profiles": result5["anchor_profiles"],
        "P": P, "P_route": P_route, "model_bias": model_bias, "Z": Z, "k": k,
        "retriever": retriever,
        "encoder": encoder,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mathvista", "scienceqa"], default="mathvista")
    parser.add_argument("--construction-file", default=None)
    parser.add_argument("--model-pool-size", type=int, choices=[3, 6], default=6)
    parser.add_argument("--skip-m7", action="store_true")
    parser.add_argument("--phase1-dir", default=None)
    args = parser.parse_args()
    run_phase1(
        dataset=args.dataset,
        construction_file=args.construction_file,
        model_pool_size=args.model_pool_size,
        skip_m7=args.skip_m7,
        phase1_dir=args.phase1_dir,
    )
