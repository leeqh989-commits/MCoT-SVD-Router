"""快速端到端测试 - 模拟模式"""
import sys
sys.path.insert(0, ".")

from src.offline.m1_dataloader import load_dataset
from src.offline.m2_multimodal_encoder import MultimodalEncoder
from src.offline.m4_anchor_selector import AnchorSelector
from src.offline.m5_model_evaluator import ModelEvaluator
from src.offline.m6_svd_space import svd_decompose
from src.config import PROBE_MODELS, BACKBONE_MODELS
from src.online.m8_profile_builder import build_profile
from src.online.m9_svd_mapper import estimate_svd_coordinate
from src.online.m11_model_router import route_single_backbone
from src.evaluation.m14_metrics_calculator import M14MetricsCalculator

print("=" * 50)
print("模拟模式端到端管线测试")
print("=" * 50)

# M1: 数据加载
train_q, test_q = load_dataset("scienceqa")
print(f"[M1] 数据加载: train={len(train_q)}, test={len(test_q)}")

# M4: 锚点聚类
encoder = MultimodalEncoder()
selector = AnchorSelector(K=50)
result4 = selector.select(train_q[:200], encoder)
anchor_q = result4["anchor_questions"]
a_emb = result4["anchor_embeddings"]
metrics = result4["coverage_metrics"]
print(f"[M4] 锚点聚类: anchors={len(anchor_q)}, nearest_dist={metrics['mean_nearest_distance']:.3f}")

# M5: 多模型评测
result5 = ModelEvaluator().evaluate(anchor_q)
S_comb = result5["S_combined"]
a_profiles = result5["anchor_profiles"]
print(f"[M5] 多模型评测: S.shape={S_comb.shape}, profiles={len(a_profiles)}")

# M6: SVD 分解
result6 = svd_decompose(S_comb, k=None, cvr_threshold=0.85)
P = result6["P"]
Z = result6["Z"]
k = result6["k_selected"]
print(f"[M6] SVD: k={k}, P{P.shape}, Z{Z.shape}, cvr={result6['cvr'][k-1]:.3f}")

# M8: Profile 构建
prof = build_profile(test_q[0], PROBE_MODELS)
print(f"[M8] Profile: agreement={prof['agreement']:.2f}, entropy={prof['entropy']:.2f}")

# M9: SVD 映射
z_hat = estimate_svd_coordinate(prof, a_profiles, Z)
print(f"[M9] SVD映射: z_hat.shape={z_hat.shape}")

# M11: 模型路由
result11 = route_single_backbone(z_hat, prof, P, model_configs=BACKBONE_MODELS)
print(f"[M11] 模型路由: selected={result11['selected_backbone']}")

# M14: 评估 (最简版仅 Acc)
calc = M14MetricsCalculator({})
preds = ["A"] * 5 + ["B"] * 5
gts = ["A"] * 5 + ["B"] * 5
m14_result = calc.compute_all(preds, gts, test_q[:10])
print(f"[M14] 评估: Acc={m14_result['Acc']:.2f}")

print("=" * 50)
print("全部通过!")
print("=" * 50)
