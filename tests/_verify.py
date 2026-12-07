"""验证所有模块导入 - 无模拟模式"""
import sys; sys.path.insert(0, ".")

from src.config import N_TRAIN_SUBSET, N_TEST_SUBSET, BACKBONE_MODELS, PROBE_MODELS
from src.offline.m1_dataloader import load_dataset
from src.offline.m2_multimodal_encoder import MultimodalEncoder
from src.offline.m3_hidden_state_extractor import HiddenStateExtractor
from src.offline.m4_anchor_selector import AnchorSelector
from src.offline.m5_model_evaluator import ModelEvaluator
from src.offline.m6_svd_space import svd_decompose
from src.offline.m7_demo_repository import build_demo_repository
from src.online.m8_profile_builder import build_profile
from src.online.m9_svd_mapper import estimate_svd_coordinate
from src.online.m10_demo_retriever import retrieve_demos
from src.online.m11_model_router import route_single_backbone
from src.online.m12_cantor_adapter import M12CantorAdapter
from src.experiments.m13_experiment_runner import M13ExperimentRunner
from src.evaluation.m14_metrics_calculator import M14MetricsCalculator
from src.utils.vlm_client import VLMClient
from src.utils.io_helper import IOHelper

print("=== 15 模块导入成功 (无 SIMULATION_MODE) ===")
print(f"N_TRAIN={N_TRAIN_SUBSET}, N_TEST={N_TEST_SUBSET}")
print(f"Backbone: {len(BACKBONE_MODELS)} models, Probe: {len(PROBE_MODELS)} models")
print("VLMClient 实例化:", VLMClient())

# 测试 M1 子集
train_q, test_q = load_dataset("scienceqa")
print(f"M1 子集: train={len(train_q)}, test={len(test_q)}")

# 测试 M14 (不再需要 simulate 参数)
calc = M14MetricsCalculator()
print("M14 已创建 (无 simulation_mode 参数)")
print("=== 全部通过 ===")
