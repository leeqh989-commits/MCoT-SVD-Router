"""
M13 实验执行器
组织 6 组主实验 (B0-B6) + 消融实验 (E-A0~E-A4)。

消融编号 (2026-09-19 定稿):
    E-A1  DemoScore β=0        (demo 检索去掉能力项)
    E-A2  DemoScore α=0        (demo 检索去掉语义项)
    E-A3  ModelScore 去掉能力项 (路由去掉 pᵀz)
    E-A4  去掉整个 SVD 机制     (路由的能力通道换成原始评分矩阵)

默认只运行 B0-B6 + E-A1/E-A2; E-A3/E-A4 可通过 run_experiments([...]) 显式调用。

输入 Phase1 产物和 Phase2 各模块实例，对每道测试题跑完整流程并收集结果。
所有路由和推理均走真实模块，无模拟逻辑。
"""

import hashlib
import json
import logging
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from src.utils import provider_stop
import hashlib
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.experiments.trace_sidecar import TraceSidecar

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 最后一道非空兜底: 基础设施彻底失败时也写入一个可判分的字符串,
# 避免 predictions.jsonl 出现空行; 该题仍会被判错并带 error_status。
UNAVAILABLE_ANSWER = "unable to determine"

from config import (
    DEMOSCORE_ALPHA,
    DEMOSCORE_BETA,
    DEMOSCORE_GAMMA,
    DEMOSCORE_DELTA,
    DEMOSCORE_KAPPA,
    DEMO_COMPATIBILITY_MODE,
    DEMO_RENDER_MODE,
    DEMO_TOP_K,
    DEMO_COORD_SOURCE,
    ROUTE_COORD_SOURCE,
    PHASE2_DIR,
    BACKBONE_MODELS,
    FIXED_BACKBONE,
    PROBE_MODELS,
    SVD_MAPPER_NEIGHBOR_K,
    TEST_PROFILE_CACHE,
    MODELSCORE_ETA,
    MODELSCORE_LAMBDA,
    MODELSCORE_MU,
)
from common.data_structures import Question, Demonstration, DemoRetriever, Profile
from online.m10_demo_retriever import retrieve_demos, normalize_compatibility_mode

logger = logging.getLogger(__name__)

# 尝试导入 tqdm，若不可用则使用简单迭代器
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# ------------------------------------------------------------------
# 实验配置：每组实验依赖的模块列表
# ------------------------------------------------------------------
def _stable_seed(text: str) -> int:
    """
    由字符串派生一个**跨进程、跨机器、跨运行稳定**的随机种子。

    为什么不能用内置 `hash()`: Python 对 `str` 的哈希受 PYTHONHASHSEED 影响,
    每个进程都不同 —— 那样 B1 就完全不可复现了。
    md5 只看内容, 所以同一个 qid 在任何环境下都得到同一个种子。
    """
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


EXPERIMENT_DEPENDENCIES: Dict[str, List[str]] = {
    "B0":   ["M12"],
    "B1":   ["M12"],
    "B2":   ["M10", "M12"],
    "B3":   ["M8", "M9", "M11", "M12"],
    "B4":   ["M8", "M9", "M10", "M12"],
    "B5":   ["M8", "M9", "M10", "M11", "M12"],
    # B6: 固定骨干 + **无 demo** (2026-09-18 加)。
    # 为什么加: 原有 6 组**全都给 demo**, 所以"给 demo 到底有没有用"从未被回答过。
    # 而 B1(随机 demo, 0.735) 几乎追平 B5(0.740), 说明检索这条线可能整体无效 ——
    # 需要一个"完全不给 demo"的锚点来定性。
    # 依赖只有 M12: 与 B0/B1/B2/B4 同骨干(固定 Qwen3-VL), 可直接对照。
    # 实现上无需改 Cantor 引擎 —— 三个 demo 格式化函数都用切片遍历, 空列表安全。
    "B6":   ["M12"],
    "E-A0": ["M8", "M9", "M10", "M11", "M12"],
    "E-A1": ["M8", "M9", "M10", "M11", "M12"],
    "E-A2": ["M8", "M9", "M10", "M11", "M12"],
    "E-A3": ["M8", "M9", "M10", "M11", "M12"],
    # E-A4 (能力项置换): 路由能力项换成"另一道题"的, 其余与 B5 完全一致。
    # 需要 M8→M9 才能算出被置换的那道题的能力画像, 故依赖与 B5 相同。
    "E-A4": ["M8", "M9", "M10", "M11", "M12"],
    # E-A7 (去整个 SVD): 路由不再消费 P/Z, 但仍需要 M9 算 z_route
    # (demo 检索与 expert_prior 沿用), 故依赖与 B5 相同。
    "E-A7": ["M8", "M9", "M10", "M11", "M12"],
    # Clean Cantor main protocol v1.  These aliases deliberately remain
    # separate from the historical B0--B6 labels so old result tables keep
    # their original meaning.
    "Base": ["M12"],
    "S": ["M10", "M12"],
    "R": ["M8", "M9", "M11", "M12"],
    "J": ["M8", "M9", "M10", "M11", "M12"],
    "A04_kappa0": ["M8", "M9", "M10", "M11", "M12"],
    # A01 capability representation -- exactly three arms (E0契约_A01_A02 §1).
    # The old A01_SVD_* names are retired: they computed U_k S_k V_k^T, which is
    # NOT the production operator P @ Z^T = U_k S_k^2 V_k^T, so they could not
    # serve as the "Full J" control.
    "A01_FullJ_fixedDemo": ["M8", "M9", "M10", "M11", "M12"],
    "A01_Raw_fixedDemo": ["M8", "M9", "M10", "M11", "M12"],
    "A01_NoCap_fixedDemo": ["M8", "M9", "M10", "M11", "M12"],
    "A01_FullJ_clean": ["M8", "M9", "M10", "M11", "M12"],
    "A01_Raw_clean": ["M8", "M9", "M10", "M11", "M12"],
    "A01_NoCap_clean": ["M8", "M9", "M10", "M11", "M12"],
    "A01_mean_demo_beta0": ["M8", "M9", "M10", "M11", "M12"],
    # A01 matched full-representation pair (2026-11-14).  The representation
    # module owns the arm operator; M9 is deliberately absent because the Raw
    # arm must not read or rebuild any SVD product.
    "A01_FullLR_matched": ["M8", "M10", "M11", "M12"],
    "A01_FullRaw_matched": ["M8", "M10", "M11", "M12"],
    "A02_no_sem": ["M8", "M9", "M10", "M11", "M12"],
    "A07_joint": ["M8", "M9", "M10", "M11", "M12"],
    "A07_coupled_k0": ["M8", "M9", "M10", "M11", "M12"],
    "A07_independent": ["M8", "M9", "M10", "M11", "M12"],
    # A10 deliberately omits M8: the treatment has no online probe at all.
    "A10_noprobe": ["M9", "M10", "M11", "M12"],
    # A10 decomposition control: switches the coordinate source but KEEPS the
    # probe, so it needs M8.  NOT AUTHORISED for a run yet (E0 only).
    "A10_coord_only": ["M8", "M9", "M10", "M11", "M12"],
    "J_prior": ["M8", "M9", "M10", "M11", "M12"],
}

# ------------------------------------------------------------------
# 实验组集合 (最简版配置)
# ------------------------------------------------------------------
MAIN_EXPERIMENTS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]
# 默认消融: E-A1 (DemoScore β=0) 与 E-A2 (DemoScore α=0)
ABLATION_EXPERIMENTS = ["E-A1", "E-A2"]
DEFAULT_EXPERIMENTS = MAIN_EXPERIMENTS + ABLATION_EXPERIMENTS
# 完整消融组 (编号 2026-09-19 定稿; 只列**已实现且默认可用**的)
#   E-A1 DemoScore β=0 | E-A2 DemoScore α=0 | E-A3 去路由能力项 | E-A4 能力项置换
# E-A7 (去整个 SVD) 的 handler 已实现, 但**不放进默认全量列表**:
#   · 它需要 phase1_products 提供 S_ans, 而单元测试用的 mock 产物没有这一项;
#   · 它的 demo 侧处置(补法 4b)尚未定稿。
#   要跑它请显式指定: run_experiments(["E-A7"]), 或 --groups E-A7。
# 尚未实现 (故不列入, 否则 run_experiments(ALL_EXPERIMENTS) 会 KeyError):
#   E-A5 Profile 置换 | E-A6 去专家先验
FULL_ABLATION_EXPERIMENTS = ["E-A0", "E-A1", "E-A2", "E-A3", "E-A4"]
ALL_EXPERIMENTS = MAIN_EXPERIMENTS + FULL_ABLATION_EXPERIMENTS
CLEAN_MAIN_EXPERIMENTS = ["Base", "R", "S", "J"]

# ------------------------------------------------------------------
# 消融: 路由的能力通道来源 (只影响**路由**, demo 检索与 expert_prior 不变)
#   "svd" (默认): ẑ* = Σ w_a·Z[a];  匹配分 = P @ ẑ*
#   "raw"       : 匹配分 = Σ w_a·S[:, a]   (不经过任何 SVD 产物)
#   "zero"      : 匹配分 ≡ 0              (能力项被去掉)
# 三个分支的近邻选择与权重完全一致 (共用 M9 的 _anchor_similarities/_topk_anchor_weights)。
#
# 编号 (2026-09-19 定稿):
#   E-A1 = DemoScore β=0 (demo 检索的能力项)
#   E-A2 = DemoScore α=0 (demo 检索的语义项)
#   E-A3 = ModelScore 去掉能力项 pᵀz
#   E-A4 = 去掉整个 SVD 机制, 路由直接用原始评分矩阵
# ------------------------------------------------------------------
CAPABILITY_SOURCE_BY_EXPERIMENT: Dict[str, str] = {
    "E-A3": "zero",     # 能力项 ≡ 0            (消融: 去掉能力信号)
    "E-A4": "permute",  # 能力项**置换**        (消融: 保留分布, 只打乱"哪道题配哪份能力画像")
    "E-A7": "raw",      # 能力通道换成原始评分矩阵 (消融: 去整个 SVD)
}

# 固定 demo 的"对/错"构成 (公平口径)
# 仓库分布 ≈ 44% 错误 / 56% 正确; 固定基线取"两错一对"这种偏保守的代表性组合,
# 避免像旧 B0 那样恰好取到 3 条全对的高质量示例。
FIXED_DEMO_N_CORRECT = 1   # 其中正确的条数, 其余为错误 demo (top_k=3 → 两错一对)


def _evenly_sample_indices(n: int, k: int):
    """从 0..n-1 中确定性取 k 个尽量均匀分布的索引。"""
    if n <= 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [n // 2]
    return sorted({int(round((n - 1) * i / (k - 1))) for i in range(k)})


def select_fixed_demos(demos: List[Demonstration], top_k: int) -> List[Demonstration]:
    """
    公平固定 demo 抽样 (模块级, 供 M13 与独立脚本共用):
    按 correctness 分层取 "FIXED_DEMO_N_CORRECT 条正确 + 其余条错误",
    每层内按均匀间隔取, 确定性、可复现。
    """
    if top_k >= len(demos):
        return demos

    eligible = [
        d for d in demos
        if d.metadata.get("eligible_for_retrieval", d.trace is not None)
    ]
    correct = [d for d in eligible if d.correctness]
    incorrect = [d for d in eligible if not d.correctness]

    n_correct = min(FIXED_DEMO_N_CORRECT, len(correct))
    n_incorrect = min(top_k - n_correct, len(incorrect))

    picked: List[Demonstration] = []
    for group, cnt in ((correct, n_correct), (incorrect, n_incorrect)):
        for i in _evenly_sample_indices(len(group), cnt):
            picked.append(group[i])
    return picked[:top_k]


class M13ExperimentRunner:
    """
    M13 实验执行器

    组织并运行所有实验组 (B0-B6 主实验 + E-A0~E-A4 消融),
    对每道测试题跑完整路由 + Cantor 推理流程，收集预测、日志和追踪。

    Parameters
    ----------
    phase1_products : Dict[str, Any]
        Phase1 产物字典，包含:
        - "svd_space": M6 SVD 空间
        - "demo_repository": M7 Demo 仓库 (DemoRetriever)
        - "anchor_profiles": M5 锚点 profiles
        - "model_capability_vectors": P 矩阵 (可选)
    test_questions : List[Question]
        测试题目列表。
    module_instances : Dict[str, Any]
        各模块实例字典, key 为模块名 ("M8", "M9", "M10", "M11", "M12")。
        若某模块为 None，依赖它的实验将被跳过。
    output_dir : Optional[str] = None
        结果输出目录，默认 PHASE2_DIR。
    enable_profile_cache : bool = True
        是否按题目缓存 M8 profile (最简版默认开启)。
        B3/B5/E-A1/E-A2 对同一道题构建的 profile 完全相同,
        缓存后每组实验之间不再重复调用 M8 (probe 模型 API)。
        注意: 若后续加入会"故意扰动 profile"的消融 (如 E-A3 随机锚点),
        需为该类实验关闭缓存或使用独立的缓存键。
    """

    def __init__(
        self,
        phase1_products: Dict[str, Any],
        test_questions: List[Question],
        module_instances: Dict[str, Any],
        output_dir: Optional[str] = None,
        enable_profile_cache: bool = True,
        profile_cache_path: Optional[str] = None,
        capability_perm_seed: int = 20260919,
        run_id: Optional[str] = None,
        model_configs: Optional[List[Dict[str, Any]]] = None,
        host_id: str = "Cantor",
        calibration_params: Optional[Dict[str, Any]] = None,
        strict_profile_cache: bool = False,
        runtime_cache_path: Optional[str] = None,
        question_workers: int = 1,
        semantic_cache_path: Optional[str] = None,
        enable_trace_sidecar: Optional[bool] = None,
        resume: bool = False,
    ):
        self.phase1_products = phase1_products
        self.test_questions = test_questions
        self.module_instances = module_instances
        self.output_dir = output_dir or PHASE2_DIR
        # ``None`` keeps legacy/unit-test runs from creating audit streams;
        # formal clean-protocol runs must pass an explicit run_id.
        self.run_id = run_id
        self.resume = bool(resume)
        if self.resume and not run_id:
            raise ValueError("resume requires an explicit run_id")
        self._sidecar_output_dir = (os.path.join(self.output_dir, "resume_sidecars", uuid.uuid4().hex)
                                    if self.resume else self.output_dir)
        self.host_id = host_id
        self.strict_profile_cache = strict_profile_cache
        self.runtime_cache_path = runtime_cache_path
        self.semantic_cache_path = semantic_cache_path
        self._semantic_cache: Dict[str, List[float]] = {}
        self._semantic_cache_lock = threading.RLock()
        # Trace sidecar: keep the per-question trace light while preserving ALL
        # per-candidate scores in a separate columnar file (storage contract,
        # 2026-10-05).  Enabled by default for runs that carry a run_id (audit
        # streams); unit tests without a run_id stay file-free.
        self.enable_trace_sidecar = (
            bool(enable_trace_sidecar) if enable_trace_sidecar is not None
            else run_id is not None
        )
        self._trace_sidecar: Optional[TraceSidecar] = None
        self._trace_sidecar_lock = threading.RLock()
        if semantic_cache_path and os.path.isfile(semantic_cache_path):
            try:
                with open(semantic_cache_path, encoding="utf-8") as stream:
                    payload = json.load(stream)
                if payload.get("cache_version") == "semantic_v1":
                    self._semantic_cache = payload.get("vectors", {})
            except (OSError, ValueError, TypeError):
                self._semantic_cache = {}
        if question_workers < 1:
            raise ValueError("question_workers must be positive")
        self.question_workers = int(question_workers)
        self._runtime_cache_lock = threading.RLock()
        self._runtime_cache: Dict[str, Dict[str, Any]] = {}
        if runtime_cache_path and os.path.isfile(runtime_cache_path):
            try:
                with open(runtime_cache_path, encoding="utf-8") as stream:
                    payload = json.load(stream)
                if payload.get("cache_version") == "cantor_runtime_v3":
                    self._runtime_cache = payload.get("records", {})
            except (OSError, ValueError, TypeError):
                logger.warning("[M13] runtime cache unreadable; starting empty: %s", runtime_cache_path)
        self.model_configs = list(model_configs) if model_configs is not None else list(BACKBONE_MODELS)
        self.calibration_params = dict(calibration_params or {})
        excluded = self.calibration_params.get("route_exclude_models", [])
        if not isinstance(excluded, list) or any(not isinstance(x, str) for x in excluded):
            raise ValueError("route_exclude_models must be a list of model names")
        known_models = {m["name"] for m in self.model_configs}
        if not set(excluded) < known_models:
            raise ValueError("route_exclude_models must be a proper subset of the model pool")
        self.route_exclude_models = frozenset(excluded)
        self.demo_min_quality = float(self.calibration_params.get("demo_min_quality", 0.0))
        if not 0.0 <= self.demo_min_quality <= 1.0:
            raise ValueError("demo_min_quality must be in [0, 1]")
        demo_score = self.calibration_params.get("demo_score", {})
        model_score = self.calibration_params.get("model_score", {})
        self.demo_top_k = int(self.calibration_params.get("demo_k", DEMO_TOP_K))
        self.neighbor_k = int(self.calibration_params.get("neighbor_k", SVD_MAPPER_NEIGHBOR_K))
        self.demo_weights = {
            "alpha": float(demo_score.get("alpha", DEMOSCORE_ALPHA)),
            "beta": float(demo_score.get("beta", DEMOSCORE_BETA)),
            "gamma": float(demo_score.get("gamma", DEMOSCORE_GAMMA)),
            "delta": float(demo_score.get("delta", DEMOSCORE_DELTA)),
            "kappa": float(demo_score.get("kappa", DEMOSCORE_KAPPA)),
        }
        self.model_weights = {
            "eta": float(model_score.get("eta", MODELSCORE_ETA)),
            "lambda_": float(model_score.get("lambda", MODELSCORE_LAMBDA)),
            "mu": float(model_score.get("mu", MODELSCORE_MU)),
        }
        self.fixed_backbone = (
            FIXED_BACKBONE if any(m.get("name") == FIXED_BACKBONE for m in self.model_configs)
            else self.model_configs[0].get("name", FIXED_BACKBONE)
        )
        if self.calibration_params.get("fixed_backbone"):
            fixed = self.calibration_params["fixed_backbone"]
            if fixed not in {m["name"] for m in self.model_configs}:
                raise ValueError(f"calibrated fixed_backbone not in model pool: {fixed}")
            self.fixed_backbone = fixed
        self.enable_profile_cache = enable_profile_cache

        # 解包 Phase1 产物
        self.svd_space = phase1_products.get("svd_space", {})
        self.demo_repository = phase1_products.get("demo_repository", DemoRetriever())
        # A01 matched representation pair: arm-specific performance view.  None
        # for every other group, so those handlers keep using the shared repo.
        self.a01_full_representation = phase1_products.get("a01_full_representation")
        self.a01_full_demo_repository = phase1_products.get(
            "a01_full_demo_repository")
        # Sidecar sends demo static facts to this repo when a handler retrieves
        # from an arm-specific copy (otherwise the legacy affinity table leaks).
        self._sidecar_demo_repository: Optional[DemoRetriever] = None
        self.anchor_profiles = phase1_products.get("anchor_profiles", {})
        # The production SVD route uses U_k with z_hat represented as V_k Sigma_k.
        # Keep the legacy P factor available in the Phase-1 products for demo
        # affinity and historical analyses; do not use P=U Sigma in M11.
        self.model_capability_vectors = phase1_products.get(
            "route_model_capability_vectors",
            phase1_products.get("model_capability_vectors"),
        )
        self.model_bias = phase1_products.get("model_bias")
        self.anchor_svd_coords = phase1_products.get("Z")  # (K, k) 用于 M9 映射
        # 原始评分矩阵 S_ans (L, K): 消融 1「去 SVD 能力空间」用;
        # 列序必须与 anchor_profiles 一一对应 (S_ans 的列就是锚点)。
        self.anchor_score_matrix = phase1_products.get("S_ans")
        if (self.model_bias is None and self.model_capability_vectors is not None
                and phase1_products.get("route_score_mode") != "legacy"):
            if self.anchor_score_matrix is not None:
                self.model_bias = np.asarray(
                    self.anchor_score_matrix, dtype=np.float64
                ).mean(axis=1)
            else:
                self.model_bias = np.zeros(
                    self.model_capability_vectors.shape[0], dtype=np.float64
                )
        elif self.model_bias is not None:
            self.model_bias = np.asarray(self.model_bias, dtype=np.float64).reshape(-1)
        if (self.model_bias is not None and self.model_capability_vectors is not None
                and self.model_bias.shape[0] != self.model_capability_vectors.shape[0]):
            raise ValueError("model_bias must have one entry per candidate model")
        self.anchor_embeddings = phase1_products.get("anchor_embeddings")  # (K, 768)

        # probe 面板模型名: 传给 M11 用于按名字对齐置信度。
        # 扩容候选池后 PROBE_MODELS 仍保持 3 个, 位置对齐会写错行, 故必须按名字。
        self.probe_model_names = [m["name"] for m in PROBE_MODELS]

        # ---- 消融 E-A4「能力项置换」用的固定置换 (见 _capability_perm_mapping) ----
        self.capability_perm_seed = int(capability_perm_seed)
        self._cap_perm_map: Optional[Dict[str, str]] = None
        self._qid_to_question: Optional[Dict[str, Question]] = None

        # M2 编码器实例 (延迟加载, 所有实验共用)
        self._encoder = None

        # M8 profile 缓存: qid -> profile (跨实验组共享, 同题只调一次 probe API)
        self._profile_cache: Dict[str, Dict[str, Any]] = {}
        # 磁盘共享缓存 (预建, 跨进程一致); None 表示"尚未加载"
        # 默认指向 config.TEST_PROFILE_CACHE:
        #   scripts/build_test_profile_cache.py 的产物, B3/B4/B5 并行时
        #   三个进程读同一份, 消除 probe 跨进程抖动 (v2 方案 P4)。
        self.profile_cache_path = (
            profile_cache_path if profile_cache_path is not None
            else TEST_PROFILE_CACHE
        )
        self._disk_profile_cache: Optional[Dict[str, Any]] = None

        os.makedirs(self.output_dir, exist_ok=True)

        # 记录跳过的实验
        self.skipped_experiments: List[str] = []

    def _write_jsonl(self, path: str, record: Dict[str, Any]) -> None:
        """Append one JSON record so an interrupted run remains recoverable."""
        with open(path, "a", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False)
            stream.write("\n")
            stream.flush()

    # ------------------------------------------------------------------
    # 模块可用性检查
    # ------------------------------------------------------------------

    def _module_available(self, module_name: str) -> bool:
        """检查模块是否可用。"""
        return (
            module_name in self.module_instances
            and self.module_instances[module_name] is not None
        )

    def _check_dependencies(self, experiment_label: str) -> bool:
        """
        检查实验所需的模块是否全部可用。

        Returns True 表示可以运行，False 表示需跳过。
        """
        deps = EXPERIMENT_DEPENDENCIES.get(experiment_label, [])
        missing = [m for m in deps if not self._module_available(m)]
        if missing:
            logger.warning(
                f"[M13] 跳过实验 {experiment_label}: "
                f"缺少模块 {missing} (未提供或为 None)"
            )
            self.skipped_experiments.append(experiment_label)
            return False
        return True

    # ------------------------------------------------------------------
    # 公开入口
    # ------------------------------------------------------------------

    def run_all(self, exp_names: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """
        运行实验并返回完整结果。

        最简版默认运行 DEFAULT_EXPERIMENTS:
            B0-B5 (6 组主实验) + E-A1/E-A2 (前两个消融)

        Parameters
        ----------
        exp_names : Optional[List[str]]
            指定要运行的实验组标签; 为 None 时使用默认 8 组。

        Returns
        -------
        results : Dict[str, Dict]
            每组实验的指标和日志。
        """
        if exp_names is None:
            exp_names = DEFAULT_EXPERIMENTS
        return self.run_experiments(exp_names)

    def run_experiments(
        self,
        exp_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        运行指定的实验组。

        Parameters
        ----------
        exp_names : Optional[List[str]]
            要运行的实验标签列表。
            最简版默认运行 B0-B5 + E-A1/E-A2;
            传入完整列表 (如 ALL_EXPERIMENTS) 可补跑其余消融。

        Returns
        -------
        results : Dict[str, Dict]
        """
        if exp_names is None:
            exp_names = DEFAULT_EXPERIMENTS

        results: Dict[str, Dict[str, Any]] = {}

        try:
            for label in tqdm(exp_names, desc="Experiments", unit="exp"):
                provider_stop.check()
                if not self._check_dependencies(label):
                    continue
                results[label] = self._run_experiment(label)
                # Completed groups survive a later group's interruption.
                self._save_results(results)
        finally:
            self._flush_trace_sidecar()
        if self.skipped_experiments:
            logger.warning("[M13] skipped experiments: %s", self.skipped_experiments)
        self._save_results(results)
        return results

    def run_main_only(self) -> Dict[str, Dict[str, Any]]:
        """仅运行主实验 B0-B5。"""
        return self.run_experiments(MAIN_EXPERIMENTS)

    def run_ablation_only(self) -> Dict[str, Dict[str, Any]]:
        """仅运行默认消融实验 E-A1/E-A2 (最简版)。"""
        return self.run_experiments(ABLATION_EXPERIMENTS)

    # ------------------------------------------------------------------
    # 单实验运行
    # ------------------------------------------------------------------

    def _run_experiment(self, experiment_label: str) -> Dict[str, Any]:
        """
        运行单组实验。

        Parameters
        ----------
        experiment_label : str
            实验组标签 (B0-B5, E-A0~E-A6)。

        Returns
        -------
        result : Dict
            {"predictions", "ground_truths", "routing_logs", "cantor_traces"}
        """
        predictions: List[str] = []
        ground_truths: List[str] = []
        routing_logs: List[Dict[str, Any]] = []
        cantor_traces: List[Dict[str, Any]] = []
        correct_count = 0

        questions = list(self.test_questions)
        q_results = [None] * len(questions)
        pending_indices = []
        for qi, question in enumerate(questions):
            saved = self._load_question_checkpoint(experiment_label, question)
            if saved is None:
                pending_indices.append(qi)
            else:
                q_results[qi] = saved

        def accept(qi, result):
            self._save_question_checkpoint(experiment_label, questions[qi], result)
            q_results[qi] = result
            self._append_question_stream(experiment_label, questions[qi], qi, result)

        if self.question_workers == 1:
            for qi in tqdm(pending_indices, desc=f"  {experiment_label}", unit="q", leave=False):
                accept(qi, self._execute_question(experiment_label, questions[qi], qi))
        elif pending_indices:
            # Preserve existing encoder/profile warmup, but never queue all 200.
            if self.host_id != "DirectQA":
                encoder = self._get_encoder()
                if questions:
                    encoder.encode([questions[0]])
            if self.profile_cache_path:
                self._get_disk_profile_cache()
            pool = ThreadPoolExecutor(max_workers=self.question_workers, thread_name_prefix="m13-q")
            outstanding = {}
            todo = iter(pending_indices)
            failure = None

            def fill_slots():
                while len(outstanding) < self.question_workers:
                    provider_stop.check()
                    qi = next(todo, None)
                    if qi is None:
                        break
                    future = pool.submit(self._execute_question, experiment_label, questions[qi], qi)
                    outstanding[future] = qi

            try:
                try:
                    fill_slots()
                except Exception as exc:
                    failure = exc
                while outstanding:
                    finished, _ = wait(outstanding, return_when=FIRST_COMPLETED)
                    for future in finished:
                        qi = outstanding.pop(future)
                        try:
                            accept(qi, future.result())
                        except Exception as exc:
                            if failure is None:
                                failure = exc
                    if failure is None:
                        try:
                            fill_slots()
                        except Exception as exc:
                            failure = exc
                    # On stop, drain already running successes; never enqueue more.
                if failure is not None:
                    raise failure
            finally:
                pool.shutdown(wait=True, cancel_futures=True)

        self._rewrite_question_streams(experiment_label, questions, q_results)
        for qi, question in enumerate(questions):
            q_result = q_results[qi]
            predictions.append(q_result["prediction"])
            ground_truths.append(q_result["ground_truth"])
            routing_logs.append(q_result["routing_log"])
            cantor_traces.append(q_result["cantor_trace"])

            # 中间准确率统计
            if self._is_correct(
                q_result["prediction"], q_result["ground_truth"], question
            ):
                correct_count += 1

            if (qi + 1) % max(1, len(self.test_questions) // 4) == 0:
                acc = correct_count / (qi + 1)
                logger.info(f"  [{experiment_label}] 进度 {qi+1}/{len(self.test_questions)}, 中间准确率: {acc:.4f}")

        # 最终准确率
        final_acc = correct_count / len(self.test_questions) if self.test_questions else 0.0
        logger.info(f"  [{experiment_label}] 最终准确率: {final_acc:.4f} ({correct_count}/{len(self.test_questions)})")

        return {
            "predictions": predictions,
            "ground_truths": ground_truths,
            "routing_logs": routing_logs,
            "cantor_traces": cantor_traces,
            "accuracy": final_acc,
        }

    def _checkpoint_path(self, label, question):
        if not self.run_id:
            return None
        # 16 hex chars: keeps the final/tmp path under the Windows MAX_PATH limit
        # for deep out-dir/run-id/label combinations; collision risk is negligible.
        key = hashlib.sha256(question.qid.encode("utf-8")).hexdigest()[:16]
        return os.path.join(self.output_dir, "checkpoints", self.run_id, label, key + ".json")

    def _question_signature(self, question):
        payload = {"question": question.to_dict(), "host": self.host_id,
                   "parameters": self.calibration_params, "models": self.model_configs}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                        default=str).encode("utf-8")).hexdigest()

    def _load_question_checkpoint(self, label, question):
        path = self._checkpoint_path(label, question)
        if not path or not os.path.isfile(path):
            return None
        if not self.resume:
            raise FileExistsError("Question checkpoint exists; use --resume: " + path)
        with open(path, encoding="utf-8") as stream:
            row = json.load(stream)
        if row.get("signature") != self._question_signature(question):
            raise ValueError("Resume question/configuration changed: " + question.qid)
        # Completion depends on transport status, never on correctness.
        return row["result"] if row.get("status") == "complete" else None

    def _save_question_checkpoint(self, label, question, result=None):
        path = self._checkpoint_path(label, question)
        if not path:
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"qid": question.qid, "group": label,
               "signature": self._question_signature(question),
               "status": "complete" if result is not None else "incomplete_provider_stop"}
        if result is not None:
            row["result"] = result
        tmp = path + "." + uuid.uuid4().hex[:8] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(row, stream, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)

    def _execute_question(self, label, question, qi):
        with provider_stop.request_context(run_id=self.run_id, group=label, qid=question.qid, role="host"):
            try:
                provider_stop.check()
                return self._run_single_question(label, question, qi)
            except provider_stop.ProviderStopped:
                self._save_question_checkpoint(label, question)
                raise

    def _question_records(self, label, question, qi, result):
        base = {"run_id": self.run_id, "group": label, "qid": question.qid, "question_index": qi}
        return {
            "predictions.jsonl": {**base, "prediction": result["prediction"], "ground_truth": result["ground_truth"]},
            "routing_logs.jsonl": {**base, **result["routing_log"]},
            "cantor_traces.jsonl": {**base, **result["cantor_trace"]},
        }

    def _append_question_stream(self, label, question, qi, result):
        if not self.run_id:
            return
        directory = os.path.join(self.output_dir, "stream", self.run_id, label)
        os.makedirs(directory, exist_ok=True)
        for name, row in self._question_records(label, question, qi, result).items():
            self._write_jsonl(os.path.join(directory, name), row)

    def _rewrite_question_streams(self, label, questions, results):
        if not self.run_id:
            return
        directory = os.path.join(self.output_dir, "stream", self.run_id, label)
        os.makedirs(directory, exist_ok=True)
        records = [self._question_records(label, q, qi, results[qi]) for qi, q in enumerate(questions)]
        for name in ("predictions.jsonl", "routing_logs.jsonl", "cantor_traces.jsonl"):
            path = os.path.join(directory, name)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as stream:
                for row in records:
                    stream.write(json.dumps(row[name], ensure_ascii=False) + "\n")
            os.replace(tmp, path)

    def _run_single_question(
        self,
        experiment_label: str,
        question: Question,
        question_index: int,
    ) -> Dict[str, Any]:
        """
        对单道题运行指定实验组的流程。

        Returns
        -------
        result : Dict
            {"prediction", "ground_truth", "routing_log", "cantor_trace"}
        """
        m12 = self.module_instances.get("M12")

        route_started = time.perf_counter()
        backbone, demos, expert_prior, routing_log = self._route_for_experiment(
            experiment_label, question, question_index
        )

        # Direct QA and CoT baselines are zero-shot. R changes only the model;
        # S/J introduce host-specific in-context examples and are reported as
        # context-enhanced conditions.
        if self.host_id != "Cantor" and experiment_label in {"Base", "R"}:
            demos = []
        routing_log["host"] = self.host_id
        routing_log["routing_wall_seconds"] = time.perf_counter() - route_started
        profile = routing_log.get("profile") or {}
        routing_log["probe_cost_units"] = profile.get("probe_cost_units")
        routing_log["probe_tokens"] = (
            sum(profile["probe_tokens_by_model"])
            if "probe_tokens_by_model" in profile else None
        )
        routing_log["probe_latency"] = (
            sum(profile["probe_latency_by_model"])
            if "probe_latency_by_model" in profile else None
        )
        routing_log["probe_error_count"] = (
            sum(bool(v) for v in profile["probe_error_by_model"])
            if "probe_error_by_model" in profile else None
        )

        cache_key = self._runtime_cache_key(
            question=question,
            backbone=backbone,
            demos=demos,
            expert_prior=expert_prior,
        )
        cached = self._runtime_cache.get(cache_key)
        if cached is not None:
            routing_log["runtime_cache_hit"] = True
            routing_log["runtime_cache_key"] = cache_key
            routing_log["backbone"] = backbone
            routing_log["num_demos"] = len(demos)
            routing_log["selected_demo_count"] = len(demos)
            routing_log["infeasible_demos"] = False
            routing_log.setdefault(
                "demo_compatibility_mode",
                normalize_compatibility_mode(DEMO_COMPATIBILITY_MODE),
            )
            if self.host_id == "DirectQA":
                routing_log["demo_render_mode"] = str(
                    self.calibration_params.get("demo_render_mode", DEMO_RENDER_MODE))
            routing_log["expert_prior"] = expert_prior is not None
            routing_log["demo_ids"] = [d.drid for d in demos]
            cached_prediction = cached["prediction"]
            cached_trace = cached["cantor_trace"]
            if not str(cached_prediction or "").strip():
                cached_prediction = UNAVAILABLE_ANSWER
                if isinstance(cached_trace, dict):
                    cached_trace["final_answer"] = cached_prediction
                    cached_trace["answer_source"] = "unavailable"
                    cached_trace["empty_fallback"] = True
            return {
                "prediction": cached_prediction,
                "ground_truth": question.answer,
                "routing_log": routing_log,
                "cantor_trace": cached_trace,
            }
        routing_log["runtime_cache_hit"] = False
        routing_log["runtime_cache_key"] = cache_key

        # 调用 M12 Cantor 适配器
        # [取证] 异常时打印题号/实验组再抛出, 便于定位是哪道题导致整轮失败
        provider_retries = 0
        while True:
            try:
                prediction, cantor_trace = m12.run(
                    question=question,
                    selected_backbone=backbone,
                    selected_demos=demos,
                    expert_prior=expert_prior,
                )
                break
            except Exception as e:
                provider_stop.raise_if_stopped(e)
                logger.warning(
                    "[M13] 题目推理失败 (experiment=%s, qid=%s, question_index=%d): %s",
                    experiment_label,
                    question.qid,
                    question_index,
                    e,
                )
                # Provider failures belong in operational accuracy's denominator.
                # Schema, prompt, and local-data defects instead invalidate the run.
                if not (isinstance(e, (TimeoutError, ConnectionError)) or
                        str(e).startswith("[VLMClient]")):
                    raise
                # One question-level retry for transient provider failures.
                # The client already retried the call itself; a short pause
                # here gives a flaky endpoint a second chance at the question.
                if provider_retries < 1:
                    provider_retries += 1
                    logger.warning(
                        "[M13] provider 错误, 3s 后整题重试 "
                        "(qid=%s, retry %d/1)",
                        question.qid, provider_retries,
                    )
                    time.sleep(3.0)
                    continue
                prediction = UNAVAILABLE_ANSWER
                cantor_trace = {
                    "qid": question.qid,
                    "host": self.host_id,
                    "backbone": backbone,
                    "selected_demo_ids": [d.drid for d in demos],
                    "final_answer": UNAVAILABLE_ANSWER,
                    "answer_source": "unavailable",
                    "empty_fallback": True,
                    "provider_retry_count": provider_retries,
                    "parse_status": "failure",
                    "error_status": "provider_error",
                    "error": repr(e),
                    "stage_calls": {"host": 1},
                    "stage_errors": {"host": 1},
                    "total_tokens": 0,
                    "total_cost": 0.0,
                    "total_latency": 0.0,
                }
                break

        if provider_retries and isinstance(cantor_trace, dict):
            cantor_trace["provider_retry_count"] = provider_retries

        # Never let a successful-looking call path emit an empty prediction.
        if not str(prediction or "").strip():
            prediction = UNAVAILABLE_ANSWER
            if isinstance(cantor_trace, dict):
                cantor_trace["final_answer"] = prediction
                cantor_trace["answer_source"] = "unavailable"
                cantor_trace["empty_fallback"] = True

        routing_log["backbone"] = backbone
        routing_log["num_demos"] = len(demos)
        routing_log["selected_demo_count"] = len(demos)
        expects_demos = self.host_id == "Cantor" or experiment_label in {"S", "J", "J_prior"}
        routing_log["infeasible_demos"] = expects_demos and len(demos) < self.demo_top_k
        routing_log.setdefault(
            "demo_compatibility_mode",
            normalize_compatibility_mode(DEMO_COMPATIBILITY_MODE),
        )
        if self.host_id == "DirectQA":
            routing_log["demo_render_mode"] = str(
                self.calibration_params.get("demo_render_mode", DEMO_RENDER_MODE))
        routing_log["expert_prior"] = expert_prior is not None
        # 记录本题实际使用的 demo id (可回查 outputs/phase1/demo_cantor_traces.json 的完整内容)
        routing_log["demo_ids"] = [d.drid for d in demos]

        if self.runtime_cache_path:
            with self._runtime_cache_lock:
                self._runtime_cache[cache_key] = {
                    "prediction": prediction,
                    "cantor_trace": cantor_trace,
                }
            self._write_runtime_cache()

        return {
            "prediction": prediction,
            "ground_truth": question.answer,
            "routing_log": routing_log,
            "cantor_trace": cantor_trace,
        }

    def _runtime_cache_key(
        self,
        question: Question,
        backbone: str,
        demos: List[Demonstration],
        expert_prior: Optional[Dict],
    ) -> str:
        payload = {
            "version": "cantor_runtime_v3",
            "host": self.host_id,
            "qid": question.qid,
            "backbone": backbone,
            "demo_ids": [d.drid for d in demos],
            "expert_prior": expert_prior,
            "execution": {
                "host_max_tokens": self.calibration_params.get("host_max_tokens", 2048),
                "sc_paths": self.calibration_params.get("sc_paths", 3),
                "sc_temperature": self.calibration_params.get("sc_temperature", 0.7),
            },
        }
        if self.host_id == "DirectQA":
            # Rendering changes the prompt even when demo IDs and backbone are
            # identical; include it so a cache entry from the legacy layout can
            # never be reused for the de-labelled layout.
            payload.setdefault("prompt_features", {})["demo_render_mode"] = str(
                self.calibration_params.get("demo_render_mode", DEMO_RENDER_MODE))
        if (demos and self.host_id != "Cantor"
                and self.calibration_params.get("demo_answer_guard")):
            # The optional prompt text changes Host output even when the
            # backbone and selected demo IDs stay the same.  Preserve the
            # historical key for all runs that leave this switch unset.
            payload.setdefault("prompt_features", {})[
                "demo_answer_guard"] = True
        if (self.host_id != "Cantor"
                and self.calibration_params.get("terminal_answer_parse")):
            # Parsing changes the stored prediction for every arm. Version
            # it for Base/R too so no stale empty predictions are reused.
            payload["answer_parser"] = "terminal_option_v1"
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _write_runtime_cache(self) -> None:
        if not self.runtime_cache_path:
            return
        with self._runtime_cache_lock:
            path = os.path.abspath(self.runtime_cache_path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + f".{threading.get_ident()}.tmp"
            payload = {
                "cache_version": "cantor_runtime_v3",
                "records": dict(self._runtime_cache),
            }
            with open(tmp, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False)
                stream.write("\n")
            # Windows can briefly hold the destination open while another
            # thread/provider process scans the freshly written cache.  Keep
            # the payload and retry only that transient file replacement.
            for attempt in range(5):
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))

    # ------------------------------------------------------------------
    # 快速准确性判断 (用于中间输出)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_correct(prediction: str, ground_truth: str, question: Question) -> bool:
        """快速判断预测是否正确 (仅用于中间输出的粗估)。"""
        if not prediction or not ground_truth:
            return False
        pred_clean = prediction.strip()
        gt_clean = ground_truth.strip()

        if question.question_type == "multi_choice":
            # 字母匹配
            if len(pred_clean) == 1 and pred_clean.isalpha():
                return pred_clean.upper() == gt_clean.upper()
            import re
            match = re.search(r'[\(\[\{]?\s*([A-Ea-e])\s*[\)\]\}]?\.?', pred_clean)
            if match:
                return match.group(1).upper() == gt_clean.upper()
        return gt_clean.lower() in pred_clean.lower()

    # ------------------------------------------------------------------
    # 实验路由逻辑
    # ------------------------------------------------------------------

    def _route_for_experiment(
        self,
        experiment_label: str,
        question: Question,
        question_index: int,
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """
        根据实验标签选择 backbone, demos 和 expert_prior。

        Returns
        -------
        backbone : str
        demos : List[Demonstration]
        expert_prior : Optional[Dict]
        routing_log : Dict
        """
        routing_log: Dict[str, Any] = {
            "experiment": experiment_label,
            "question_index": question_index,
            "qid": question.qid,
        }

        dispatch = {
            "B0": self._route_b0,
            "B1": self._route_b1,
            "B2": self._route_b2,
            "B3": self._route_b3,
            "B4": self._route_b4,
            "B5": self._route_b5,
            "B6": self._route_b6,
            "E-A0": self._route_b5,
            "E-A1": self._route_ea1,
            "E-A2": self._route_ea2,
            "E-A3": self._route_ea3,
            "E-A4": self._route_ea4,
            "E-A7": self._route_ea7,
            "Base": self._route_b0,
            "S": self._route_b2,
            "R": self._route_b3,
            "J": self._route_j,
            "A04_kappa0": self._route_a04_kappa0,
            "A01_FullJ_clean": self._route_a01_fullj_clean,
            "A01_Raw_clean": self._route_a01_raw_clean,
            "A01_NoCap_clean": self._route_a01_nocap_clean,
            "A01_FullJ_fixedDemo": self._route_a01_fullj_fixed,
            "A01_Raw_fixedDemo": self._route_a01_raw_fixed,
            "A01_NoCap_fixedDemo": self._route_a01_nocap_fixed,
            "A01_mean_demo_beta0": self._route_a01_mean_demo_beta0,
            "A01_FullLR_matched": lambda q, i, log: self._route_a01_full_matched(
                q, i, log, "LR"),
            "A01_FullRaw_matched": lambda q, i, log: self._route_a01_full_matched(
                q, i, log, "Raw"),
            "A02_no_sem": self._route_a02_no_sem,
            "A07_joint": self._route_a07_joint,
            "A07_coupled_k0": self._route_a07_coupled_k0,
            "A07_independent": self._route_a07_independent,
            "A10_noprobe": self._route_a10_noprobe,
            "A10_coord_only": self._route_a10_coord_only,
            "J_prior": self._route_j_prior,
        }

        handler = dispatch.get(experiment_label, self._route_b0)
        return handler(question, question_index, routing_log)

    # --- 主实验路由方法 ---

    def _route_b0(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """B0: 固定 backbone (config.FIXED_BACKBONE) + 固定 demo (两错一对公平口径)。"""
        backbone = self.fixed_backbone
        demos = self._get_fixed_demos(self.demo_top_k)
        routing_log["method"] = "fixed_backbone_fixed_demos"
        return backbone, demos, None, routing_log

    def _route_b1(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """B1: 固定 backbone (config.FIXED_BACKBONE) + **每题独立**随机 demo。

        2026-09-19 修正 (原实现有设计缺陷)
        ----------------------------------
        旧实现: `seed = EXPERIMENT_SEEDS[question_index % len(EXPERIMENT_SEEDS)]`
        只有 5 个种子循环使用, 于是 200 题里**只出现 5 种 demo 组合**, 每种恰好
        40 题; 而且每种组合只作用于一个固定的题号余数类 (mod 5)。

        实测后果 (2026-09-19):
          * 5 种组合的正确数分布 = {1条: 3组, 2条: 2组} —— 真随机抽 3 条本该
            出现 0 条(约17题)与 3 条(约35题), 一个都没有;
          * 这 5 个余数类**本身**就有 ~15pp 的准确率差异 —— 用完全无 demo 的
            B6 组可证 (B6 的 5 个余数类: 0.775/0.675/0.625/0.625/0.675)。
        也就是说 B1 的"随机 demo"退化成"5 个任意固定组合", 有效样本数 n=5,
        其准确率 0.735 是抽签 + 题目位置结构的产物, **不能当随机基线用**。

        现改为由 qid 派生种子 -> 每题独立抽取, 200 题的均值才收敛到超几何期望
        (仓库 55.9% 正确, 随机抽 3 条的期望正确数 = 1.676)。
        """
        backbone = self.fixed_backbone
        seed = _stable_seed(question.qid)
        rng = random.Random(seed)
        pool = list(self.demo_repository.demos)
        demos = rng.sample(pool, min(DEMO_TOP_K, len(pool)))
        routing_log["method"] = "fixed_backbone_random_demos"
        routing_log["seed"] = seed
        routing_log["seed_source"] = "qid"
        return backbone, demos, None, routing_log

    def _route_b2(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """B2/S: 固定 backbone + 与 J 完全相同的联合 demo 检索。

        与 J 的唯一差别是不做模型路由 (骨干固定为 config.FIXED_BACKBONE)。
        demo 检索沿用 J 的权重 (α/β/γ/δ/κ)、能力坐标来源 (profile→M9)
        与兼容模式 (joint_proxy: P[选中骨干]·z_demo)。
        """
        backbone = self.fixed_backbone
        m9 = self.module_instances.get("M9")

        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=None, m9=m9)

        _, demos = self._retrieve_and_record_demos(
            question, "S", backbone, sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=self.demo_weights["alpha"],
            beta=self.demo_weights["beta"],
            gamma=self.demo_weights["gamma"],
            delta=self.demo_weights["delta"],
            kappa=self.demo_weights["kappa"],
            selected_backbone=backbone,
            compatibility_mode="joint_proxy",
        )

        routing_log["method"] = "fixed_backbone_joint_demo_score"
        routing_log["weights"] = dict(self.demo_weights)
        routing_log["demo_coord_source"] = DEMO_COORD_SOURCE
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        routing_log["demo_compatibility_source"] = "construction_model_affinity"
        routing_log["demo_compatibility_weight"] = self.demo_weights["kappa"]
        return backbone, demos, None, routing_log

    def _route_b3(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """B3: M8→M9→M11 路由, 固定 demo。"""
        m9 = self.module_instances.get("M9")
        m11 = self.module_instances.get("M11")

        profile = self._get_profile(question)
        z_route = m9(profile, self.anchor_profiles, self.anchor_svd_coords,
                     neighbor_k=self.neighbor_k)
        result = m11(z_route, profile, self.model_capability_vectors, self.model_configs,
                     probe_model_names=self.probe_model_names,
                     model_bias=self.model_bias, **self.model_weights)
        backbone = self._select_available_backbone(result, routing_log)
        model_info = result["routing_scores"]

        routing_log["profile"] = profile
        routing_log["z_route"] = z_route.tolist() if hasattr(z_route, "tolist") else z_route
        routing_log["model_info"] = model_info
        routing_log["router_used"] = True

        demos = self._get_fixed_demos(self.demo_top_k)
        routing_log["method"] = "model_routing_fixed_demos"
        return backbone, demos, None, routing_log

    def _select_available_backbone(self, result: Dict[str, Any],
                                   routing_log: Dict[str, Any]) -> str:
        """Select the best permitted model using the unchanged M11 scores."""
        selected = result["selected_backbone"]
        if not self.route_exclude_models:
            return selected
        allowed = {name: float(score)
                   for name, score in result["routing_scores"].items()
                   if name not in self.route_exclude_models}
        if not allowed:
            raise ValueError("route_exclude_models removed every model")
        resolved = max(allowed, key=allowed.__getitem__)
        routing_log["route_original_backbone"] = selected
        routing_log["route_exclude_models"] = sorted(self.route_exclude_models)
        routing_log["route_exclusion_applied"] = selected != resolved
        return resolved

    def _route_b6(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """
        B6: 固定 backbone (config.FIXED_BACKBONE) + **完全不给 demo** (零样本)。

        加这一组是为了回答一个此前没被回答过的问题: **给 demo 到底有没有用？**
        原有 6 组全都给 demo(固定/随机/语义/联合), 只能比较"哪种 demo 更好",
        无法比较"有没有 demo"。而实测 B1(随机 demo)=0.735 几乎追平 B5(联合检索)
        =0.740, 说明检索这条线可能整体不产生增益 —— 需要一个零样本锚点来定性。

        与 B0/B1/B2/B4 同骨干(FIXED_BACKBONE), 所以可直接对照:
            B6 vs B0  无 demo vs 固定 demo(两错一对)
            B6 vs B1  无 demo vs 随机 demo
            B6 vs B2  无 demo vs 纯语义检索
            B6 vs B4  无 demo vs 联合检索(α 语义 + β 能力)

        实现说明: 传空 demos 即可, **不需要改 Cantor 引擎** ——
        `_format_decision_demos` / `_format_synthesis_demos` / `_find_expert_example`
        都是切片遍历, 空列表安全返回空串; prompt 里是
        `user_prompt += f"\\n\\n{demo_examples}"`, 空串只多一个空行, 即零样本。
        """
        backbone = self.fixed_backbone
        demos: List[Demonstration] = []

        routing_log["method"] = "fixed_backbone_no_demos"
        routing_log["num_demos"] = 0
        return backbone, demos, None, routing_log

    def _route_b4(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """B4: 固定 backbone (config.FIXED_BACKBONE), demo 联合检索 (α 语义 + β 能力)。

        查询侧坐标由 _demo_query_coord 提供; 默认走 M8 profile → M9(top-k),
        与模型路由同源 (见 config.DEMO_COORD_SOURCE)。
        """
        backbone = self.fixed_backbone
        m9 = self.module_instances.get("M9")

        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=None, m9=m9)

        _, demos = self._retrieve_demos(
            sem_star, z_demo, self.demo_repository,
            top_k=DEMO_TOP_K,
            alpha=DEMOSCORE_ALPHA, beta=DEMOSCORE_BETA,
            gamma=DEMOSCORE_GAMMA, delta=DEMOSCORE_DELTA,
            selected_backbone=backbone,
        )

        routing_log["method"] = "fixed_backbone_joint_retrieval"
        return backbone, demos, None, routing_log

    def _capability_perm_mapping(self) -> Dict[str, str]:
        """
        消融 E-A4「能力项置换」的固定映射: qid -> **另一道题**的 qid。

        为什么需要它
        ------------
        E-A3 把能力项置零, 但置零同时把路由**塌成了一个模型** (实测 Qwen3-VL 196/200)。
        于是"能力项有用"这个结论会被质疑成"你只是把路由弄坏了、退化成固定骨干"。

        本消融保留能力项的**全部取值** (分布、尺度、多样性一点不变), 只破坏
        "这一道题配这一份能力画像"的对应关系 —— 相当于把 200 份特长档案随机互换。
        若分数照样下降, 说明起作用的是**逐题匹配**, 而不是"用了多个模型"。

        三条性质 (都为了让它成为一个干净的对照):
          1. **双射**: 是无重复的置换 → 能力项的边缘分布与基准**逐位相同**;
          2. **无不动点** (derangement): 每道题都真的被换过, 不存在"碰巧没变"的题;
             (随机置换期望有 1 个不动点, 这里用拒绝采样排除)
          3. **可复现**: 按 qid 排序后做, 与题目处理顺序无关; 且把来源 qid 记进
             routing_log, 事后可逐题核对映射。

        只置换**能力项**。置信度仍来自本题自己的 profile, expert_prior 与 demo 检索
        都只依赖 z_route (不变) —— 所以 E-A4 与 B5 的差别**只有"选了哪个骨干"**。
        """
        if self._cap_perm_map is not None:
            return self._cap_perm_map
        qids = sorted(q.qid for q in self.test_questions)
        n = len(qids)
        if n < 2:
            raise RuntimeError(
                f"[M13] E-A4 能力项置换至少需要 2 道题, 当前 {n} 道。"
            )
        rng = np.random.default_rng(self.capability_perm_seed)
        idx = np.arange(n)
        for _ in range(2000):
            perm = rng.permutation(n)
            if not np.any(perm == idx):     # 无不动点
                break
        else:
            raise RuntimeError("[M13] 找不到无不动点的置换 (不应发生)。")
        self._cap_perm_map = {qids[i]: qids[int(perm[i])] for i in range(n)}
        return self._cap_perm_map

    def _question_by_qid(self) -> Dict[str, Question]:
        if self._qid_to_question is None:
            self._qid_to_question = {q.qid: q for q in self.test_questions}
        return self._qid_to_question

    def _profile_for_permuted_source(
        self, question: Question, src_q: Question
    ) -> Dict[str, Any]:
        """
        为 E-A4 取"置换来源题"的 profile。

        严格性**按题判定**: 只有当**当前这道题自己**在磁盘缓存里时, 才要求来源题
        也必须在缓存里 (那种情况下这次运行就是"全部走缓存、跨批次可比"的范式,
        缺一条就说明缓存没预建完整, 宁可响亮失败)。
        若当前题不在缓存里 (例如用 mock 模块的单元测试、或本来就没建缓存),
        则走普通路径 —— 因为那时整组本来都是现算的, 组内自洽, 强求没有意义。
        """
        disk = self._get_disk_profile_cache()
        if question.qid in disk:
            return self._get_cached_profile_strict(src_q)
        return self._get_profile(src_q)

    def _get_cached_profile_strict(self, question: Question) -> Dict[str, Any]:
        """
        取 profile, 且**只允许来自磁盘缓存** —— 缺失就报错, 不回退到 API。

        为什么: E-A4 要为"另一道题"算能力画像。若那道题恰好不在缓存里,
        普通 _get_profile 会去调 3 次 probe API —— 既多花钱, 又会让这一组的
        查询侧 profile 与对照批次不一致 (probe 在 temperature=0 下也不确定),
        于是整组实验悄悄失去可比性。宁可在这里响亮地失败。
        """
        disk = self._get_disk_profile_cache().get(question.qid)
        if disk is None:
            raise RuntimeError(
                f"[M13] E-A4 需要 {question.qid} 的 profile, 但它不在磁盘缓存 "
                f"({self.profile_cache_path}) 里。请先用 scripts/build_test_profile_cache.py "
                f"把 200 道测试题的 profile 预建完整 —— 本消融不允许在跑的过程中调 probe API。"
            )
        return disk

    def _capability_scores_for_route(
        self,
        experiment_label: str,
        question: Question,
        profile: Dict[str, Any],
        z_route: np.ndarray,
        routing_log: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        """
        返回路由用的"能力匹配分向量" (L,); None 表示走基准路径 (M11 内部用 P @ z)。

        CAPABILITY_SOURCE_BY_EXPERIMENT 把实验组映射到来源:
            未登记       → None, 基准行为 (ẑ* = 近邻 Z 加权, 匹配分 = P @ ẑ*)
            "raw"        → 原始评分矩阵的近邻加权 (不经过任何 SVD 产物) —— E-A7
            "zero"       → 全零 (能力项被去掉) —— E-A3
            "permute"    → **另一道题**的能力分 (分布不变, 只破坏对应) —— E-A4

        raw 与基准两条路径的近邻选择与权重完全一致 (共用 M9 的实现), 唯一差别是
        加权对象, 因此该消融不会夹带近邻口径的变化。
        zero 只是把能力项置零: conf / cost / latency 三项及其原有构成全部不变。
        permute 只换能力项的**内容**, 其余一律不变。
        """
        source = CAPABILITY_SOURCE_BY_EXPERIMENT.get(experiment_label)
        if source is None:
            return None

        if source == "zero":
            # 消融 E-A3 (去路由能力项): 只把能力项置零。
            # 注意 conf 的构成不变 —— 非 probe 模型的 conf 虽然原本由能力项补值,
            # 但那是"置信度通道"的实现细节; 本消融只动最终打分里的能力项。
            n_models = (
                self.model_capability_vectors.shape[0]
                if self.model_capability_vectors is not None
                else len(self.model_configs)
            )
            scores = np.zeros(n_models, dtype=np.float64)
            routing_log["capability_mode"] = "capability_off"
            routing_log["capability_scores"] = [0.0] * n_models
            return scores

        if source == "permute":
            # 消融 E-A4: 能力项换成**另一道题**的 (固定置换, 无不动点)。
            # 只换能力项: 置信度仍用本题自己的 profile, z_route/prior/demo 全不变,
            # 因此与 B5 的唯一差别就是"选了哪个骨干"。
            src_qid = self._capability_perm_mapping().get(question.qid)
            src_q = self._question_by_qid().get(src_qid) if src_qid else None
            if src_q is None:
                raise RuntimeError(
                    f"[M13] E-A4 找不到 {question.qid} 的置换来源 {src_qid!r}。"
                )
            m9 = self.module_instances.get("M9")
            if m9 is None or self.anchor_svd_coords is None:
                raise RuntimeError("[M13] E-A4 需要 M9 与 Z 才能算置换来源的能力画像。")
            src_profile = self._profile_for_permuted_source(question, src_q)
            src_z = m9(src_profile, self.anchor_profiles, self.anchor_svd_coords,
                       neighbor_k=SVD_MAPPER_NEIGHBOR_K)
            L = self.model_capability_vectors.shape[0]
            scores = np.asarray(
                self.model_capability_vectors @ np.asarray(src_z, dtype=np.float64),
                dtype=np.float64,
            )
            if self.model_bias is not None:
                scores = scores + np.asarray(self.model_bias, dtype=np.float64)
            routing_log["capability_mode"] = "permuted_from_other_question"
            routing_log["capability_perm_source_qid"] = src_qid
            routing_log["capability_perm_seed"] = self.capability_perm_seed
            routing_log["capability_scores"] = [float(v) for v in scores]
            return scores

        if source != "raw":
            raise ValueError(
                f"[M13] 未知的 capability source={source!r}; "
                f"支持 'raw' / 'zero' / 'permute'。"
            )
        if self.anchor_score_matrix is None:
            raise RuntimeError(
                "[M13] 缺少 S_ans (原始评分矩阵), 无法执行'去 SVD 机制'消融; "
                "请在 phase1_products 里提供 'S_ans'。"
            )

        from online.m9_svd_mapper import estimate_capability_scores

        scores = estimate_capability_scores(
            new_profile=profile,
            anchor_profiles=self.anchor_profiles,
            anchor_score_matrix=self.anchor_score_matrix,
            neighbor_k=SVD_MAPPER_NEIGHBOR_K,
        )
        routing_log["capability_mode"] = "raw_anchor_scores"
        routing_log["capability_scores"] = [
            float(v) for v in np.asarray(scores).ravel()
        ]
        return scores

    def _route_backbone_and_z(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
        experiment_label: str = "B5",
    ) -> Tuple[str, np.ndarray, Optional[Dict], Dict[str, Any]]:
        """
        M8 profile → M9 → M11 完整模型路由。

        B5 / E-A1 / E-A2 / E-A3 / E-A4 共用同一套路由, 本方法把 z_route 显式返回,
        避免调用方再从 routing_log 里取、或(历史上)丢掉它另算一个坐标。

        experiment_label 决定**能力通道的来源** (见 CAPABILITY_SOURCE_BY_EXPERIMENT):
            E-A4 → 原始评分矩阵的近邻加权 (消融 1: 去整个 SVD 机制);
            E-A3 → 全零 (消融 4: 去掉路由的能力项);
            其余 → 基准 (P @ ẑ*)。

        注意 z_route 始终按 SVD 坐标计算并返回, 因为 demo 检索与 expert_prior
        在两组里都必须保持一致 —— 消融只动路由的能力通道。

        Returns
        -------
        (backbone, z_route, expert_prior, routing_log)
        """
        m9 = self.module_instances.get("M9")
        m11 = self.module_instances.get("M11")

        # 构建 profile → SVD 坐标
        profile = self._get_profile(question)
        coord_source = getattr(self, "route_coord_source", None) or ROUTE_COORD_SOURCE
        if coord_source == "semantic":
            # Audit F5 / 机制直接检验 §4: swap the routing similarity source from
            # the 4-dim probe profile to CLIP semantics, keeping the SAME top-k
            # estimator.  Default is "profile", which reproduces the old numbers
            # bit-for-bit.
            z_route = self._semantic_anchor_coord(question)
            routing_log["route_coord_source"] = "semantic"
        else:
            z_route = m9(profile, self.anchor_profiles, self.anchor_svd_coords,
                         neighbor_k=self.neighbor_k)
            routing_log["route_coord_source"] = "profile"
        routing_log["profile"] = profile

        # 能力通道来源: 基准 (None) / 原始评分 (E-A7) / 置零 (E-A3) / 置换 (E-A4)
        capability_scores = self._capability_scores_for_route(
            experiment_label, question, profile, z_route, routing_log
        )
        # 各分支自行登记 capability_mode; 只有基准路径在这里补默认值
        routing_log.setdefault(
            "capability_mode",
            "svd_coordinates" if capability_scores is None else "raw_anchor_scores",
        )

        # 模型路由
        result = m11(z_route, profile, self.model_capability_vectors, self.model_configs,
                     probe_model_names=self.probe_model_names,
                     capability_scores=capability_scores,
                     model_bias=self.model_bias, **self.model_weights)
        backbone = self._select_available_backbone(result, routing_log)
        routing_log["model_info"] = result["routing_scores"]
        routing_log["router_used"] = True
        routing_log["z_route"] = (
            z_route.tolist() if hasattr(z_route, "tolist") else z_route
        )

        expert_prior = self._build_expert_prior(z_route, question)
        return backbone, z_route, expert_prior, routing_log

    def _route_ea7(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """E-A7 (消融: 去整个 SVD 机制) —— 路由直接用原始评分矩阵。

        与 B5 的差别**只在路由的能力通道**:
            B5  :  匹配分 = P @ ẑ*,  ẑ* = Σ_a w_a · Z[a]     (P / Z 均为 SVD 产物)
            E-A7:  匹配分 = Σ_a w_a · S̃[:, a]                (不经任何 SVD 产物)

        近邻选择与权重沿用同一套协议 (M9), 因此两组唯一的差别是"能力用什么表示"。

        ⚠ 已知不完整: demo 检索侧仍消费 Z (800 条 demo 无多模型评分, 无法用原始
        评分矩阵给它们打坐标)。demo 侧如何处置见《消融1_SVD机制_设计报告.md》第 4 节。
        另: expert_prior 的 confidence 仍来自 ‖z_route‖ → 本组不能主张"系统里没有 Z"。
        """
        m9 = self.module_instances.get("M9")

        backbone, z_route, expert_prior, routing_log = self._route_backbone_and_z(
            question, question_index, routing_log, experiment_label="E-A7"
        )

        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)
        _, demos = self._retrieve_demos(
            sem_star, z_demo, self.demo_repository,
            top_k=self.demo_top_k,
            alpha=self.demo_weights["alpha"], beta=self.demo_weights["beta"],
            gamma=self.demo_weights["gamma"], delta=self.demo_weights["delta"],
            selected_backbone=backbone,
        )

        routing_log["method"] = "route_raw_scores_no_svd"
        routing_log["ablation_scope"] = "capability_source"
        return backbone, demos, expert_prior, routing_log

    def _route_ea4(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """E-A4 (消融: 能力项置换) —— 把"这道题的能力画像"换成另一道题的。

        为什么需要这一组
        ----------------
        E-A3 (能力项 ≡ 0) 实测掉 6.5pp, 但置零同时把路由**塌成一个模型**
        (Qwen3-VL 196/200)。于是有人可以说"你只是把路由弄坏了、退化成固定骨干"。

        本组保留能力项的**全部取值**(分布/尺度/多样性逐位不变), 只把 200 份
        "能力画像"随机互换 —— 相当于把特长档案配错了人。路由仍然选出多样的模型,
        但"哪道题配哪份画像"是错的。若分数照样下降 ⇒ 起作用的是**逐题匹配**。

        与 J 的差别**只有"选了哪个骨干"**:
            · 能力项: 换成另一道题的 (唯一的改动)
            · 置信度: 仍来自本题自己的 profile
            · z_route / 示例检索权重: 与 J 完全一致
            · expert_prior: 与 J 一样关闭
          (示例集的差异只经由 κ·p_{m*}ᵀz 项随所选骨干变化, 不是额外改动。)
        置换的构造 (无不动点双射、固定种子) 见 _capability_perm_mapping。
        """
        m9 = self.module_instances.get("M9")

        backbone, z_route, _prior, routing_log = self._route_backbone_and_z(
            question, question_index, routing_log, experiment_label="E-A4"
        )

        w = self._ablation_demo_weights()
        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)
        _, demos = self._retrieve_and_record_demos(
            question, routing_log.get("experiment", "E-A4"), backbone,
            sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=w["alpha"], beta=w["beta"],
            gamma=w["gamma"], delta=w["delta"], kappa=w["kappa"],
            selected_backbone=backbone,
            compatibility_mode="joint_proxy",
        )

        routing_log["method"] = "route_capability_permuted"
        routing_log["ablation_scope"] = "capability_content"
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        return backbone, demos, None, routing_log

    def _route_ea3(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """E-A3 (消融 4): 去掉 ModelScore 的能力项 —— 路由不再看"模型与题目合不合拍"。

            ModelScore = pᵀz + η·conf − λ·cost − μ·latency
                         ^^^^ 本组置零, 其余三项及其原有构成不变

        与 E-A1 的区别: E-A1 打在 **DemoScore** 的能力项 (demo 检索) 上;
        本组打在 **ModelScore** 的能力项 (模型路由) 上。
        与 B4 的区别: B4 的 backbone 是硬编码固定的; 本组仍走路由, 只是能力项为零。

        示例侧与 J 逐项一致 (α/β/γ/δ/κ、joint_proxy、top_k), expert_prior 与 J
        一样关闭; 因此与 J 的唯一改动就是路由的能力通道。m* 变化会经由 κ 项改变
        示例集合, 这是联合系统的固有耦合。

        预期 (离线预演): conf 六值挤在 0.900~0.950, 非 probe 模型同分 0.925,
        成本项反客为主 → 路由退化为"近似固定最优 probe 模型"(Qwen3-VL 196/200)。
        """
        m9 = self.module_instances.get("M9")

        backbone, z_route, _prior, routing_log = self._route_backbone_and_z(
            question, question_index, routing_log, experiment_label="E-A3"
        )

        w = self._ablation_demo_weights()
        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)
        _, demos = self._retrieve_and_record_demos(
            question, routing_log.get("experiment", "E-A3"), backbone,
            sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=w["alpha"], beta=w["beta"],
            gamma=w["gamma"], delta=w["delta"], kappa=w["kappa"],
            selected_backbone=backbone,
            compatibility_mode="joint_proxy",
        )

        routing_log["method"] = "route_no_capability_term"
        routing_log["ablation_scope"] = "model_score_only"
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        return backbone, demos, None, routing_log

    def _route_b5(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
        compatibility_mode: Optional[str] = None,
        kappa_override: Optional[float] = None,
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """B5 / E-A0: MCoT-SVD Router (完整) - M8→encoder→M9→M11+M10→M12。

        demo 检索使用联合分数: α·语义 + β·能力。
        查询侧能力坐标复用路由已经算好的 z_route (默认实现, 见 DEMO_COORD_SOURCE),
        不再用 CLIP 语义对全部锚点加权平均重估一遍。
        """
        m9 = self.module_instances.get("M9")

        backbone, z_route, expert_prior, routing_log = self._route_backbone_and_z(
            question, question_index, routing_log
        )

        # Demo 检索: 语义向量(α) + 能力坐标(β)
        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)

        _, demos = self._retrieve_and_record_demos(
            question, routing_log.get("experiment", "B5"), backbone,
            sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=self.demo_weights["alpha"], beta=self.demo_weights["beta"],
            gamma=self.demo_weights["gamma"], delta=self.demo_weights["delta"],
            kappa=(self.demo_weights["kappa"] if kappa_override is None
                   else float(kappa_override)),
            selected_backbone=backbone,
            compatibility_mode=compatibility_mode or DEMO_COMPATIBILITY_MODE,
        )

        routing_log["method"] = "full_mcot_svd_router"
        return backbone, demos, expert_prior, routing_log

    def _route_j(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """Four-group J: model routing followed by joint_proxy demo retrieval."""
        backbone, demos, _prior, routing_log = self._route_b5(
            question, question_index, routing_log, compatibility_mode="joint_proxy"
        )
        routing_log["method"] = "model_conditioned_proxy_no_expert_prior"
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        routing_log["demo_compatibility_source"] = "construction_model_affinity"
        routing_log["demo_compatibility_formula"] = "P[selected_backbone] dot z_demo"
        routing_log["demo_compatibility_weight"] = self.demo_weights["kappa"]
        return backbone, demos, None, routing_log

    def _route_a04_kappa0(self, q, i, log):
        b, demos, _, log = self._route_b5(
            q, i, log, compatibility_mode="joint_proxy", kappa_override=0.0)
        log.update(method="a04_kappa_zero", ablation_target="compatibility_only",
                   demo_compatibility_mode="joint_proxy",
                   demo_compatibility_source="construction_model_affinity",
                   demo_compatibility_weight=0.0)
        return b, demos, None, log


    def _route_a01_fullj_clean(self, question, question_index, routing_log):
        return self._route_a01_clean(question, question_index, routing_log, 'FullJ')

    def _route_a01_raw_clean(self, question, question_index, routing_log):
        return self._route_a01_clean(question, question_index, routing_log, 'Raw')

    def _route_a01_nocap_clean(self, question, question_index, routing_log):
        return self._route_a01_clean(question, question_index, routing_log, 'NoCap')

    def _route_a01_fullj_fixed(self, question, question_index, routing_log):
        return self._route_a01_clean(question, question_index, routing_log, 'FullJ', True)

    def _route_a01_raw_fixed(self, question, question_index, routing_log):
        return self._route_a01_clean(question, question_index, routing_log, 'Raw', True)

    def _route_a01_nocap_fixed(self, question, question_index, routing_log):
        return self._route_a01_clean(question, question_index, routing_log, 'NoCap', True)

    def _route_a01_clean(self, question, question_index, routing_log, arm, fixed_demo=False):
        from src.online.a01_representation_contract import matched_scores
        profile = self._get_profile(question)
        comparison = matched_scores(
            profile, self.anchor_profiles, self.anchor_score_matrix,
            self.model_configs, self.probe_model_names, self.model_weights,
            neighbor_k=self.neighbor_k, rank=self.model_capability_vectors.shape[1],
        )
        choice = comparison['ranking'][arm][0]
        backbone = comparison['model_names'][choice]
        m9 = self.module_instances.get('M9')
        z_route = m9(profile, self.anchor_profiles, self.anchor_svd_coords,
                     neighbor_k=self.neighbor_k)
        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)
        _, demos = self._retrieve_and_record_demos(
            question, 'A01_' + arm, backbone, sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=self.demo_weights['alpha'], beta=self.demo_weights['beta'],
            gamma=self.demo_weights['gamma'], delta=self.demo_weights['delta'],
            kappa=self.demo_weights['kappa'], selected_backbone=backbone,
            compatibility_mode='independent' if fixed_demo else 'joint_proxy',
        )
        names = comparison['model_names']
        routing_log['profile'] = profile
        routing_log['router_used'] = True
        routing_log['z_route'] = z_route.tolist()
        routing_log['model_info'] = dict(zip(names, comparison['model_scores'][arm]))
        routing_log['capability_mode'] = 'A01_' + arm
        routing_log['capability_scores'] = comparison['capability_scores'][arm]
        routing_log['anchor_indices'] = comparison['anchor_indices']
        routing_log['anchor_weights'] = comparison['anchor_weights']
        routing_log['model_rank_order'] = [names[i] for i in comparison['ranking'][arm]]
        routing_log['confidence_imputation'] = 'probe_mean_shared'
        routing_log['common_confidences'] = comparison['common_confidences']
        routing_log['common_nuisance'] = comparison['common_nuisance']
        routing_log['representation_rank'] = comparison['rank']
        # A01 diagnostics: the three arms differ ONLY in the capability operator,
        # but they do not put the same amount of signal on that channel.  Record
        # the operator identity and the capability:nuisance scale so a reader can
        # see that "Full J vs Raw" also moves the balance (E0契约 §1.1 scale note).
        routing_log['capability_operator'] = comparison['capability_operator'][arm]
        routing_log['capability_scale'] = comparison['capability_scale'][arm]
        routing_log['nuisance_scale'] = comparison['nuisance_scale']
        routing_log['capability_nuisance_balance'] = (
            comparison['capability_nuisance_balance'][arm]
        )
        routing_log['operator_identity_check'] = comparison['operator_identity_check']
        routing_log['ablation_target'] = 'capability_representation_only'
        routing_log['demo_compatibility_mode'] = 'independent' if fixed_demo else 'joint_proxy'
        routing_log['demo_compatibility_weight'] = 0.0 if fixed_demo else self.demo_weights['kappa']
        routing_log['method'] = 'a01_matched_' + arm.lower() + ('_shared_demo' if fixed_demo else '_joint_proxy')
        return backbone, demos, None, routing_log

    def _route_a01_full_matched(self, question, question_index, routing_log,
                                variant):
        """A01 matched pair: the arm operator replaces BOTH channels.

        Model capability consumes s_q; the non-probe confidence imputation
        consumes the same arm's centered t_q (so LR and Raw run the same
        imputation function on different inputs); demo beta uses
        cos(t_q, t_d) and the kappa proxy is s_d[m].  The Raw variant never
        reads P/Z/U/sigma/demo_svd_coords.
        """
        from src.online.a01_full_representation import A01_FULL_GROUP_NAMES

        representation = self.a01_full_representation
        if representation is None:
            raise RuntimeError(
                f"{variant} arm needs phase1_products['a01_full_representation']")
        if representation.variant != variant:
            raise RuntimeError(
                "A01 representation variant mismatch: "
                f"{representation.variant!r} != {variant!r}")
        if list(representation.model_names) != [
                cfg.get("name") for cfg in self.model_configs]:
            raise RuntimeError(
                "A01 representation model order differs from the model pool")

        profile = self._get_profile(question)
        routed = representation.route(
            profile, self.model_configs, self.model_weights,
            self.probe_model_names)
        backbone = self._select_available_backbone(
            routed["result"], routing_log)
        q = routed["query"]

        sem_star = self._get_semantic_vector(question)
        repo = self.a01_full_demo_repository
        if repo is None:
            repo = representation.build_demo_retriever(
                self.demo_repository.demos,
                self.demo_repository.get_semantic_vecs())
        self._sidecar_demo_repository = repo
        ids, demos = self._retrieve_and_record_demos(
            question, A01_FULL_GROUP_NAMES[variant], backbone, sem_star,
            q["t"],
            demo_repository=repo,
            top_k=self.demo_top_k,
            alpha=self.demo_weights["alpha"],
            beta=self.demo_weights["beta"],
            gamma=self.demo_weights["gamma"],
            delta=self.demo_weights["delta"],
            kappa=self.demo_weights["kappa"],
            selected_backbone=backbone,
            compatibility_mode="joint_proxy",
        )

        names = list(representation.model_names)
        routing_log["profile"] = profile
        routing_log["router_used"] = True
        routing_log["model_info"] = dict(routed["result"]["routing_scores"])
        routing_log["a01_full_variant"] = variant
        routing_log["representation_version"] = representation.diagnostics.get(
            "representation_version")
        routing_log["representation_rank"] = int(representation.rank)
        routing_log["capability_operator"] = representation.diagnostics.get(
            "operator")
        routing_log["decomposition_calls"] = representation.diagnostics.get(
            "decomposition_calls")
        routing_log["t_q"] = [float(v) for v in q["t"]]
        routing_log["s_q"] = [float(v) for v in q["s"]]
        routing_log["anchor_indices"] = list(q["anchor_indices"])
        routing_log["anchor_weights"] = list(q["anchor_weights"])
        routing_log["original_probe_confidences"] = list(
            profile.get("confidences", []))
        routing_log["expanded_confidences"] = [
            float(v) for v in routed["expanded_confidences"]]
        routing_log["confidence_imputation"] = (
            "same_function_arm_centered_t_q")
        routing_log["model_terms"] = routed["model_terms"]
        routing_log["model_rank_order"] = [
            names[i] for i in np.argsort(
                -np.asarray([routed["result"]["routing_scores"][n]
                             for n in names]), kind="stable")]
        routing_log["selected_demo_details"] = representation.demo_details(
            ids, q["t"], backbone)
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        routing_log["demo_compatibility_source"] = "arm_s_d_selected_model"
        routing_log["demo_compatibility_weight"] = self.demo_weights["kappa"]
        routing_log["demo_compatibility_formula"] = (
            "kappa * s_d[m]; s_d = mu + A_arm @ w_d")
        routing_log["demo_coord_representation"] = (
            "t_q/t_d (candidate-centered performance profile)")
        routing_log["rank"] = int(representation.rank)
        routing_log["ablation_target"] = "full_representation_both_sides"
        routing_log["method"] = "a01_full_matched_" + variant.lower()
        return backbone, demos, None, routing_log

    def _route_a01_mean_demo_beta0(self, question, question_index, routing_log):
        """A01 channel removal: capability = mean(S_ans[l, :]); demo beta = 0.

        Removes the question-conditioned capability adaptation (row mean instead
        of the SVD neighbourhood operator) and the demo capability-similarity
        term.  Confidence, cost and latency terms come from the shared A01
        contract, so the only moving parts are (a) the capability operator and
        (b) beta.
        """
        from src.online.a01_representation_contract import matched_scores

        profile = self._get_profile(question)
        comparison = matched_scores(
            profile, self.anchor_profiles, self.anchor_score_matrix,
            self.model_configs, self.probe_model_names, self.model_weights,
            neighbor_k=self.neighbor_k, rank=self.model_capability_vectors.shape[1],
        )
        score_matrix = np.asarray(self.anchor_score_matrix, dtype=np.float64)
        capability = score_matrix.mean(axis=1)
        nuisance = np.asarray(comparison['common_nuisance'], dtype=np.float64)
        model_scores = capability + nuisance
        names = comparison['model_names']
        best = int(np.argmax(model_scores))
        backbone = names[best]

        m9 = self.module_instances.get('M9')
        z_route = m9(profile, self.anchor_profiles, self.anchor_svd_coords,
                     neighbor_k=self.neighbor_k)
        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)
        ids, demos = self._retrieve_and_record_demos(
            question, 'A01_mean_demo_beta0', backbone, sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=self.demo_weights['alpha'], beta=0.0,
            gamma=self.demo_weights['gamma'], delta=self.demo_weights['delta'],
            kappa=self.demo_weights['kappa'], selected_backbone=backbone,
            compatibility_mode='joint_proxy',
        )

        routing_log['profile'] = profile
        routing_log['router_used'] = True
        routing_log['z_route'] = z_route.tolist()
        routing_log['model_info'] = dict(zip(names, model_scores.tolist()))
        routing_log['capability_mode'] = 'A01_mean'
        routing_log['capability_scores'] = capability.tolist()
        routing_log['common_confidences'] = comparison['common_confidences']
        routing_log['common_nuisance'] = comparison['common_nuisance']
        routing_log['model_rank_order'] = [
            names[i] for i in np.argsort(-model_scores, kind='stable')]
        routing_log['selected_demo_ids'] = list(ids)
        routing_log['effective_demo_weights'] = {**self.demo_weights, 'beta': 0.0}
        routing_log['demo_compatibility_mode'] = 'joint_proxy'
        routing_log['demo_compatibility_weight'] = self.demo_weights['kappa']
        routing_log['ablation_target'] = 'capability_channel_and_demo_beta'
        routing_log['method'] = 'a01_mean_capability_demo_beta0'
        return backbone, demos, None, routing_log


    def _route_a02_no_sem(self, q, i, log):
        b, z, _, log = self._route_backbone_and_z(q, i, log)
        zd = self._demo_query_coord(q, z_route=z, m9=self.module_instances.get("M9"))
        sem_star = self._get_semantic_vector(q)
        _, ds = self._retrieve_and_record_demos(
            q, "A02_no_sem", b, sem_star, zd,
            top_k=self.demo_top_k, alpha=0.0,
            beta=self.demo_weights["beta"], gamma=self.demo_weights["gamma"], delta=self.demo_weights["delta"],
            kappa=self.demo_weights["kappa"], selected_backbone=b, compatibility_mode="joint_proxy")
        log["method"] = "a02_alpha_zero"; log["demo_compatibility_mode"] = "joint_proxy"
        log["ablation_target"] = "semantic_alpha_only"
        log["effective_demo_weights"] = {**self.demo_weights, "alpha": 0.0}
        return b, ds, None, log

    # ------------------------------------------------------------------
    # A07 -- Joint vs Independent (model, demo set) selection
    # ------------------------------------------------------------------
    #
    # Existing production J is NOT a global joint search: it routes the model
    # first, then selects demos conditioned on that model through the
    # `kappa * P[selected_model] . z_r` term.  A07 makes the contrast explicit:
    #
    #   A07_joint        search the coupled space: for every candidate model l,
    #                    greedily pick D_l with the model-conditioned term bound
    #                    to l, then score the PAIR
    #                        joint(l, D_l) = model_score(l) + sum_{r in D_l} demo_term(l, r)
    #                    and take the argmax over the pair.
    #   A07_independent  route the model exactly as production does, then rank
    #                    demos with compatibility_mode="independent" so the
    #                    demo ranking never reads the selected model, the
    #                    model-affinity table, or the joint objective.
    #
    # Both branches share the same budget (demo_k), candidate pool, anchors,
    # probe outputs and Host, so the ONLY difference is the coupling.

    @staticmethod
    def _selected_demo_total(breakdown: Any) -> float:
        """Sum of the greedy objective over the demos actually selected."""
        total = 0.0
        for rnd in breakdown or []:
            chosen = rnd.get("selected")
            for cand in rnd.get("candidates", []):
                if cand.get("drid") == chosen:
                    total += float(cand.get("total", 0.0))
                    break
        return total

    def _model_routing_scores(self, profile, z_route) -> Dict[str, float]:
        """Production per-model routing scores (capability + nuisance)."""
        m11 = self.module_instances.get("M11")
        result = m11(
            z_route, profile, self.model_capability_vectors, self.model_configs,
            probe_model_names=self.probe_model_names, capability_scores=None,
            model_bias=self.model_bias,
            **self.model_weights,
        )
        return dict(result["routing_scores"])

    def _route_a07_joint(self, question, question_index, routing_log):
        return self._route_a07_coupled(
            question, question_index, routing_log,
            kappa=self.demo_weights["kappa"], label="A07_joint")

    def _route_a07_coupled_k0(self, question, question_index, routing_log):
        return self._route_a07_coupled(
            question, question_index, routing_log,
            kappa=0.0, label="A07_coupled_k0")

    def _route_a07_coupled(self, question, question_index, routing_log,
                           kappa, label):
        m9 = self.module_instances.get("M9")
        profile = self._get_profile(question)
        z_route = m9(profile, self.anchor_profiles, self.anchor_svd_coords,
                     neighbor_k=self.neighbor_k)
        model_scores = self._model_routing_scores(profile, z_route)
        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)

        candidate_trace: List[Dict[str, Any]] = []
        best_key = None
        best = None
        for name in [m["name"] for m in self.model_configs]:
            ids, demos, breakdown = self._retrieve_demos(
                sem_star, z_demo, self.demo_repository, top_k=self.demo_top_k,
                alpha=self.demo_weights["alpha"], beta=self.demo_weights["beta"],
                gamma=self.demo_weights["gamma"], delta=self.demo_weights["delta"],
                kappa=kappa, selected_backbone=name,
                compatibility_mode="joint_proxy", return_breakdown=True,
            )
            demo_total = self._selected_demo_total(breakdown)
            joint = float(model_scores.get(name, 0.0)) + demo_total
            candidate_trace.append({
                "model": name,
                "model_score": float(model_scores.get(name, 0.0)),
                "demo_total": demo_total,
                "joint_score": joint,
                "demo_ids": list(ids),
            })
            if best_key is None or joint > best_key:
                best_key = joint
                best = (name, demos, ids, breakdown, demo_total)

        backbone, demos, ids, breakdown, demo_total = best
        n_candidates = self._record_candidate_demos(
            question.qid, label, backbone, breakdown)
        self._record_question_trace(
            question.qid, label, backbone, ids, n_candidates)

        routing_log["profile"] = profile
        routing_log["router_used"] = True
        routing_log["z_route"] = z_route.tolist()
        routing_log["model_info"] = model_scores
        routing_log["selection_mode"] = "joint"
        routing_log["model_decision_trace"] = candidate_trace
        routing_log["demo_decision_trace"] = {
            "mode": "joint", "bound_backbone": backbone, "selected_demo_ids": list(ids),
            "demo_total": demo_total, "n_pairs_evaluated": len(candidate_trace),
        }
        routing_log["joint_model_term"] = float(model_scores.get(backbone, 0.0))
        routing_log["joint_demo_term"] = demo_total
        routing_log["ablation_target"] = "joint_vs_independent_selection"
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        routing_log["demo_compatibility_weight"] = kappa
        routing_log["method"] = ("a07_joint_search" if kappa > 0
                                 else "a07_coupled_kappa0_search")
        return backbone, demos, None, routing_log

    def _route_a07_independent(self, question, question_index, routing_log):
        backbone, z_route, _prior, routing_log = self._route_backbone_and_z(
            question, question_index, routing_log, experiment_label="J")
        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(
            question, z_route=z_route, m9=self.module_instances.get("M9"))
        ids, demos = self._retrieve_and_record_demos(
            question, "A07_independent", backbone, sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=self.demo_weights["alpha"], beta=self.demo_weights["beta"],
            gamma=self.demo_weights["gamma"], delta=self.demo_weights["delta"],
            kappa=self.demo_weights["kappa"],
            # "independent" makes compatibility_for() return 0.0 without ever
            # consulting model_affinity, so the demo ranking cannot read the
            # selected model or the joint objective.
            compatibility_mode="independent",
        )
        routing_log["selection_mode"] = "independent"
        routing_log["demo_decision_trace"] = {
            "mode": "independent",
            "reads_selected_model": False,
            "reads_model_affinity": False,
            "selected_demo_ids": list(ids),
        }
        routing_log["ablation_target"] = "joint_vs_independent_selection"
        routing_log["demo_compatibility_mode"] = "independent"
        routing_log["demo_compatibility_weight"] = 0.0
        routing_log["method"] = "a07_independent_selection"
        return backbone, demos, None, routing_log

    # ------------------------------------------------------------------
    # A10 -- w/o Online Probe
    # ------------------------------------------------------------------
    #
    # Treatment removes the test-time probe ONLY.  Everything offline is kept:
    # anchors, S_ans, the SVD capability space (P/Z), the demo bank and the Host.
    # The replacement routing signal is the PRE-FROZEN no-probe fallback:
    #
    #   z* = estimate_svd_coordinate_from_similarity(
    #            cosine(sem_star, anchor_embeddings),  Z, neighbor_k)
    #
    # i.e. the SAME shared estimator, fed by CLIP semantics instead of a probe
    # profile.  Probe confidences are unavailable, so the nuisance channel uses a
    # single frozen constant: the mean confidence observed over the CONSTRUCTION
    # anchor profiles (computed from disk, never from test questions).  Both
    # choices are fixed for all questions and cannot be tuned after seeing
    # results.
    #
    # Hard acceptance: `probe_enabled = False` and zero M8 probe builds.

    def _frozen_mean_confidence(self) -> float:
        """Mean probe confidence over the CONSTRUCTION anchor profiles (offline)."""
        if getattr(self, "_frozen_conf_mean", None) is None:
            values: List[float] = []
            for prof in self.anchor_profiles or []:
                conf = prof.get("confidences") or []
                ok = prof.get("slot_ok") or [True] * len(conf)
                values.extend(float(c) for c, o in zip(conf, ok) if o)
            self._frozen_conf_mean = float(np.mean(values)) if values else 1.0
        return float(self._frozen_conf_mean)

    def _a10_fallback_profile(self) -> Dict[str, Any]:
        """Synthetic probe-free profile, byte-identical for every question."""
        n_probe = max(1, len(self.probe_model_names))
        c = self._frozen_mean_confidence()
        return {
            "confidences": [c] * n_probe,
            "answers": [""] * n_probe,
            "agreement": 1.0,
            "entropy": 0.0,
            "format_stable": True,
            "visual_ground": 0.0,
            "cost_per_model": [0.0] * n_probe,
            "slot_ok": [False] * n_probe,
            "n_valid": 0,
            "probe_cost_units": 0.0,
            "probe_tokens_by_model": [0] * n_probe,
            "probe_latency_by_model": [0.0] * n_probe,
            "probe_error_by_model": [False] * n_probe,
            "probe_model_names": list(self.probe_model_names),
            "source": "a10_no_probe_fallback",
        }

    def _route_a10_coord_only(self, question, question_index, routing_log):
        """A10 decomposition control: switch the coordinate source, KEEP the probe.

        The promoted A10 arm bundles two changes:
            (a) the routing/demo coordinate source becomes CLIP semantics instead
                of the probe profile, and
            (b) the online probe is removed entirely (frozen constant confidence).
        This arm performs ONLY (a): it still calls the probe and still feeds the
        measured probe confidences into the nuisance channel, but routes from the
        semantic coordinate.  Comparing it against `J` isolates (a); comparing
        `A10_noprobe` against it isolates (b).

            2x2                      coord = profile     coord = semantic
            probe confidences        J                   A10_coord_only
            frozen constant conf.    (n/a)               A10_noprobe
        """
        probes_before = getattr(self, "_probe_build_count", 0)

        # (1) REAL probe profile -- this arm still pays for and uses the probe
        profile = self._get_profile(question)
        # (2) coordinate from CLIP semantics, via the shared top-k estimator
        z_route = self._semantic_anchor_coord(question)

        m11 = self.module_instances.get("M11")
        result = m11(z_route, profile, self.model_capability_vectors, self.model_configs,
                     probe_model_names=self.probe_model_names, capability_scores=None,
                     model_bias=self.model_bias,
                     **self.model_weights)
        backbone = result["selected_backbone"]

        sem_star = self._get_semantic_vector(question)
        m9 = self.module_instances.get("M9")
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)
        _, demos = self._retrieve_and_record_demos(
            question, "A10_coord_only", backbone, sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=self.demo_weights["alpha"], beta=self.demo_weights["beta"],
            gamma=self.demo_weights["gamma"], delta=self.demo_weights["delta"],
            kappa=self.demo_weights["kappa"], selected_backbone=backbone,
            compatibility_mode="joint_proxy",
        )

        probe_calls_this_question = (getattr(self, "_probe_build_count", 0)
                                     - probes_before)
        routing_log["profile"] = profile
        routing_log["profile_source"] = "probe_profile"
        routing_log["router_used"] = True
        routing_log["z_route"] = z_route.tolist()
        routing_log["route_coord_source"] = "semantic"
        routing_log["model_info"] = result["routing_scores"]
        # This arm is NOT probe-free: it must report the probe it actually used.
        routing_log["probe_enabled"] = True
        routing_log["probe_calls"] = int(probe_calls_this_question)
        routing_log["fallback_profile"] = None
        routing_log["ablation_target"] = "route_coord_source_only"
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        routing_log["method"] = "a10_coord_source_only"
        return backbone, demos, None, routing_log

    def _route_a10_noprobe(self, question, question_index, routing_log):
        from src.online.m9_svd_mapper import estimate_svd_coordinate_from_similarity
        from offline.m7_demo_repository import cosine_similarity

        if self.anchor_embeddings is None:
            raise RuntimeError("A10 requires anchor_embeddings for the semantic fallback")

        probes_before = getattr(self, "_probe_build_count", 0)

        profile = self._a10_fallback_profile()
        sims = cosine_similarity(self._get_semantic_vector(question),
                                 self.anchor_embeddings)
        z_route = estimate_svd_coordinate_from_similarity(
            sims, self.anchor_svd_coords, neighbor_k=self.neighbor_k, temperature=1.0)

        m11 = self.module_instances.get("M11")
        result = m11(z_route, profile, self.model_capability_vectors, self.model_configs,
                     probe_model_names=self.probe_model_names, capability_scores=None,
                     model_bias=self.model_bias,
                     **self.model_weights)
        backbone = result["selected_backbone"]

        sem_star = self._get_semantic_vector(question)
        m9 = self.module_instances.get("M9")
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)
        _, demos = self._retrieve_and_record_demos(
            question, "A10_noprobe", backbone, sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=self.demo_weights["alpha"], beta=self.demo_weights["beta"],
            gamma=self.demo_weights["gamma"], delta=self.demo_weights["delta"],
            kappa=self.demo_weights["kappa"], selected_backbone=backbone,
            compatibility_mode="joint_proxy",
        )

        probes_after = getattr(self, "_probe_build_count", 0)
        probe_calls_this_question = probes_after - probes_before
        if probe_calls_this_question != 0:
            raise AssertionError(
                "A10 must issue zero online probe calls, got "
                f"{probe_calls_this_question}"
            )

        routing_log["profile"] = profile
        routing_log["profile_source"] = "a10_no_probe_fallback"
        routing_log["router_used"] = True
        routing_log["z_route"] = z_route.tolist()
        routing_log["model_info"] = result["routing_scores"]
        routing_log["probe_enabled"] = False
        routing_log["probe_calls"] = 0
        routing_log["probe_cost"] = 0.0
        routing_log["probe_cost_units"] = 0.0
        routing_log["probe_tokens"] = 0
        routing_log["fallback_profile"] = {
            "coord_source": "clip_semantic_to_anchor_embeddings",
            "estimator": "estimate_svd_coordinate_from_similarity",
            "neighbor_k": self.neighbor_k,
            "frozen_mean_confidence": self._frozen_mean_confidence(),
            "confidence_source": "construction_anchor_profiles",
        }
        routing_log["ablation_target"] = "online_probe_only"
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        routing_log["method"] = "a10_no_online_probe"
        return backbone, demos, None, routing_log

    def _route_j_prior(
        self, question: Question, question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """Optional Cantor prior contrast, outside the four main groups."""
        backbone, demos, prior, routing_log = self._route_b5(
            question, question_index, routing_log, compatibility_mode="joint_proxy"
        )
        routing_log["method"] = "model_conditioned_proxy_with_expert_prior"
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        routing_log["demo_compatibility_source"] = "construction_model_affinity"
        routing_log["demo_compatibility_formula"] = "P[selected_backbone] dot z_demo"
        routing_log["demo_compatibility_weight"] = self.demo_weights["kappa"]
        return backbone, demos, prior, routing_log

    # --- 消融实验路由方法 ---

    def _route_ea1(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """E-A1 (消融 2): J 但 DemoScore 的能力项 β=0 —— 去掉"本事像"这一项。

        ⚠ 本组只改 DemoScore, ModelScore 与 J 完全一致(路由结果不变)。
        与"去路由能力项"(E-A3, 打在 ModelScore 的 dot(P,z) 上)是两件事, 勿混。

        α/γ/δ/κ 与 joint_proxy 全部沿用 J 的冻结取值, 只把 β 置 0, 对比是单变量。
        逐题权重写进 routing_log["weights"]: 若 quality 项顶替 β, 会直接体现在
        选出的示例上, 而不是被额外的 δ=0 掩盖成另一条改动。
        """
        m9 = self.module_instances.get("M9")

        backbone, z_route, _prior, routing_log = self._route_backbone_and_z(
            question, question_index, routing_log
        )

        w = self._ablation_demo_weights()
        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)
        _, demos = self._retrieve_and_record_demos(
            question, routing_log.get("experiment", "E-A1"), backbone,
            sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=w["alpha"], beta=0.0,
            gamma=w["gamma"], delta=w["delta"], kappa=w["kappa"],
            selected_backbone=backbone,
            compatibility_mode="joint_proxy",
        )

        routing_log["method"] = "demo_no_cap_term_beta0"
        routing_log["weights"] = {
            "alpha": w["alpha"], "beta": 0.0,
            "gamma": w["gamma"], "delta": w["delta"],
        }
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        routing_log["ablation_scope"] = "demo_score_only"
        return backbone, demos, None, routing_log

    def _route_ea2(
        self,
        question: Question,
        question_index: int,
        routing_log: Dict[str, Any],
    ) -> Tuple[str, List[Demonstration], Optional[Dict], Dict[str, Any]]:
        """E-A2 (消融 3): J 但 DemoScore 的语义项 α=0 —— 去掉"长得像"这一项。

        ⚠ 本组只改 DemoScore, ModelScore 与 J 完全一致(路由结果不变)。

        β/γ/δ/κ 与 joint_proxy 全部沿用 J 的冻结取值, 只把 α 置 0, 对比是单变量。
        逐题权重写进 routing_log["weights"]: 若 quality 项顶替 α, 会直接体现在
        选出的示例上, 而不是被额外的 δ=0 掩盖成另一条改动。
        """
        m9 = self.module_instances.get("M9")

        backbone, z_route, _prior, routing_log = self._route_backbone_and_z(
            question, question_index, routing_log
        )

        w = self._ablation_demo_weights()
        sem_star = self._get_semantic_vector(question)
        z_demo = self._demo_query_coord(question, z_route=z_route, m9=m9)
        _, demos = self._retrieve_and_record_demos(
            question, routing_log.get("experiment", "E-A2"), backbone,
            sem_star, z_demo,
            top_k=self.demo_top_k,
            alpha=0.0, beta=w["beta"],
            gamma=w["gamma"], delta=w["delta"], kappa=w["kappa"],
            selected_backbone=backbone,
            compatibility_mode="joint_proxy",
        )

        routing_log["method"] = "demo_no_sem_term_alpha0"
        routing_log["weights"] = {
            "alpha": 0.0, "beta": w["beta"],
            "gamma": w["gamma"], "delta": w["delta"],
        }
        routing_log["demo_compatibility_mode"] = "joint_proxy"
        routing_log["ablation_scope"] = "demo_score_only"
        return backbone, demos, None, routing_log

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    def _ablation_demo_weights(self) -> Dict[str, float]:
        """消融手臂的示例检索权重: 一律沿用 J 的冻结取值, 只改目标项。

        消融必须与 J 单变量可比。若这里回退到 config 常量, 会同时把 γ/δ 从
        冻结的 0.05 改成 0.1、并丢掉 joint_proxy 的 κ 项, 对比就变成多变量改动。
        """
        return dict(self.demo_weights)

    def _retrieve_demos(self, *args, **kwargs):
        """Single M10 entry point with explicit compatibility provenance."""
        kwargs.setdefault("kappa", self.demo_weights["kappa"])
        kwargs.setdefault("min_quality_score", self.demo_min_quality)
        kwargs["compatibility_mode"] = normalize_compatibility_mode(
            kwargs.get("compatibility_mode", DEMO_COMPATIBILITY_MODE)
        )
        if "selected_backbone" not in kwargs:
            # All current route handlers bind the selected backbone before
            # retrieving demos.  Keep the fallback explicit for baselines.
            kwargs["selected_backbone"] = kwargs.pop("_selected_backbone", None)
        return retrieve_demos(*args, **kwargs)

    def _retrieve_and_record_demos(self, question: Question, arm: str,
                                   backbone: Optional[str], sem_star, z_demo,
                                   demo_repository: Optional[DemoRetriever] = None,
                                   **kwargs) -> Tuple[List[str], List[Demonstration]]:
        """Retrieve demos and, when the sidecar is on, capture every candidate's terms.

        Returns the same ``(selected_demo_ids, selected_demos)`` pair as
        ``_retrieve_demos`` so callers are unaffected; the full per-candidate
        breakdown goes to the sidecar instead of being inlined in the trace.

        ``demo_repository`` lets an arm supply its own representation view
        (A01 matched pair) without mutating the shared production repository.
        """
        repository = (demo_repository if demo_repository is not None
                      else self.demo_repository)
        if not getattr(self, "enable_trace_sidecar", False):
            return self._retrieve_demos(sem_star, z_demo, repository, **kwargs)
        kwargs["return_breakdown"] = True
        ids, demos, breakdown = self._retrieve_demos(
            sem_star, z_demo, repository, **kwargs)
        candidate_count = self._record_candidate_demos(
            question.qid, arm, backbone, breakdown)
        self._record_question_trace(
            question.qid, arm, backbone, ids, candidate_count)
        return ids, demos

    def _get_profile(self, question: Question) -> Dict[str, Any]:
        """
        获取题目的 M8 profile (带跨实验组缓存)。

        B3/B5/E-A1/E-A2 对同一道题构建的 profile 完全一致
        (probe 模型 + temperature=0, 与检索权重/路由策略无关),
        因此按 qid 缓存, 避免每组实验重复调用 probe 模型 API。

        2026-09 新增: **磁盘共享缓存优先**。
        为什么: probe 输出在 temperature=0 下也不确定 (同题两次调用答案会变,
        一致率约 0.95)。若 B3/B4/B5 各起一个进程各自构建 profile, 三组的查询
        坐标就不一致 —— R1 实测跨进程时 backbone 有 37/200 (18.5%) 不同, 会被
        误读成组间效应 (v2 方案 §3.1 P4)。落盘一份后所有进程读同一份。
        缓存缺失/panel 不符时, 行为与改动前完全一致 (回退到调 API)。
        """
        if self.enable_profile_cache:
            cached = self._profile_cache.get(question.qid)
            if cached is not None:
                return cached

        disk = self._get_disk_profile_cache().get(question.qid)
        if disk is not None:
            if self.enable_profile_cache:
                self._profile_cache[question.qid] = disk
            return disk

        if self.strict_profile_cache:
            raise RuntimeError(f"frozen profile cache lacks qid {question.qid}")

        m8 = self.module_instances.get("M8")
        if m8 is None:
            raise RuntimeError(
                f"[M13] M8 模块不可用, 无法为 {question.qid} 构建 profile"
            )
        # Counted so A10 can prove it issued ZERO online probe calls.
        self._probe_build_count = getattr(self, "_probe_build_count", 0) + 1
        profile = m8(question)

        if self.enable_profile_cache:
            self._profile_cache[question.qid] = profile
        return profile

    def _get_disk_profile_cache(self) -> Dict[str, Any]:
        """
        惰性加载磁盘 profile 缓存 (只读, 不改任何原有逻辑)。

        panel 与当前 config 不一致时**拒绝使用**, 并回退到调 API ——
        防止"换了 probe 却还在读旧缓存"。
        """
        if self._disk_profile_cache is not None:
            return self._disk_profile_cache
        self._disk_profile_cache = {}
        path = self.profile_cache_path
        if not path or not os.path.isfile(path):
            if self.strict_profile_cache:
                raise FileNotFoundError(f"frozen profile cache missing: {path}")
            return self._disk_profile_cache
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as e:  # noqa: BLE001
            if self.strict_profile_cache:
                raise RuntimeError(f"cannot read frozen profile cache: {path}") from e
            logger.warning(f"[M13] 读取 profile 缓存失败, 回退到 API: {e}")
            return self._disk_profile_cache

        want = [m["name"] for m in PROBE_MODELS]
        got = payload.get("panel")
        if got != want:
            if self.strict_profile_cache:
                raise ValueError(f"profile panel mismatch: {got} != {want}")
            logger.warning(
                f"[M13] profile 缓存 panel={got} 与当前配置={want} 不一致, "
                f"忽略该缓存并回退到 API。"
            )
            return self._disk_profile_cache
        self._disk_profile_cache = payload.get("profiles", {}) or {}
        # 用 print 而不是 logger.info: 本项目没有配置 logging, root level 是
        # WARNING, logger.info 会被静默吞掉 —— 而"缓存到底有没有被加载"是必须
        # 看得见的关键确认 (看不见就分不清是真读了缓存还是悄悄回退到 API)。
        print(
            f"[M13] 已加载 profile 磁盘缓存: {len(self._disk_profile_cache)} 条 "
            f"({path})"
        )
        return self._disk_profile_cache

    def _get_fixed_demos(self, top_k: int) -> List[Demonstration]:
        """
        获取固定 demo (公平口径): 两错一对比重抽样 (select_fixed_demos),
        避免旧 B0 恰好取到仓库前 3 条全对的高质量示例。
        """
        return select_fixed_demos(self.demo_repository.demos, top_k)

    def _get_encoder(self):
        """延迟加载 M2 CLIP 编码器 (所有实验共用同一实例)。"""
        if self._encoder is None:
            from offline.m2_multimodal_encoder import MultimodalEncoder
            self._encoder = MultimodalEncoder()
        return self._encoder

    def _get_semantic_vector(self, question: Question) -> np.ndarray:
        """获取单道题目的 M2 CLIP 语义向量 (768,)。"""
        with self._semantic_cache_lock:
            cached = self._semantic_cache.get(question.qid)
            if cached is not None:
                return np.asarray(cached, dtype=np.float32)
            encoder = self._get_encoder()
            vec = np.asarray(encoder.encode([question])).flatten().astype(np.float32)
            self._semantic_cache[question.qid] = vec.tolist()
            self._write_semantic_cache()
            return vec

    def _write_semantic_cache(self) -> None:
        if not self.semantic_cache_path:
            return
        path = os.path.abspath(self.semantic_cache_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump({"cache_version": "semantic_v1", "vectors": dict(self._semantic_cache)},
                      stream, ensure_ascii=False)
            stream.write("\n")
        os.replace(tmp, path)

    def _semantic_anchor_coord(self, question: Question) -> np.ndarray:
        """Route coordinate from CLIP semantics instead of the probe profile.

        Audit F5 / 机制直接检验 §4: the routing link had no coordinate-source
        switch; feeding the SAME top-k estimator with anchor-embedding cosine
        similarity raised leave-one-out hit rate from 0.780 to 0.835.  This is the
        implementation of that switch.  It is only used when
        ``ROUTE_COORD_SOURCE`` (or ``self.route_coord_source``) is "semantic";
        the default "profile" path is untouched.
        """
        from src.online.m9_svd_mapper import estimate_svd_coordinate_from_similarity
        from offline.m7_demo_repository import cosine_similarity

        if self.anchor_embeddings is None:
            raise RuntimeError(
                "ROUTE_COORD_SOURCE='semantic' requires anchor_embeddings")
        sims = cosine_similarity(self._get_semantic_vector(question),
                                 self.anchor_embeddings)
        return estimate_svd_coordinate_from_similarity(
            sims, self.anchor_svd_coords,
            neighbor_k=self.neighbor_k, temperature=1.0)

    def _demo_query_coord(
        self,
        question: Question,
        z_route: Optional[np.ndarray],
        m9: Any,
    ) -> np.ndarray:
        """
        返回 demo 检索用的**查询侧** SVD 坐标 ẑ* (即 β 项的左操作数)。

        DEMO_COORD_SOURCE = "profile" (默认)
            复用 M8 profile → M9(top-k) 得到的坐标 —— 与模型路由用的是同一个量。
            调用方若已经算过 (B5/E-A2 走 _route_backbone_and_z), 直接传入复用;
            若没有 (B4), 在此现算一次 (会触发 3 次 probe 调用)。

        DEMO_COORD_SOURCE = "semantic"
            复现 R1 旧行为: CLIP 语义对**全部锚点**做 softmax 加权平均。
            该做法会塌缩 (‖ẑ*‖ ≈ 锚点尺度的 3%), 且与 α 项同源, 仅供回归对照。
        """
        if DEMO_COORD_SOURCE == "profile":
            if z_route is not None:
                return z_route
            profile = self._get_profile(question)
            return m9(
                profile, self.anchor_profiles, self.anchor_svd_coords,
                neighbor_k=self.neighbor_k,
            )

        if DEMO_COORD_SOURCE == "semantic":
            sem_star = self._get_semantic_vector(question)
            return self._estimate_svd_from_semantic(sem_star, m9)

        raise ValueError(
            f"未知的 DEMO_COORD_SOURCE={DEMO_COORD_SOURCE!r}; 应为 'profile' 或 'semantic'"
        )

    def _estimate_svd_from_semantic(self, sem_star: np.ndarray, m9: Any) -> np.ndarray:
        """
        [已弃用] 用 CLIP 语义对全部锚点做 softmax 加权, 估计 SVD 坐标。

        ⚠ 该实现对**全部 K 个锚点**加权。因 M6 按行中心化 (Σ_a Z_a = 0),
        近均匀平均会几乎完全相消: 实测 ‖ẑ*‖ = 0.0206 = 锚点尺度的 3.2%,
        方向两两余弦 +0.288 (近乎不相关), 留一重建 cos(ẑ, Z真值) 仅 0.151,
        路由后悔值 0.1600 (随机挑锚点为 61.5% 一致率, 该方法只有 28.0%)。

        保留仅为复现 R1 旧结果 (config.DEMO_COORD_SOURCE="semantic")。新代码一律走
        estimate_svd_coordinate_from_similarity (top-k 截断)。
        """
        from offline.m7_demo_repository import cosine_similarity, softmax

        if self.anchor_embeddings is None:
            raise RuntimeError("anchor_embeddings 未提供, 无法估计 SVD 坐标")

        sims = cosine_similarity(sem_star, self.anchor_embeddings)  # (K,)
        weights = softmax(sims / 0.5)  # tau=0.5
        z_demo = np.sum(weights[:, np.newaxis] * self.anchor_svd_coords, axis=0)  # (k,)
        return z_demo

    def _build_expert_prior(self, z_route: np.ndarray, question: Question) -> Optional[Dict]:
        """从 SVD 坐标构建 expert_prior。"""
        from src.online.m12_cantor_adapter import TASK_TO_EXPERT

        expert_type = TASK_TO_EXPERT.get(question.task_type, "VisionIQ Analyst")

        # 置信度: 基于 SVD 坐标的 L2 范数
        if hasattr(z_route, "__len__"):
            confidence = min(0.95, 0.5 + np.linalg.norm(z_route) * 0.2)
        else:
            confidence = 0.7

        return {
            "expert_type": expert_type,
            "confidence": float(confidence),
        }

    def _build_profile_from_anchors(self, anchor_ids: List[int]) -> Profile:
        """
        从锚点 profiles 聚合出一个**合成 profile** (B1 基线用: 该题没有直接 profile,
        改用离它最近的一批锚点的 profile 代替)。

        2026-09-14 修正: 旧实现里 `confidences` 取 `profiles[0]` 单个锚点的值,
        而 `agreement`/`entropy`/`visual_ground` 取**一批**锚点的均值 —— 同一个特征
        向量里 dim1/dim2 来自一个锚点、dim3/dim4/dim6 来自另一批, 对应不到任何
        真实情况。现在所有维度都来自同一批锚点的均值。
        另外 `anchor_ids` 为空时旧实现返回 `format_stable=True` —— 一个凭空捏造的、
        指向"一切正常"的特征点; 现在明确返回"全部无效"。

        已知近似: `answers` 无法跨不同题目合并, 仍取第一个锚点的值; 它不参与
        M9._profile_to_vector 的 4 维 (mean conf / std conf / agreement / n_valid),
        只影响可读性与 M13 里对 answers 的引用。
        """
        profiles = []
        for idx in anchor_ids:
            if 0 <= idx < len(self.anchor_profiles):
                profiles.append(self.anchor_profiles[idx])

        if not profiles:
            n = len(PROBE_MODELS) if PROBE_MODELS else 0
            return {
                "confidences": [0.0] * n,
                "answers": [""] * n,
                "agreement": 0.0,
                "entropy": 0.0,
                "format_stable": False,
                "visual_ground": 0.0,
                "cost_per_model": [0.0] * n,
                "slot_ok": [False] * n,
                "n_valid": 0,
            }

        n = len(profiles)
        n_slot = len(profiles[0].get("confidences", []))
        # 逐槽平均置信度 (全部维度同源)
        confidences = [
            float(np.mean([p.get("confidences", [0.0] * n_slot)[i]
                           if i < len(p.get("confidences", [])) else 0.0
                           for p in profiles]))
            for i in range(n_slot)
        ]
        # 逐槽平均有效性 → 过半即算有效
        slot_ok = []
        for i in range(n_slot):
            frac = float(np.mean([
                bool(p.get("slot_ok", [True] * n_slot)[i])
                if i < len(p.get("slot_ok", [])) else True
                for p in profiles
            ]))
            slot_ok.append(frac >= 0.5)
        n_valid = int(sum(slot_ok))

        return {
            "confidences": confidences,
            "answers": list(profiles[0].get("answers", [])),
            "agreement": float(np.mean([p.get("agreement", 0.0) for p in profiles])),
            "entropy": float(np.mean([p.get("entropy", 0.0) for p in profiles])),
            "format_stable": all(slot_ok),
            "visual_ground": float(np.mean([p.get("visual_ground", 0.0) for p in profiles])),
            "cost_per_model": list(profiles[0].get("cost_per_model", [])),
            "slot_ok": slot_ok,
            "n_valid": n_valid,
        }

    # ------------------------------------------------------------------
    # 保存 & 加载
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Trace sidecar (storage contract, 2026-10-05)
    # ------------------------------------------------------------------

    def _sidecar(self) -> Optional[TraceSidecar]:
        """Lazily create the sidecar for this run (None when disabled)."""
        # getattr: runners built outside __init__ (tests, legacy callers) must
        # degrade to the previous behaviour instead of raising AttributeError.
        if not getattr(self, "enable_trace_sidecar", False):
            return None
        if self._trace_sidecar is None:
            with self._trace_sidecar_lock:
                if self._trace_sidecar is None:
                    self._trace_sidecar = TraceSidecar(
                        run_dir=getattr(self, "_sidecar_output_dir", self.output_dir),
                        experiment_id=self.run_id or "adhoc",
                    )
                    self._register_static_demo_facts(self._trace_sidecar)
        return self._trace_sidecar

    def _register_static_demo_facts(self, sidecar: TraceSidecar) -> None:
        """Store demo-level static facts ONCE (never per question)."""
        repo = (getattr(self, "_sidecar_demo_repository", None)
                or getattr(self, "demo_repository", None))
        if repo is None:
            return
        quality = repo.get_quality_scores()
        for i, demo in enumerate(repo.demos):
            sidecar.register_demo_static(
                demo.drid,
                bool(demo.metadata.get("eligible_for_retrieval", demo.trace is not None)),
                float(quality[i]) if i < len(quality) else 0.0,
            )
            for model_name, value in (demo.model_affinity or {}).items():
                sidecar.register_compatibility(model_name, demo.drid, float(value))

    def _record_candidate_demos(self, qid: str, arm: str, model_id: Optional[str],
                                breakdown: Any) -> int:
        """Feed one question's full candidate breakdown into the sidecar."""
        sidecar = self._sidecar()
        if sidecar is None or not breakdown:
            return 0
        with self._trace_sidecar_lock:
            sidecar.add_candidate_rows(qid, arm, model_id or "", breakdown)
        return sum(len(r.get("candidates", [])) for r in breakdown)

    def _record_question_trace(self, qid: str, arm: str, selected_model: Optional[str],
                               selected_demo_ids: List[str], candidate_count: int) -> None:
        sidecar = self._sidecar()
        if sidecar is None:
            return
        with self._trace_sidecar_lock:
            sidecar.add_question({
                "qid": qid,
                "arm": arm,
                "selected_model": selected_model,
                "selected_demo_ids": list(selected_demo_ids or []),
                "candidate_count": int(candidate_count),
                "candidate_scores_ref": {
                    "file": "candidate_shared+candidate_arm_scores",
                    "qid": qid,
                    "arm": arm,
                },
            })

    def _flush_trace_sidecar(self) -> None:
        sidecar = self._trace_sidecar
        if sidecar is None:
            return
        summary = sidecar.flush({
            "host_id": self.host_id,
            "n_test_questions": len(self.test_questions),
        })
        # A resumed run keeps old candidate artifacts and writes a separate
        # sidecar attempt, so partial candidate rows are never overwritten.
        index_path = os.path.join(self.output_dir, "sidecar_sources.json")
        previous = []
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as stream:
                previous = json.load(stream).get("directories", [])
        directory = getattr(self, "_sidecar_output_dir", self.output_dir)
        if directory not in previous:
            previous.append(directory)
        with open(index_path + ".tmp", "w", encoding="utf-8") as stream:
            json.dump({"directories": previous}, stream, ensure_ascii=False, indent=2)
        os.replace(index_path + ".tmp", index_path)
        logger.warning(
            "[M13] trace sidecar flushed (%s backend): %s",
            summary.get("storage", {}).get("backend"), directory,
        )

    def _save_results(self, results: Dict[str, Dict[str, Any]]) -> None:
        """保存实验结果到 JSON 文件。"""
        serializable: Dict[str, Any] = {}
        for label, data in results.items():
            serializable[label] = {
                "predictions": data.get("predictions", []),
                "ground_truths": data.get("ground_truths", []),
                "routing_logs": data.get("routing_logs", []),
                "cantor_traces": data.get("cantor_traces", []),
                "accuracy": data.get("accuracy", 0.0),
            }

        results_path = os.path.join(self.output_dir, "experiment_results.json")
        with open(results_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
        os.replace(results_path + ".tmp", results_path)
        logger.info(f"实验结果已保存至: {results_path}")

    def load_results(self) -> Dict[str, Dict[str, Any]]:
        """从 JSON 文件加载实验结果。"""
        results_path = os.path.join(self.output_dir, "experiment_results.json")
        if not os.path.exists(results_path):
            raise FileNotFoundError(f"实验结果文件不存在: {results_path}")

        with open(results_path, "r", encoding="utf-8") as f:
            return json.load(f)

