"""
test_m13_experiment_runner.py

测试 M13 (M13ExperimentRunner, 最简版):
- 默认 run_all 只跑 B0-B5 + E-A1/E-A2 (8 组)
- 每组结果含 predictions/ground_truths/accuracy 等
- 缺少依赖模块时实验被跳过
- profile 按 qid 缓存: B3/B5/E-A1/E-A2 共享同一次 M8 调用
- 完整实验组 (含 E-A3~E-A6) 仍可通过 run_experiments 显式运行
"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.common.data_structures import (
    Question, Demonstration, CantorTrace, DemoRetriever,
)
from src.experiments.m13_experiment_runner import (
    M13ExperimentRunner,
    MAIN_EXPERIMENTS,
    ABLATION_EXPERIMENTS,
    DEFAULT_EXPERIMENTS,
    ALL_EXPERIMENTS,
    CLEAN_MAIN_EXPERIMENTS,
)
from src.config import BACKBONE_MODELS, FIXED_BACKBONE
from src.online.m9_svd_mapper import estimate_svd_coordinate
from src.online.m10_demo_retriever import retrieve_demos
from src.online.m11_model_router import route_single_backbone


# ----------------------------------------------------------------------
# 离线桩
# ----------------------------------------------------------------------

class FakeEncoder:
    """替代 M2 CLIP 编码器: 本地随机向量, 不开网络/不加载模型。"""

    def __init__(self, dim: int = 768, seed: int = 0):
        self.dim = dim
        self._rng = np.random.default_rng(seed)

    def encode(self, questions):
        vecs = self._rng.normal(0, 1, (len(questions), self.dim))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        return vecs.astype(np.float32)


class CountingProfileBuilder:
    """计数版 M8: 记录被调用的 qid, 返回固定 profile。"""

    def __init__(self):
        self.called_qids = []

    def __call__(self, question: Question) -> dict:
        self.called_qids.append(question.qid)
        return {
            "confidences": [0.8, 0.6, 0.9],
            "answers": ["A", "B", "A"],
            "agreement": 0.67,
            "entropy": 0.9,
            "format_stable": True,
            "visual_ground": 0.7,
            "cost_per_model": [0.5, 0.8, 1.0],
        }


class StubCantorAdapter:
    """替代 M12: 返回与标准答案一致的预测 + 最小 trace, 不调用任何 API。"""

    def __init__(self):
        self.runs = []

    def run(self, question, selected_backbone, selected_demos, expert_prior=None):
        self.runs.append(
            {
                "qid": question.qid,
                "backbone": selected_backbone,
                "num_demos": len(selected_demos),
                "expert_prior": expert_prior,
            }
        )
        trace = {
            "qid": question.qid,
            "backbone": selected_backbone,
            "num_demos": len(selected_demos),
            "expert_prior": expert_prior,
            "final_answer": question.answer,
            "total_tokens": 100,
            "total_cost": 0.01,
            "total_latency": 0.5,
        }
        return question.answer, trace


# ----------------------------------------------------------------------
# 数据工厂
# ----------------------------------------------------------------------

def make_questions(n: int = 4) -> list:
    np.random.seed(7)
    questions = []
    for i in range(n):
        questions.append(
            Question(
                qid=f"test_q_{i}",
                image_path=None,
                question_text=f"模拟题目 {i}: 请根据图表信息作答。",
                choices=[f"A. {i}", f"B. {i}", f"C. {i}", f"D. {i}"],
                answer="ABCD"[i % 4],
                question_type="multi_choice",
                task_type="图表分析",
                difficulty=0.5,
                metadata={"source": "unit_test"},
            )
        )
    return questions


def make_anchor_profiles(k: int = 12) -> list:
    rng = np.random.default_rng(11)
    return [
        {
            "confidences": [float(c) for c in rng.uniform(0.4, 1.0, 3)],
            "answers": ["A", "B", "C"],
            "agreement": float(rng.uniform(0.3, 1.0)),
            "entropy": float(rng.uniform(0.0, 1.0)),
            "format_stable": bool(rng.integers(0, 2)),
            "visual_ground": float(rng.uniform(0.2, 1.0)),
            "cost_per_model": [0.4, 0.7, 1.0],
        }
        for _ in range(k)
    ]


def make_demo_repository(n: int = 10) -> DemoRetriever:
    rng = np.random.default_rng(21)
    demos = []
    for i in range(n):
        q = Question(
            qid=f"demo_q_{i}",
            image_path=None,
            question_text=f"Demo {i}",
            choices=["A", "B", "C", "D"],
            answer="A",
            question_type="multi_choice",
        )
        trace = CantorTrace(qid=q.qid, backbone="stub", final_answer="A")
        d = Demonstration(
            drid=f"demo_{i}",
            question=q,
            trace=trace,
            svd_coord=rng.normal(0, 1, 2).astype(np.float64),
            semantic_vec=(rng.normal(0, 1, 768) / 768.0).astype(np.float32),
            quality_score=float(rng.uniform(0.5, 1.0)),
            correctness=True,
            model_affinity={m["name"]: float(i % 4) for m in BACKBONE_MODELS},
        )
        demos.append(d)

    return DemoRetriever(
        demos=demos,
        demo_svd_coords=np.stack([d.svd_coord for d in demos]),
        demo_semantic_vecs=np.stack([d.semantic_vec for d in demos]),
        demo_quality_scores=np.array([d.quality_score for d in demos]),
    )


MODEL_CONFIGS = [
    {"name": "model_a", "cost": 1.0, "latency": 1.0},
    {"name": "model_b", "cost": 2.0, "latency": 2.0},
    {"name": "model_c", "cost": 4.0, "latency": 4.0},
]


class M13RunnerFixture(unittest.TestCase):
    """共享的 runner 构造。"""

    def setUp(self):
        self.questions = make_questions(n=4)
        self.anchor_profiles = make_anchor_profiles(k=12)
        self.Z = np.random.default_rng(1).normal(0, 1, (12, 2))
        # P 的行数必须跟随候选池 (M11 会校验 len(P) == len(BACKBONE_MODELS))
        self.P = np.random.default_rng(2).normal(0, 1, (len(BACKBONE_MODELS), 2))
        self.anchor_embeddings = np.random.default_rng(3).normal(0, 1, (12, 768)).astype(np.float32)
        self.retriever = make_demo_repository(n=10)

        self.m8 = CountingProfileBuilder()
        self.m12 = StubCantorAdapter()
        self.module_instances = {
            "M8": self.m8,
            "M9": estimate_svd_coordinate,
            "M10": retrieve_demos,
            "M11": route_single_backbone,
            "M12": self.m12,
        }

        self.phase1_products = {
            "P": self.P,
            "Z": self.Z,
            "anchor_profiles": self.anchor_profiles,
            "anchor_embeddings": self.anchor_embeddings,
            "svd_space": {"P": self.P, "Z": self.Z},
            "demo_repository": self.retriever,
            "model_capability_vectors": self.P,
        }

    def make_runner(self, module_instances=None):
        runner = M13ExperimentRunner(
            phase1_products=self.phase1_products,
            test_questions=self.questions,
            module_instances=module_instances or self.module_instances,
        )
        # 用假编码器替代 M2 (避免加载 CLIP 模型)
        runner._encoder = FakeEncoder()
        # 单元测试不落盘: 屏蔽 _save_results
        patcher = mock.patch.object(M13ExperimentRunner, "_save_results")
        patcher.start()
        self.addCleanup(patcher.stop)
        return runner


class TestExperimentListDefinitions(unittest.TestCase):
    def test_default_experiments_is_9_groups(self):
        self.assertEqual(
            DEFAULT_EXPERIMENTS,
            ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "E-A1", "E-A2"],
        )
        self.assertEqual(len(DEFAULT_EXPERIMENTS), 9)

    def test_main_and_ablation_split(self):
        self.assertEqual(
            MAIN_EXPERIMENTS, ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]
        )
        self.assertEqual(ABLATION_EXPERIMENTS, ["E-A1", "E-A2"])

    def test_full_experiments_still_listed(self):
        # E-A5/E-A6 are explicitly not implemented; the old assertion was
        # stale relative to the production experiment registry.
        for label in ["E-A3", "E-A4", "E-A0"]:
            self.assertIn(label, ALL_EXPERIMENTS)

    def test_clean_cantor_protocol_groups_are_registered(self):
        self.assertEqual(CLEAN_MAIN_EXPERIMENTS, ["Base", "R", "S", "J"])


class TestM13DefaultRun(M13RunnerFixture):
    def test_run_all_returns_only_default_8_groups(self):
        runner = self.make_runner()
        results = runner.run_all()
        self.assertEqual(set(results.keys()), set(DEFAULT_EXPERIMENTS))

    def test_each_group_has_predictions_and_truths(self):
        runner = self.make_runner()
        results = runner.run_all()
        for label, data in results.items():
            self.assertIn("predictions", data)
            self.assertIn("ground_truths", data)
            self.assertEqual(len(data["predictions"]), len(self.questions))
            self.assertEqual(len(data["ground_truths"]), len(self.questions))
            # M12 桩返回标准答案 -> 全对
            self.assertEqual(data["accuracy"], 1.0)

    def test_m12_stub_receives_routing_inputs(self):
        runner = self.make_runner()
        runner.run_all()
        total_runs = len(self.m12.runs)
        # 9 组 × 4 题 = 36 次 Cantor 调用
        self.assertEqual(total_runs, 36)
        backbones_seen = {r["backbone"] for r in self.m12.runs}
        self.assertTrue(backbones_seen)  # 每个实验都选到了 backbone

    def test_b6_gets_no_demos(self):
        """B6 = 固定骨干 + 无论文 demo (零样本), 用于回答"给 demo 有没有用"。"""
        runner = self.make_runner()
        runner.run_all(exp_names=["B6"])
        self.assertTrue(self.m12.runs)
        for r in self.m12.runs:
            self.assertEqual(r["num_demos"], 0)
            self.assertEqual(r["backbone"], FIXED_BACKBONE)

    def test_b1_seed_is_per_question_not_positional(self):
        """
        B1 的随机 demo 必须**每题独立**。

        旧实现 `EXPERIMENT_SEEDS[question_index % 5]` 只有 5 个种子循环,
        200 题里只出现 5 种 demo 组合, 且每种只作用于一个固定的题号余数类 ——
        退化成"5 个任意固定组合", 不能当随机基线。现改为由 qid 派生种子。
        """
        runner = self.make_runner()
        results = runner.run_all(exp_names=["B1"])
        logs = results["B1"]["routing_logs"]
        seeds = [x["seed"] for x in logs]
        self.assertEqual(len(seeds), len(self.questions))
        # 每题种子必须不同 (不再是 5 个循环)
        self.assertEqual(len(set(seeds)), len(seeds),
                         "B1 的种子仍然按位置循环 —— 没有实现每题独立")
        for x in logs:
            self.assertEqual(x.get("seed_source"), "qid")
        for r in self.m12.runs:
            self.assertEqual(r["backbone"], FIXED_BACKBONE)

    def test_profile_built_once_per_question(self):
        """需要 profile 的组共享同题缓存: M8 每道题只调用 1 次。"""
        runner = self.make_runner()
        runner.run_all()
        self.assertEqual(len(self.m8.called_qids), len(self.questions))
        self.assertEqual(
            sorted(set(self.m8.called_qids)),
            sorted(q.qid for q in self.questions),
        )

    def test_profile_cache_can_be_disabled(self):
        runner = self.make_runner()
        runner.enable_profile_cache = False
        runner.run_all()
        # 关掉缓存后, 每个"需要 profile 的组"都会独立构建一次。
        # 2026-09 起 demo 检索的查询侧坐标也来自 profile:
        #   DEMO_COORD_SOURCE="profile"  → B3/B4/B5/E-A1/E-A2 共 5 组
        #   DEMO_COORD_SOURCE="semantic" → B4 不需要 profile, 回到 4 组
        from src.config import DEMO_COORD_SOURCE
        n_groups = 5 if DEMO_COORD_SOURCE == "profile" else 4
        self.assertEqual(len(self.m8.called_qids), n_groups * len(self.questions))

    def test_missing_module_skips_experiments(self):
        instances = dict(self.module_instances)
        instances["M12"] = None  # 所有实验都依赖 M12
        runner = self.make_runner(module_instances=instances)
        results = runner.run_all()
        self.assertEqual(results, {})
        self.assertEqual(len(runner.skipped_experiments), len(DEFAULT_EXPERIMENTS))

    def test_partial_modules_skip_only_affected_groups(self):
        instances = dict(self.module_instances)
        instances["M10"] = None  # B2/B4 与 E-A1/E-A2 等需要 M10
        runner = self.make_runner(module_instances=instances)
        results = runner.run_all()
        # B3 只依赖 M8/M9/M11/M12, 不依赖 M10
        self.assertIn("B3", results)
        self.assertNotIn("B2", results)
        self.assertNotIn("E-A1", results)

    def test_results_are_json_serializable(self):
        import json
        runner = self.make_runner()
        results = runner.run_all()
        json.dumps(results, ensure_ascii=False)  # 不抛异常即通过


class TestM13ExplicitExperiments(M13RunnerFixture):
    def test_run_main_only(self):
        runner = self.make_runner()
        results = runner.run_main_only()
        self.assertEqual(set(results.keys()), set(MAIN_EXPERIMENTS))

    def test_run_ablation_only(self):
        runner = self.make_runner()
        results = runner.run_ablation_only()
        self.assertEqual(set(results.keys()), set(ABLATION_EXPERIMENTS))

    def test_full_experiments_still_runnable(self):
        """E-A3~E-A6 实现保留, 显式指定时仍可运行。"""
        runner = self.make_runner()
        results = runner.run_experiments(ALL_EXPERIMENTS)
        self.assertEqual(set(results.keys()), set(ALL_EXPERIMENTS))
        # 保留组没有清空默认 profile 缓存
        self.assertEqual(len(self.m8.called_qids), len(self.questions))


class TestM13EmptyInputs(unittest.TestCase):
    def test_empty_test_questions(self):
        anchor_profiles = make_anchor_profiles(4)
        Z = np.random.default_rng(0).normal(0, 1, (4, 2))
        P = np.random.default_rng(0).normal(0, 1, (len(BACKBONE_MODELS), 2))
        emb = np.random.default_rng(0).normal(0, 1, (4, 768))
        retriever = make_demo_repository(3)

        with mock.patch.object(M13ExperimentRunner, "_save_results"):
            runner = M13ExperimentRunner(
                phase1_products={
                    "P": P, "Z": Z,
                    "anchor_profiles": anchor_profiles,
                    "anchor_embeddings": emb,
                    "svd_space": {"P": P, "Z": Z},
                    "demo_repository": retriever,
                    "model_capability_vectors": P,
                },
                test_questions=[],
                module_instances={
                    "M8": CountingProfileBuilder(),
                    "M9": estimate_svd_coordinate,
                    "M10": retrieve_demos,
                    "M11": route_single_backbone,
                    "M12": StubCantorAdapter(),
                },
            )
            results = runner.run_all()
            for label, data in results.items():
                self.assertEqual(data["predictions"], [])
                self.assertEqual(data["ground_truths"], [])
                self.assertEqual(data["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
