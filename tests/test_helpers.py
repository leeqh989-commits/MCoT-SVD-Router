"""
共享的模拟数据工厂函数

用于各测试脚本创建标准化的模拟数据，所有数据在模拟模式下生成。
"""
import numpy as np
from typing import List, Dict

from src.common.data_structures import Question, Demonstration, DemoRetriever, CantorTrace


def create_mock_questions(n: int = 10) -> List[Question]:
    """
    创建 N 个模拟 Question 对象。

    Args:
        n: 题目数量，默认 10。

    Returns:
        List[Question]: 模拟题目列表。
    """
    np.random.seed(42)
    task_types = ["OCR提取", "图表分析", "空间推理", "数学推导", "视觉常识", "科学推理"]
    questions = []
    for i in range(n):
        q = Question(
            qid=f"mock_q_{i}",
            image_path=None,
            question_text=f"模拟题目 {i}: 请根据图表信息回答以下问题。",
            choices=[f"选项A_{i}", f"选项B_{i}", f"选项C_{i}", f"选项D_{i}"],
            answer=f"选项A_{i}",
            question_type="multi_choice",
            task_type=task_types[i % len(task_types)],
            domain="science",
            difficulty=round(np.random.uniform(0.2, 0.9), 2),
            metadata={"source": "mock", "index": i},
        )
        questions.append(q)
    return questions


def create_mock_anchor_profiles(k: int = 200) -> List[Dict]:
    """
    创建 K 个模拟锚点 Profile。

    每个 profile 包含 confidences, answers, agreement, entropy,
    format_stable, visual_ground, cost_per_model 等字段。

    Args:
        k: 锚点数量，默认 200。

    Returns:
        List[Dict]: 锚点 Profile 列表。
    """
    np.random.seed(123)
    profiles = []
    answer_pool = ["A", "B", "C", "D"]
    for i in range(k):
        # 模拟 3 个 probe 模型的置信度和答案
        n_probes = 3
        confidences = [round(np.random.uniform(0.4, 1.0), 3) for _ in range(n_probes)]
        answers = [answer_pool[np.random.randint(0, 4)] for _ in range(n_probes)]

        # 多数答案占比
        from collections import Counter
        most_common_count = Counter(answers).most_common(1)[0][1]
        agreement = round(most_common_count / n_probes, 3)

        # 答案分布熵
        counts = np.array([answers.count(a) for a in answer_pool])
        probs = counts / n_probes
        probs = probs[probs > 0]
        entropy = round(float(-np.sum(probs * np.log(probs))), 3)

        profile = {
            "confidences": confidences,
            "answers": answers,
            "agreement": agreement,
            "entropy": entropy,
            "format_stable": np.random.random() > 0.1,
            "visual_ground": round(np.random.uniform(0.3, 1.0), 3),
            "cost_per_model": [round(np.random.uniform(0.1, 1.0), 3) for _ in range(n_probes)],
        }
        profiles.append(profile)
    return profiles


def create_mock_demo_repository(n: int = 50) -> DemoRetriever:
    """
    创建包含 N 个模拟 Demonstration 的 DemoRetriever 对象。

    Args:
        n: Demo 数量，默认 50。

    Returns:
        DemoRetriever: 包含模拟 demo 及其向量表示的检索器。
    """
    np.random.seed(77)
    rng = np.random.RandomState(77)
    task_types = ["OCR提取", "图表分析", "空间推理", "数学推导", "视觉常识", "科学推理"]

    demos: List[Demonstration] = []

    for i in range(n):
        q = Question(
            qid=f"demo_q_{i}",
            image_path=None,
            question_text=f"Demo 训练题 {i}: 请分析科学现象并作答。",
            choices=["A. 选项1", "B. 选项2", "C. 选项3", "D. 选项4"],
            answer="A. 选项1",
            question_type="multi_choice",
            task_type=task_types[i % len(task_types)],
            difficulty=round(rng.uniform(0.3, 0.9), 2),
        )

        # 标准 4 阶段 Cantor 轨迹
        trace = CantorTrace(
            qid=q.qid,
            backbone="mock_backbone",
            num_demos=0,
            decision_rationale=f"[模拟] Demo {i} 决策理由",
            sub_tasks=[("专家A", f"[模拟] Demo {i} 子任务")],
            expert_answers={"专家A": f"[模拟] Demo {i} 专家回答"},
            supplementary_information=f"[模拟] Demo {i} 汇总",
            final_answer="A. 选项1",
        )

        # 向量表示
        svd_coord = rng.randn(5).astype(np.float32)
        semantic_vec = rng.randn(768).astype(np.float32)
        semantic_vec = semantic_vec / (np.linalg.norm(semantic_vec) + 1e-12)

        d = Demonstration(
            drid=f"demo_{i}",
            question=q,
            trace=trace,
            svd_coord=svd_coord,
            semantic_vec=semantic_vec,
            quality_score=round(rng.uniform(0.5, 1.0), 3),
            correctness=(rng.random() > 0.3),
            nearest_anchor_id=f"anchor_{i % 200}",
            model_affinity={f"model_{j}": round(rng.uniform(0.3, 1.0), 3) for j in range(10)},
            metadata={"simulated": True, "index": i},
        )
        demos.append(d)

    return DemoRetriever(
        demos=demos,
        demo_svd_coords=np.stack([d.svd_coord for d in demos]),
        demo_semantic_vecs=np.stack([d.semantic_vec for d in demos]),
        demo_quality_scores=np.array([d.quality_score for d in demos]),
    )
