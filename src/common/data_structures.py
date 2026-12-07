"""
核心数据结构定义
包含: Question, Demonstration, Profile, DemoRetriever
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import re
import numpy as np


# 旧版 6 字段 Demo JSON 的顶层字段 (迁移为 CantorTrace 用)
_LEGACY_TRACE_FIELDS = (
    "image_summary",
    "principle_analysis",
    "module_selection",
    "assigned_expert_tasks",
    "expert_answers",
    "final_answer",
)

_LEGACY_EXPERT_RE = re.compile(
    r"(TextIntel Extractor|ObjectQuant Locator|VisionIQ Analyst|ChartSense Expert):\s*(.+)"
)


@dataclass
class Question:
    """统一格式的题目数据结构"""
    qid: str                           # 唯一ID, 如 "scienceqa_1"
    image_path: Optional[str]           # 图片绝对路径
    question_text: str                  # 题目文本 (含hint/query)
    choices: List[str]                  # 选项列表, free_form时为空
    answer: str                         # 标准答案
    question_type: str                  # "multi_choice" | "free_form"
    task_type: str = "unknown"          # 题型: OCR/图表分析/数学推导/空间推理/科学推理/视觉常识
    domain: str = "general"             # 领域
    difficulty: float = 0.5             # 难度 0~1
    metadata: Dict = field(default_factory=dict)  # 原始数据保留

    def to_dict(self) -> Dict:
        return {
            "qid": self.qid,
            "image_path": self.image_path,
            "question_text": self.question_text,
            "choices": self.choices,
            "answer": self.answer,
            "question_type": self.question_type,
            "task_type": self.task_type,
            "domain": self.domain,
            "difficulty": self.difficulty,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "Question":
        return cls(
            qid=d["qid"],
            image_path=d.get("image_path"),
            question_text=d["question_text"],
            choices=d.get("choices", []),
            answer=d["answer"],
            question_type=d.get("question_type", "multi_choice"),
            task_type=d.get("task_type", "unknown"),
            domain=d.get("domain", "general"),
            difficulty=d.get("difficulty", 0.5),
            metadata=d.get("metadata", {}),
        )


@dataclass
class CantorTrace:
    """传统 Cantor 4 阶段推理追踪 (共享引擎的标准输出)

    M7 构建 demo 仓库和 M12 在线推理共用同一份 trace 结构:
      阶段1 Decision Generation → image_summary + principle_analysis
                                  + decision_rationale + sub_tasks
      阶段2 Expert Execution     → expert_answers
      阶段3 Summary              → supplementary_information
      阶段4 Final Synthesis      → final_answer
    """
    qid: str = ""                            # 题目 ID
    backbone: str = ""                       # 实际调用的 backbone
    num_demos: int = 0                       # 本次推理注入的 demo 数
    expert_prior: Optional[Dict] = None      # SVD 专家先验
    image_summary: str = ""                  # 阶段1 富化: 图片关键内容摘要
    principle_analysis: str = ""             # 阶段1 富化: 解题所需原理/概念分析
    decision_rationale: str = ""             # 阶段1: 决策理由 (模块选择 + 理由)
    sub_tasks: List[Tuple[str, str]] = field(default_factory=list)  # 阶段1: [(expert, task), ...]
    expert_answers: Dict[str, str] = field(default_factory=dict)    # 阶段2: {expert: answer}
    supplementary_information: str = ""      # 阶段3: 汇总文本 (纯代码)
    final_answer: str = ""                   # 阶段4: 最终答案
    total_tokens: int = 0                    # 元数据
    total_cost: float = 0.0                  # 元数据
    total_latency: float = 0.0               # 元数据
    decision_demo_count: int = 0
    expert_demo_hits: int = 0
    synthesis_demo_count: int = 0
    selected_demo_ids: List[str] = field(default_factory=list)
    demo_format: str = "full_image_decision_trace"
    stage_calls: Dict[str, int] = field(default_factory=dict)
    stage_tokens: Dict[str, int] = field(default_factory=dict)
    stage_cost: Dict[str, float] = field(default_factory=dict)
    stage_latency: Dict[str, float] = field(default_factory=dict)
    stage_errors: Dict[str, int] = field(default_factory=dict)
    retry_count: int = 0
    requested_demo_count: int = 0
    decision_injected_demo_ids: List[str] = field(default_factory=list)
    expert_injected_demo_ids: List[str] = field(default_factory=list)
    synthesis_injected_demo_ids: List[str] = field(default_factory=list)
    demo_image_injected: bool = False
    demo_injection_mode: str = "decision_only"
    demo_truncation_occurred: bool = False
    demo_truncation_reason: Optional[str] = None
    synthesis_finish_reasons: List[Optional[str]] = field(default_factory=list)
    synthesis_empty_retries: int = 0
    synthesis_answer_source: str = "synthesis"

    def to_dict(self) -> Dict:
        """序列化为可 JSON 存储的字典。"""
        return {
            "qid": self.qid,
            "backbone": self.backbone,
            "num_demos": self.num_demos,
            "expert_prior": self.expert_prior,
            "image_summary": self.image_summary,
            "principle_analysis": self.principle_analysis,
            "decision_rationale": self.decision_rationale,
            "sub_tasks": [list(st) for st in self.sub_tasks],
            "expert_answers": self.expert_answers,
            "supplementary_information": self.supplementary_information,
            "final_answer": self.final_answer,
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost,
            "total_latency": self.total_latency,
            "decision_demo_count": self.decision_demo_count,
            "expert_demo_hits": self.expert_demo_hits,
            "synthesis_demo_count": self.synthesis_demo_count,
            "selected_demo_ids": self.selected_demo_ids,
            "demo_format": self.demo_format,
            "stage_calls": self.stage_calls,
            "stage_tokens": self.stage_tokens,
            "stage_cost": self.stage_cost,
            "stage_latency": self.stage_latency,
            "stage_errors": self.stage_errors,
            "retry_count": self.retry_count,
            "requested_demo_count": self.requested_demo_count,
            "decision_injected_demo_ids": self.decision_injected_demo_ids,
            "expert_injected_demo_ids": self.expert_injected_demo_ids,
            "synthesis_injected_demo_ids": self.synthesis_injected_demo_ids,
            "demo_image_injected": self.demo_image_injected,
            "demo_injection_mode": self.demo_injection_mode,
            "demo_truncation_occurred": self.demo_truncation_occurred,
            "demo_truncation_reason": self.demo_truncation_reason,
            "synthesis_finish_reasons": self.synthesis_finish_reasons,
            "synthesis_empty_retries": self.synthesis_empty_retries,
            "synthesis_answer_source": self.synthesis_answer_source,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CantorTrace":
        return cls(
            qid=d.get("qid", ""),
            backbone=d.get("backbone", ""),
            num_demos=d.get("num_demos", 0),
            expert_prior=d.get("expert_prior"),
            image_summary=d.get("image_summary", ""),
            principle_analysis=d.get("principle_analysis", ""),
            decision_rationale=d.get("decision_rationale", ""),
            sub_tasks=[tuple(st) for st in d.get("sub_tasks", [])],
            expert_answers=d.get("expert_answers", {}),
            supplementary_information=d.get("supplementary_information", ""),
            final_answer=d.get("final_answer", ""),
            total_tokens=d.get("total_tokens", 0),
            total_cost=d.get("total_cost", 0.0),
            total_latency=d.get("total_latency", 0.0),
            decision_demo_count=d.get("decision_demo_count", 0),
            expert_demo_hits=d.get("expert_demo_hits", 0),
            synthesis_demo_count=d.get("synthesis_demo_count", 0),
            selected_demo_ids=d.get("selected_demo_ids", []),
            demo_format=d.get("demo_format", "full_image_decision_trace"),
            stage_calls=d.get("stage_calls", {}),
            stage_tokens=d.get("stage_tokens", {}),
            stage_cost=d.get("stage_cost", {}),
            stage_latency=d.get("stage_latency", {}),
            stage_errors=d.get("stage_errors", {}),
            retry_count=d.get("retry_count", 0),
            requested_demo_count=d.get("requested_demo_count", d.get("num_demos", 0)),
            decision_injected_demo_ids=d.get("decision_injected_demo_ids", []),
            expert_injected_demo_ids=d.get("expert_injected_demo_ids", []),
            synthesis_injected_demo_ids=d.get("synthesis_injected_demo_ids", []),
            demo_image_injected=d.get("demo_image_injected", False),
            demo_injection_mode=d.get("demo_injection_mode", "decision_only"),
            demo_truncation_occurred=d.get("demo_truncation_occurred", False),
            demo_truncation_reason=d.get("demo_truncation_reason"),
            synthesis_finish_reasons=d.get("synthesis_finish_reasons", []),
            synthesis_empty_retries=d.get("synthesis_empty_retries", 0),
            synthesis_answer_source=d.get("synthesis_answer_source", "synthesis"),
        )


@dataclass
class Demonstration:
    """Demo 示例数据结构 (完整 Cantor 决策轨迹 + 向量表示)"""
    drid: str                           # Demo ID
    question: Question                  # 题目信息 (含原题图像路径、问题文本、答案)
    trace: Optional[CantorTrace] = None # 完整 Cantor 4 阶段决策轨迹

    # === 向量表示 (用于检索相似度计算) ===
    svd_coord: Optional[np.ndarray] = None      # SVD 坐标 z_r, (k,)
    semantic_vec: Optional[np.ndarray] = None   # 多模态语义向量 sem_r, (768,)

    # === 质量与适配信息 ===
    quality_score: float = 0.0          # 该 demo 的质量分 (0~1)
    correctness: bool = False           # final_answer 是否正确
    nearest_anchor_id: str = ""         # 最近的锚点题目 ID

    # === 模型适配信息 ===
    model_affinity: Dict[str, float] = field(default_factory=dict)
    # 各 backbone 对该 demo 的适配度, affinity[l] = dot(P[l,:], z_r)

    # === 元数据 ===
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """序列化为可 JSON 存储的格式 (排除 numpy 数组)"""
        return {
            "drid": self.drid,
            "question": self.question.to_dict(),
            "trace": self.trace.to_dict() if self.trace else None,
            "quality_score": self.quality_score,
            "correctness": self.correctness,
            "nearest_anchor_id": self.nearest_anchor_id,
            "model_affinity": self.model_affinity,
            "metadata": self.metadata,
        }

    @classmethod
    def _trace_from_legacy(cls, d: Dict) -> "CantorTrace":
        """把旧版 6 字段 Demo JSON 迁移为标准 CantorTrace（含富化字段）。"""
        assigned = d.get("assigned_expert_tasks") or ""
        lines = assigned if isinstance(assigned, list) else str(assigned).splitlines()

        sub_tasks: List[Tuple[str, str]] = []
        for line in lines:
            if isinstance(line, (list, tuple)) and len(line) == 2:
                sub_tasks.append((str(line[0]), str(line[1])))
                continue
            if not isinstance(line, str):
                continue
            match = _LEGACY_EXPERT_RE.match(line.strip())
            if match:
                sub_tasks.append((match.group(1), match.group(2).strip()))

        question_dict = d.get("question") or {}
        return CantorTrace(
            qid=d.get("qid") or question_dict.get("qid", ""),
            backbone=d.get("backbone", ""),
            num_demos=d.get("num_demos", 0),
            image_summary=d.get("image_summary", ""),
            principle_analysis=d.get("principle_analysis", ""),
            decision_rationale=d.get("module_selection", ""),
            sub_tasks=sub_tasks,
            expert_answers=d.get("expert_answers") or {},
            supplementary_information=d.get("supplementary_information", ""),
            final_answer=d.get("final_answer", ""),
            total_tokens=d.get("total_tokens", 0),
            total_cost=d.get("total_cost", 0.0),
            total_latency=d.get("total_latency", 0.0),
        )

    @classmethod
    def from_dict(cls, d: Dict) -> "Demonstration":
        trace_data = d.get("trace")
        if trace_data is not None:
            trace = CantorTrace.from_dict(trace_data)
        elif any(k in d for k in _LEGACY_TRACE_FIELDS):
            trace = cls._trace_from_legacy(d)
        else:
            trace = None

        return cls(
            drid=d["drid"],
            question=Question.from_dict(d["question"]),
            trace=trace,
            quality_score=d.get("quality_score", 0.0),
            correctness=d.get("correctness", False),
            nearest_anchor_id=d.get("nearest_anchor_id", ""),
            model_affinity=d.get("model_affinity", {}),
            metadata=d.get("metadata", {}),
        )


@dataclass
class DemoRetriever:
    """Demo 检索器封装 (Phase1 产物, Phase2 使用)

    h 向量统一使用 M2 多模态编码器 (CLIP ViT-L/14, 768维),
    保证固定维度 + 离线在线同源 + 余弦相似度有语义意义。
    """
    demos: List[Demonstration] = field(default_factory=list)
    demo_semantic_vecs: Optional[np.ndarray] = None     # (N, 768)  M2 CLIP 语义向量
    demo_svd_coords: Optional[np.ndarray] = None        # (N, k)   SVD 能力坐标
    demo_quality_scores: Optional[np.ndarray] = None    # (N,)     质量分

    def __len__(self) -> int:
        return len(self.demos)

    def get_semantic_vecs(self) -> np.ndarray:
        """返回 (N, 768) CLIP 语义向量矩阵, 用于余弦检索。"""
        if self.demo_semantic_vecs is not None:
            return self.demo_semantic_vecs
        return np.stack([d.semantic_vec for d in self.demos])

    def get_svd_coords(self) -> np.ndarray:
        if self.demo_svd_coords is not None:
            return self.demo_svd_coords
        return np.stack([d.svd_coord for d in self.demos])

    def get_quality_scores(self) -> np.ndarray:
        if self.demo_quality_scores is not None:
            return self.demo_quality_scores
        return np.array([d.quality_score for d in self.demos])


# Profile 类型别名
# {
#     "confidences": List[float],    # 各模型置信度
#     "answers": List[str],          # 各模型回答
#     "agreement": float,            # 多数答案占比
#     "entropy": float,              # 答案分布熵
#     "format_stable": bool,         # 输出格式是否稳定
#     "visual_ground": float,        # 视觉锚定质量 0~1
#     "cost_per_model": List[float], # 各模型归一化成本
# }
Profile = Dict
