"""
M12 Cantor 适配器

共享 Cantor 引擎之上的薄适配器: 负责把路由选择、检索到的 demo、
专家先验组装进引擎调用, 并对外返回 (final_answer, cantor_trace)。

严格 4 阶段传统 Cantor 架构由 src.online.cantor_engine.CantorEngine 实现,
阶段1 决策生成 → 阶段2 专家执行 → 阶段3 汇总 → 阶段4 答案合成。
"""

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.data_structures import Question, Demonstration
from src.online.cantor_engine import (
    CantorEngine,
    EXPERTS,
    ALL_EXPERT_TYPES,
    TASK_TO_EXPERT,
)
from src.utils.vlm_client import VLMClient


class M12CantorAdapter:
    """
    M12 Cantor 适配器 (在线推理入口)

    Parameters
    ----------
    vlm_client : Optional[VLMClient]
        VLM 客户端实例, 传给共享 CantorEngine。
    engine : Optional[CantorEngine]
        共享 Cantor 引擎实例。若未提供则用 vlm_client 创建默认实例。
    """

    def __init__(
        self,
        vlm_client: Optional[VLMClient] = None,
        engine: Optional[CantorEngine] = None,
    ):
        self.engine = engine or CantorEngine(vlm_client=vlm_client)

    def run(
        self,
        question: Question,
        selected_backbone: str,
        selected_demos: List[Demonstration],
        expert_prior: Optional[Dict] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        执行完整 Cantor 推理。

        Parameters
        ----------
        question : Question
            待解答的题目。
        selected_backbone : str
            选定的骨干模型名称。
        selected_demos : List[Demonstration]
            用于 few-shot 的 demo 列表。
        expert_prior : Optional[Dict]
            SVD 坐标映射的专家建议。

        Returns
        -------
        final_answer : str
            最终答案字符串。
        cantor_trace : Dict
            标准 4 阶段 CantorTrace 的字典表示, 含 token/cost/latency。
        """
        trace = self.engine.run(
            question=question,
            selected_backbone=selected_backbone,
            selected_demos=selected_demos,
            expert_prior=expert_prior,
        )
        return trace.final_answer, trace.to_dict()


# ------------------------------------------------------------------
# 便捷函数
# ------------------------------------------------------------------

def run_cantor(
    question: Question,
    selected_backbone: str,
    selected_demos: List[Demonstration],
    expert_prior: Optional[Dict] = None,
    vlm_client: Optional[VLMClient] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    便捷函数：运行 Cantor 推理。

    Parameters
    ----------
    question : Question
    selected_backbone : str
    selected_demos : List[Demonstration]
    expert_prior : Optional[Dict]
    vlm_client : Optional[VLMClient]

    Returns
    -------
    final_answer : str
    cantor_trace : Dict
    """
    adapter = M12CantorAdapter(vlm_client=vlm_client)
    return adapter.run(question, selected_backbone, selected_demos, expert_prior)


__all__ = [
    "M12CantorAdapter",
    "run_cantor",
    "EXPERTS",
    "ALL_EXPERT_TYPES",
    "TASK_TO_EXPERT",
]
