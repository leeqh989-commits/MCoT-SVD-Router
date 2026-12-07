"""
M14 评估器 (最简版)
唯一正式指标: Acc。

Acc 判定:
  - 统一使用 LLM judge 语义判定 (所有题型均调用 judge API)

FormatFail / Cost / Stability / Utility 的计算实现仍保留在类内
(compute_* 方法), 供后续扩展使用; 当前最简版 compute_all 只输出 Acc。
"""

import math
import hashlib
import json
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
from openai import OpenAI
from src.utils import provider_stop

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import JUDGE_API_CONFIG
from common.data_structures import Question


class M14MetricsCalculator:
    """
    M14 评估器 (最简版)

    唯一正式指标 Acc, 统一采用 LLM judge 语义判定。

    Parameters
    ----------
    judge_api_config : Optional[Dict]
        LLM Judge API 配置，默认使用 config.JUDGE_API_CONFIG。
        所有题型判定均使用。
    """

    def __init__(
        self,
        judge_api_config: Optional[Dict] = None,
        judge_cache_path: Optional[str] = None,
        verdict_callback=None,
        retry_failed_judgments: bool = False,
    ):
        self.judge_api_config = judge_api_config or JUDGE_API_CONFIG

        # 从配置创建 Judge OpenAI client
        self._judge_client = OpenAI(
            base_url=self.judge_api_config.get("base_url", "https://api.moonshot.cn/v1"),
            api_key=self.judge_api_config.get("api_key", ""),
        )
        self._judge_model = self.judge_api_config.get("model", "moonshot-v1-8k")
        # Per-compute audit trail.  It is reset by compute_all and can be
        # persisted by the caller as judge_verdicts.jsonl.
        self.last_judge_verdicts: List[Dict[str, Any]] = []
        self.verdict_callback = verdict_callback
        self.retry_failed_judgments = retry_failed_judgments
        self.judge_cache_path = judge_cache_path
        self._judge_cache: Dict[str, Dict[str, Any]] = {}
        if judge_cache_path and os.path.isfile(judge_cache_path):
            try:
                with open(judge_cache_path, encoding="utf-8") as stream:
                    payload = json.load(stream)
                if payload.get("cache_version") == "judge_v1":
                    self._judge_cache = payload.get("records", {})
            except (OSError, ValueError, TypeError):
                self._judge_cache = {}

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def compute_all(
        self,
        predictions: List[str],
        ground_truths: List[str],
        questions: List[Question],
        include_audit: bool = False,
    ) -> Dict[str, float]:
        """
        计算唯一正式指标 Acc (统一 LLM judge 判定)。

        Parameters
        ----------
        predictions : List[str]
            模型预测答案列表。
        ground_truths : List[str]
            标准答案列表。
        questions : List[Question]
            题目列表 (供 judge 理解题目与选项)。

        Returns
        -------
        metrics : Dict[str, float]
            {"Acc": float}
        """
        self.last_judge_verdicts = []
        if include_audit and not (len(predictions) == len(ground_truths) == len(questions)):
            raise ValueError("formal evaluator requires one prediction and truth per question")
        acc = self.compute_acc(predictions, ground_truths, questions)
        if not include_audit:
            return {"Acc": round(acc, 4)}
        verdicts = self.last_judge_verdicts
        covered = [v for v in verdicts if v.get("status") == "ok"]
        errors = [v for v in verdicts if v.get("status") == "api_error"]
        judge_latency = sum(float(v.get("latency", 0.0) or 0.0) for v in verdicts)
        # The judge provider does not expose a portable price field.  Keep an
        # explicit zero with its accounting status so downstream summaries do
        # not mistake a missing field for an omitted cost dimension.
        judge_cost = sum(float(v.get("cost_units", 0.0) or 0.0) for v in verdicts)
        return {
            "Acc": round(acc, 4),
            "OperationalAcc": round(acc, 4),
            "NAll": len(questions),
            "NCorrect": sum(bool(v.get("is_correct")) for v in verdicts),
            "NJudgeCovered": len(covered),
            "JudgeTokens": sum(int(v.get("tokens_used", 0)) for v in verdicts),
            "JudgeCoveredAcc": round(
                sum(bool(v.get("is_correct")) for v in covered) / len(covered), 4
            ) if covered else None,
            "JudgeCoverage": round(len(covered) / len(verdicts), 4) if verdicts else 0.0,
            "JudgeApiErrorRate": round(len(errors) / len(verdicts), 4) if verdicts else 0.0,
            "JudgeLatencySeconds": round(judge_latency, 4),
            "JudgeCostUnits": round(judge_cost, 6),
            "JudgeCostAccounting": "provider_cost_field_or_zero_if_unavailable",
        }

    def get_last_judge_verdicts(self) -> List[Dict[str, Any]]:
        """Return a copy of the most recent per-question judge audit trail."""
        return list(self.last_judge_verdicts)

    def compute_metrics_for_experiment(
        self,
        experiment_results: Dict[str, Any],
        questions: List[Question],
    ) -> Dict[str, float]:
        """
        从实验结果字典中直接计算指标。

        Parameters
        ----------
        experiment_results : Dict
            包含 predictions, ground_truths 等字段。
        questions : List[Question]

        Returns
        -------
        metrics : Dict[str, float]
        """
        return self.compute_all(
            predictions=experiment_results.get("predictions", []),
            ground_truths=experiment_results.get("ground_truths", []),
            questions=questions,
        )

    # ------------------------------------------------------------------
    # 指标1: Acc (统一 LLM judge 判定)
    # ------------------------------------------------------------------

    def compute_acc(
        self,
        predictions: List[str],
        ground_truths: List[str],
        questions: List[Question],
    ) -> float:
        """
        计算准确率。

        所有题型统一使用 LLM judge 语义判定。

        Parameters
        ----------
        predictions : List[str]
        ground_truths : List[str]
        questions : List[Question]

        Returns
        -------
        acc : float
        """
        if not predictions or not ground_truths or not questions:
            return 0.0

        correct_count = 0
        total = 0
        for pred, gt, q in zip(predictions, ground_truths, questions):
            total += 1
            if self._is_correct_answer(pred, gt, q):
                correct_count += 1

        return correct_count / total if total > 0 else 0.0

    def _is_correct_answer(
        self,
        pred: str,
        gt: str,
        question: Optional[Question],
    ) -> bool:
        """
        单题判定: 统一使用 LLM judge 语义判定。
        """
        if not pred or not gt:
            self.last_judge_verdicts.append(
                {
                    "qid": question.qid if question is not None else None,
                    "status": "missing_input",
                    "is_correct": False,
                    "judge_model": self._judge_model,
                }
            )
            return False
        return self._judge_answer(pred, gt, question)

    # ------------------------------------------------------------------
    # 预留: FormatFail (格式失败率) — 最简版不输出, 供后续扩展
    # ------------------------------------------------------------------

    def compute_format_fail(self, predictions: List[str]) -> float:
        """
        计算格式失败率。

        规则:
        - 输出为空 → 失败
        - 输出过短且无法解析 → 失败
        - 包含明确的失败/短路标记 → 失败

        Parameters
        ----------
        predictions : List[str]

        Returns
        -------
        format_fail : float
        """
        if not predictions:
            return 1.0

        fail_count = 0
        total = len(predictions)

        for pred in predictions:
            if self._is_format_failure(pred):
                fail_count += 1

        return fail_count / total if total > 0 else 1.0

    # ------------------------------------------------------------------
    # 预留: Cost (成本) — 最简版不输出, 供后续扩展
    # ------------------------------------------------------------------

    def compute_cost(
        self,
        routing_logs: List[Dict[str, Any]],
        cantor_traces: Optional[List[Dict[str, Any]]] = None,
    ) -> float:
        """
        计算平均成本。

        从 cantor_traces 中提取真实 token 消耗; 若无 trace 则基于 routing_logs 估算。

        Parameters
        ----------
        routing_logs : List[Dict]
        cantor_traces : Optional[List[Dict]]

        Returns
        -------
        cost : float
        """
        if not routing_logs:
            return 0.0

        return self._real_cost(routing_logs, cantor_traces)

    # ------------------------------------------------------------------
    # 预留: Stability (稳定性) — 最简版不输出, 供后续扩展
    # ------------------------------------------------------------------

    def compute_stability(self, routing_logs: List[Dict[str, Any]]) -> float:
        """
        计算路由稳定性。

        计算 backbone 选择的切换频率:
          stability = 1 - (切换次数 / 总相邻对数)
        并结合 backbone 选择分布的方差惩罚。

        Parameters
        ----------
        routing_logs : List[Dict]

        Returns
        -------
        stability : float (0~1, 越高越稳定)
        """
        if not routing_logs or len(routing_logs) < 2:
            return 1.0

        # 提取 backbone 序列
        backbones = [log.get("backbone", "") for log in routing_logs]

        switches = 0
        total_pairs = len(backbones) - 1

        for i in range(total_pairs):
            if backbones[i] != backbones[i + 1]:
                switches += 1

        if total_pairs == 0:
            return 1.0

        # 额外: 基于 backbone 选择分布的方差惩罚
        variance_penalty = self._compute_backbone_variance(routing_logs)

        stability = 1.0 - (switches / total_pairs)
        stability = stability * (1.0 - variance_penalty * 0.5)

        return max(0.0, min(1.0, stability))

    # ------------------------------------------------------------------
    # 预留: Utility — 最简版不输出, 供后续扩展
    # ------------------------------------------------------------------

    def compute_utility(self, acc: float, cost: float) -> float:
        """
        计算综合效能: Utility = Acc / log(Cost + 1)

        Parameters
        ----------
        acc : float
        cost : float

        Returns
        -------
        utility : float
        """
        if cost <= 0:
            cost = 0.01  # 防止 log(0)

        return acc / math.log(cost + 1)

    # ------------------------------------------------------------------
    # 内部匹配/判断方法
    # ------------------------------------------------------------------

    def _record_verdict(self, verdict):
        self.last_judge_verdicts.append(verdict)
        if getattr(self, "verdict_callback", None) is not None:
            self.verdict_callback(dict(verdict))

    def _judge_answer(self, pred, gt, question):
        with provider_stop.request_context(qid=question.qid if question else None, role="judge"):
            return self._judge_answer_impl(pred, gt, question)

    def _judge_answer_impl(self, pred: str, gt: str, question: Optional[Question]) -> bool:
        """
        使用 LLM Judge 评估预测答案与标准答案的语义匹配 (统一口径)。

        Parameters
        ----------
        pred : str
            预测答案。
        gt : str
            标准答案。
        question : Optional[Question]
            题目对象。

        Returns
        -------
        is_correct : bool
        """
        if not pred or not gt:
            return False

        system_prompt = (
            "You are an expert evaluator. Compare if the student's answer "
            "matches the correct answer semantically. "
            "Answer with ONLY 'YES' or 'NO'."
        )

        question_text = question.question_text if question is not None else ""
        options_block = ""
        if (
            question is not None
            and question.question_type == "multi_choice"
            and question.choices
        ):
            options_lines = "\n".join(
                f"{chr(65 + i)}. {c}" for i, c in enumerate(question.choices)
            )
            options_block = f"## Options:\n{options_lines}\n"

        user_prompt = (
            f"## Task: Compare if the student's answer matches the correct answer semantically.\n"
            f"## Question: {question_text}\n"
            f"{options_block}"
            f"## Correct Answer: {gt}\n"
            f"## Student Answer: {pred}\n"
            f"## Answer with ONLY \"YES\" or \"NO\": "
        )

        cache_key = hashlib.sha256(
            json.dumps({
                "version": "judge_v1",
                "qid": question.qid if question is not None else None,
                "prediction": pred,
                "ground_truth": gt,
                "judge_model": self._judge_model,
            }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cached = self._judge_cache.get(cache_key)
        if cached is not None and not (getattr(self, "retry_failed_judgments", False) and cached.get("status") != "ok"):
            verdict = dict(cached)
            verdict["cache_hit"] = True
            self._record_verdict(verdict)
            return bool(verdict.get("is_correct"))

        try:
            started = time.perf_counter()
            provider_stop.check()
            response = self._judge_client.chat.completions.create(
                model=self._judge_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=10,
            )
            result = response.choices[0].message.content.strip().upper()
            is_correct = "YES" in result
            usage = getattr(response, "usage", None)
            verdict = {
                    "qid": question.qid if question is not None else None,
                    "status": "ok",
                    "is_correct": is_correct,
                    "judge_response": result,
                    "judge_model": self._judge_model,
                    "tokens_used": int(getattr(usage, "total_tokens", 0) or 0),
                    "latency": time.perf_counter() - started,
                    "cost_units": 0.0,
                "cache_hit": False,
            }
            provider_stop.record_request("ok", model=self._judge_model,
                                         provider=self.judge_api_config.get("base_url"),
                                         tokens=verdict["tokens_used"], latency=verdict["latency"], cost_units=0.0)
            self._record_verdict(verdict)
            self._judge_cache[cache_key] = verdict
            self._write_judge_cache()
            return is_correct
        except Exception as exc:
            provider_stop.raise_if_stopped(exc, model=self._judge_model,
                                           provider=self.judge_api_config.get("base_url"))
            provider_stop.record_request("api_error", model=self._judge_model,
                                         provider=self.judge_api_config.get("base_url"),
                                         status_code=getattr(exc, "status_code", None))
            # Do not silently turn an API failure into an ordinary wrong
            # answer.  The caller can exclude/report this status explicitly.
            verdict = {
                    "qid": question.qid if question is not None else None,
                    "status": "api_error",
                    "is_correct": None,
                    "error": repr(exc),
                    "judge_model": self._judge_model,
                    "latency": time.perf_counter() - started if "started" in locals() else None,
                    "cost_units": 0.0,
                "cache_hit": False,
            }
            self._record_verdict(verdict)
            self._judge_cache[cache_key] = verdict
            self._write_judge_cache()
            return False

    def _write_judge_cache(self) -> None:
        if not self.judge_cache_path:
            return
        path = os.path.abspath(self.judge_cache_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump({"cache_version": "judge_v1", "records": self._judge_cache},
                      stream, ensure_ascii=False)
            stream.write("\n")
        os.replace(tmp, path)

    @staticmethod
    def _is_format_failure(prediction: str) -> bool:
        """判断单个预测是否为格式失败。"""
        if prediction is None:
            return True

        pred = prediction.strip()

        # 空输出
        if not pred:
            return True

        # 纯空格或非常短的短路线索
        if len(pred) <= 2 and not pred.isalpha():
            return True

        # 包含明确的错误/短路标记
        short_circuit_markers = [
            "I don't know",
            "I cannot",
            "unable to",
            "insufficient",
            "not visible",
            "cannot determine",
        ]
        pred_lower = pred.lower()
        for marker in short_circuit_markers:
            if marker in pred_lower:
                return True

        # M12 错误输出标记
        if pred.startswith("[M12 Error]"):
            return True

        return False

    # ------------------------------------------------------------------
    # 成本计算 (真实路径)
    # ------------------------------------------------------------------

    @staticmethod
    def _real_cost(
        routing_logs: List[Dict[str, Any]],
        cantor_traces: Optional[List[Dict[str, Any]]] = None,
    ) -> float:
        """
        基于 cantor_traces 中的真实 token 消耗计算平均成本。

        优先使用 cantor_traces 中的 total_tokens 和 total_cost 字段；
        若不可用则基于 backbone 类型估算。
        """
        if not routing_logs:
            return 0.0

        total_cost = 0.0

        if cantor_traces:
            for trace in cantor_traces:
                # 优先使用真实 cost
                trace_cost = trace.get("total_cost", 0.0)
                if trace_cost > 0:
                    total_cost += trace_cost
                else:
                    # 回退: 基于 token 数估算 (1K tokens ≈ 0.002)
                    tokens = trace.get("total_tokens", 0)
                    total_cost += tokens * 0.002
        else:
            # 无 trace 时基于 backbone 类型估算
            backbone_token_estimate = {
                "InternVL3.5": 1500,
                "Qwen2.5-VL-72B-Instruct": 2500,
                "Qwen3-VL": 1200,
                "InternVL3-78B": 3500,
                "GLM-4.5V": 2000,
                "GLM-4.1V-9B-Thinking": 800,
                "DeepSeek-VL2": 1200,
                "MiniCPM-V-4.5": 300,
                "Qwen2.5-VL-7B": 500,
                "InternVL3-8B": 400,
            }
            for log in routing_logs:
                backbone = log.get("backbone", "InternVL3.5")
                tokens = backbone_token_estimate.get(backbone, 1500)
                total_cost += tokens * 0.002

        return total_cost / len(routing_logs) if routing_logs else 0.0

    # ------------------------------------------------------------------
    # 稳定性计算辅助
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_backbone_variance(routing_logs: List[Dict[str, Any]]) -> float:
        """
        计算 backbone 选择分布的方差惩罚。

        方差越大说明路由越不稳定。
        """
        backbones = [log.get("backbone", "unknown") for log in routing_logs]

        if not backbones:
            return 0.0

        # 计数归一化
        counts = Counter(backbones)
        total = len(backbones)
        probs = np.array([c / total for c in counts.values()])

        # 均匀分布时方差最小
        variance = float(np.var(probs)) if len(probs) > 0 else 0.0

        # 归一化到 [0, 1]: 最大可能方差 ≈ 0.25 (两分类各50%时方差最大)
        max_var = 0.25

        return variance / max_var if max_var > 0 else variance

    # ------------------------------------------------------------------
    # 批量评估
    # ------------------------------------------------------------------

    def evaluate_all_experiments(
        self,
        all_results: Dict[str, Dict[str, Any]],
        questions: List[Question],
    ) -> Dict[str, Dict[str, float]]:
        """
        批量评估所有实验的指标。

        Parameters
        ----------
        all_results : Dict[str, Dict]
            所有实验的结果字典, key=实验标签, value=实验结果。
        questions : List[Question]

        Returns
        -------
        all_metrics : Dict[str, Dict[str, float]]
        """
        all_metrics: Dict[str, Dict[str, float]] = {}

        for label, data in all_results.items():
            all_metrics[label] = self.compute_metrics_for_experiment(data, questions)

        return all_metrics

    @staticmethod
    def format_report(
        all_metrics: Dict[str, Dict[str, float]],
    ) -> str:
        """
        格式化为可读的报告字符串。

        只渲染实际出现的指标列 (最简版默认只有 Acc)。

        Parameters
        ----------
        all_metrics : Dict[str, Dict[str, float]]

        Returns
        -------
        report : str
        """
        if not all_metrics:
            return "(empty)"

        # 列顺序固定, 只保留实际存在的指标
        canonical_order = ["Acc", "FormatFail", "Cost", "Stability", "Utility"]
        metric_keys = [
            k for k in canonical_order
            if any(k in m for m in all_metrics.values())
        ]
        headers = ["Experiment"] + metric_keys
        lines = [" | ".join(f"{h:>12}" for h in headers)]
        lines.append("-" * len(lines[0]))

        def _fmt(key: str, value: float) -> str:
            return f"{value:>12.2f}" if key == "Cost" else f"{value:>12.4f}"

        for label in sorted(all_metrics.keys()):
            m = all_metrics[label]
            row = [f"{label:>12}"] + [_fmt(k, m.get(k, 0.0)) for k in metric_keys]
            lines.append(" | ".join(row))

        return "\n".join(lines)


# ------------------------------------------------------------------
# 便捷函数
# ------------------------------------------------------------------

def compute_metrics(
    predictions: List[str],
    ground_truths: List[str],
    questions: List[Question],
    judge_api_config: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    便捷函数：计算唯一正式指标 Acc (最简版混合口径)。

    Parameters
    ----------
    predictions : List[str]
    ground_truths : List[str]
    questions : List[Question]
    judge_api_config : Optional[Dict]

    Returns
    -------
    metrics : Dict[str, float]
    """
    calculator = M14MetricsCalculator(judge_api_config=judge_api_config)
    return calculator.compute_all(
        predictions=predictions,
        ground_truths=ground_truths,
        questions=questions,
    )
