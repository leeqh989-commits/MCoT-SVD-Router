"""
共享 Cantor 推理引擎 (严格 4 阶段传统 Cantor 架构)

阶段1 Decision Generation → 阶段2 Expert Execution →
阶段3 Summary (纯代码) → 阶段4 Final Synthesis。

与 MathvistaQA_Cantor_Raw.py 对齐: VLM 直接看图完成决策与合成,
不引入 image_summary / principle_analysis 作为独立阶段。

M7 (离线 Demo 建库) 与 M12 (在线推理) 共用本引擎:
  - M7 调用 run() 得到 CantorTrace, 完整写入 Demonstration.trace
  - M12 调用 run() 得到 CantorTrace, 返回 (final_answer, trace)
"""

from src.utils import provider_stop
import json
import ast
import logging
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.data_structures import Question, Demonstration, CantorTrace
from src.utils.vlm_client import VLMClient

logger = logging.getLogger(__name__)


# 专家模块定义 (Cantor 经典 4 类)
EXPERTS = {
    "TextIntel Extractor": "Extracts and converts text in images to editable format (for text-graphic mixed images).",
    "ObjectQuant Locator": "Identifies/counts objects, analyzes quantity relationships and spatial positions.",
    "VisionIQ Analyst": "Interprets visual content, answers any image-related questions.",
    "ChartSense Expert": "Analyzes charts/graphs, extracts data points, trends, axes/labels/legends.",
}

ALL_EXPERT_TYPES = list(EXPERTS.keys())

# task_type → 默认专家映射 (OCR→TextIntel, 图表→ChartSense, 其余→VisionIQ)
TASK_TO_EXPERT = {
    "OCR提取": "TextIntel Extractor",
    "图表分析": "ChartSense Expert",
    "空间推理": "ObjectQuant Locator",
    "数学推导": "VisionIQ Analyst",
    "视觉常识": "VisionIQ Analyst",
    "科学推理": "VisionIQ Analyst",
    "unknown": "VisionIQ Analyst",
}


# 决策生成 Prompt (Cantor 核心: 多专家分工, 阶段1 富化输出)
DECISION_PROMPT = """You are a question-answering agent with four specialized modules:
1. TextIntel Extractor: Extracts and converts text in images to editable format (for text-graphic mixed images).
2. ObjectQuant Locator: Identifies/counts objects, analyzes quantity relationships and spatial positions.
3. VisionIQ Analyst: Interprets visual content, answers any image-related questions.
4. ChartSense Expert: Analyzes charts/graphs, extracts data points, trends, axes/labels/legends.

Your task: Analyze the image and question, then produce a comprehensive decision:
- image_summary: Describe the key content of the image in 1-2 sentences.
- principle_analysis: Identify the scientific/mathematical principles or concepts needed to solve this problem.
- decision: Explain your reasoning for selecting which expert modules to use.
- sub-tasks: Assign 2-3 targeted sub-tasks to the relevant modules.

Output format (MUST return JSON, no extra text):
{
  "image_summary": "[concise summary of the image content]",
  "principle_analysis": "[key principles/concepts required to solve]",
  "decision": "Rationale: [your reasoning for task assignment]",
  "sub-tasks": [
    "ModuleName: [specific task 1]",
    "ModuleName: [specific task 2]"
  ]
}

Example:
{
  "image_summary": "Two beakers labeled Solution A and Solution B, each containing colored particles.",
  "principle_analysis": "Concentration comparison requires counting particles normalized by volume; uses ratio and proportion concepts.",
  "decision": "Rationale: To compare concentrations, we need text extraction and object counting.",
  "sub-tasks": [
    "TextIntel Extractor: Extract the volume values of Solution A and B from the image.",
    "ObjectQuant Locator: Count the number of green particles in Solution A and B."
  ]
}"""


# ===== 阶段1 决策 JSON 加固配置 =====
# 决策输出需包含 image_summary/principle_analysis/decision/sub-tasks, 文本较长;
# 默认 max_tokens=1024 容易被截断, 决策阶段单独放宽到 4096。
DECISION_MAX_TOKENS = 4096

# JSON 解析失败时, 追加纠错指令后重试 1 次。
DECISION_RETRY_SUFFIX = (
    "\n\nYour previous response was not in the required JSON format. "
    "Return ONLY a single valid JSON object with exactly these keys: "
    "image_summary, principle_analysis, decision, sub-tasks. "
    "sub-tasks must be strings like \"ModuleName: task\". "
    "Do NOT output any reasoning, explanation, or text outside the JSON."
)


FINAL_SYNTHESIS_SYSTEM_PROMPT = (
    "You are a reasoning integrator. Synthesize multi-expert answers into a final concise answer. "
    "For multiple choice: output ONLY the answer letter (e.g., A). "
    "For free-form: output the final value with brief reasoning."
)

# 严格单行格式: 用于收敛长文本 (FORCE_FINAL_ANSWER_LINE=True 时启用)
FINAL_SYNTHESIS_SYSTEM_PROMPT_STRICT = (
    "You are a reasoning integrator. "
    "Output ONLY a single line containing the final answer, in this exact format:\n"
    "Final Answer: <letter or value>\n"
    "For multiple choice, <letter or value> is ONLY the answer letter (A/B/C/D/E).\n"
    "For free-form, it is ONLY the final numeric/text value.\n"
    "Do NOT output any reasoning, explanation, unit notes, or other text."
)

FINAL_SYNTHESIS_RETRY_SUFFIX = (
    "\n\nYour previous response was NOT in the required format — it contained long reasoning.\n"
    "Return ONLY a single line in exactly this format, and nothing else:\n"
    "Final Answer: {example}\n"
    "Replace \"{example}\" with the actual answer (a single letter or numeric value). "
    "Do NOT add reasoning, explanations, or any other text."
)

# 最终合成输出上限: 避免 internvl 等长文被默认 1024 token 截断,
# 在写出 Final Answer 行之前就被掐断。GLM 等模型级上限仍会在 VLMClient 内生效。
FINAL_SYNTHESIS_MAX_TOKENS = 4096

# 空答/截断/缺 Final Answer 行时的最大尝试次数:
#   1) 原 prompt; 2) 追加格式纠错; 3) 精简应急 prompt (只要求一行答案)
FINAL_SYNTHESIS_MAX_ATTEMPTS = 3
SYNTHESIS_UNAVAILABLE_ANSWER = "unable to determine"

try:
    from config import FORCE_FINAL_ANSWER_LINE as _FORCE_FINAL_LINE
except Exception:
    _FORCE_FINAL_LINE = True


class CantorEngine:
    """
    严格 4 阶段传统 Cantor 推理引擎。

    Parameters
    ----------
    vlm_client : Optional[VLMClient]
        VLM 客户端实例。若未提供则创建默认实例。
    """

    def __init__(self, vlm_client: Optional[VLMClient] = None):
        self.vlm_client = vlm_client or VLMClient()

    def run(
        self,
        question: Question,
        selected_backbone: str,
        selected_demos: Optional[List[Demonstration]] = None,
        expert_prior: Optional[Dict] = None,
    ) -> CantorTrace:
        """
        执行完整 Cantor 推理并返回标准 4 阶段追踪。

        Parameters
        ----------
        question : Question
            待解答的题目。
        selected_backbone : str
            选定的骨干模型名称。
        selected_demos : Optional[List[Demonstration]]
            用于 few-shot 的 demo 列表。
        expert_prior : Optional[Dict]
            SVD 坐标映射的专家建议,
            形如 {"expert_type": "VisionIQ Analyst", "confidence": 0.85}。
        """
        demos = selected_demos or []
        # The frozen protocol requires every selected demo to be consumed by
        # Decision Generation as an image + question + decision trace.  Do
        # this validation before the first provider call so an invalid Phase-1
        # artifact cannot be silently shortened by the formatter.
        self._validate_decision_demos(demos)
        trace = CantorTrace(
            qid=question.qid,
            backbone=selected_backbone,
            num_demos=len(demos),
            expert_prior=expert_prior,
            selected_demo_ids=[d.drid for d in demos],
            demo_format="full_image_decision_trace",
            requested_demo_count=len(demos),
            decision_injected_demo_ids=[d.drid for d in demos],
            demo_image_injected=bool(demos),
        )
        t0 = time.time()

        # ===== 阶段1: Decision Generation =====
        logger.info(f"[CantorEngine] 阶段1/4: Decision Generation ({selected_backbone})")
        image_summary, principle_analysis, sub_tasks, rationale, meta = self._decision_generation(
            question=question,
            model_name=selected_backbone,
            demos=demos,
            expert_prior=expert_prior,
        )
        trace.image_summary = image_summary
        trace.principle_analysis = principle_analysis
        trace.decision_rationale = rationale
        trace.sub_tasks = sub_tasks
        trace.decision_demo_count = len(demos)
        trace.demo_truncation_occurred = False
        trace.demo_truncation_reason = None
        self._record_stage(trace, "decision", meta)

        # ===== 阶段2: Expert Execution =====
        logger.info(f"[CantorEngine] 阶段2/4: Expert Execution ({len(sub_tasks)} experts)")
        expert_answers, meta = self._expert_execution(
            question=question,
            model_name=selected_backbone,
            demos=demos,
            sub_tasks=sub_tasks,
        )
        trace.expert_answers = expert_answers
        # v2 main version injects demos only into Decision Generation.
        trace.expert_demo_hits = 0
        self._record_stage(trace, "expert", meta, calls=len(sub_tasks))

        # ===== 阶段3: Summary (纯代码拼接, 无 VLM 调用) =====
        trace.supplementary_information = self._build_summary(
            rationale=rationale,
            sub_tasks=sub_tasks,
            expert_answers=expert_answers,
        )

        # ===== 阶段4: Final Synthesis =====
        logger.info("[CantorEngine] 阶段4/4: Final Synthesis")
        final_answer, meta = self._final_synthesis(
            question=question,
            model_name=selected_backbone,
            demos=demos,
            expert_answers=expert_answers,
            supplementary_information=trace.supplementary_information,
        )
        trace.final_answer = final_answer
        trace.synthesis_finish_reasons = list(meta.get("finish_reasons") or [])
        trace.synthesis_empty_retries = int(meta.get("empty_attempts") or 0)
        trace.synthesis_answer_source = str(meta.get("answer_source") or "synthesis")
        # v2 main version keeps Answer Synthesis in the original Cantor form.
        trace.synthesis_demo_count = 0
        self._record_stage(trace, "synthesis", meta, calls=1)

        # 各次 API 调用的 latency 之和是有效口径, 实际墙钟时间通常更大
        trace.total_latency = round(max(trace.total_latency, time.time() - t0), 4)
        logger.info(
            f"[CantorEngine] 推理完成 "
            f"(tokens={trace.total_tokens}, cost={trace.total_cost:.4f}, "
            f"latency={trace.total_latency:.2f}s)"
        )
        return trace

    # ------------------------------------------------------------------
    # 阶段1: 决策生成 (VLM + JSON 解析)
    # ------------------------------------------------------------------

    def _decision_generation(
        self,
        question: Question,
        model_name: str,
        demos: List[Demonstration],
        expert_prior: Optional[Dict],
    ) -> Tuple[str, str, List[Tuple[str, str]], str, Dict[str, Any]]:
        demo_parts = self._format_decision_demo_parts(demos, max_demos=3)

        current_prompt = f"\n## Question: {question.question_text}"
        if question.choices:
            current_prompt += "\nChoices: " + "; ".join(question.choices)

        if expert_prior:
            current_prompt += (
                f"\n## SVD Recommendation: consider using {expert_prior.get('expert_type', '')} "
                f"(confidence: {expert_prior.get('confidence', 0.0):.2f})"
            )

        current_prompt += "\n---\nAnalyze the image and produce the comprehensive decision JSON."

        # 最多尝试 2 次: 首次 + JSON 解析失败后的纠错重试
        meta_total = {"tokens": 0, "cost": 0.0, "latency": 0.0, "calls": 0, "errors": 0, "retries": 0}
        raw_text = ""
        vlm_error = ""
        image_summary = principle_analysis = rationale = ""
        sub_tasks: List[Tuple[str, str]] = []

        for attempt in range(2):
            user_prompt = DECISION_PROMPT + current_prompt
            if attempt > 0:
                user_prompt += DECISION_RETRY_SUFFIX
                logger.warning(
                    "[CantorEngine] 决策 JSON 解析失败, 纠错重试 (attempt %d/2, qid=%s)",
                    attempt + 1,
                    question.qid,
                )

            try:
                if demo_parts:
                    parts = [{"type": "text", "text": DECISION_PROMPT}]
                    for part in demo_parts:
                        parts.append(part)
                    parts.extend([
                        {"type": "text", "text": current_prompt},
                        {"type": "image", "path": question.image_path or ""},
                    ])
                    if attempt > 0:
                        parts.append({"type": "text", "text": DECISION_RETRY_SUFFIX})
                    result = self.vlm_client.call_with_multimodal_parts(
                        model_name=model_name,
                        system_prompt="You must return JSON format as specified. No extra text outside JSON.",
                        parts=parts,
                        max_tokens=DECISION_MAX_TOKENS,
                    )
                else:
                    result = self.vlm_client.call_with_image(
                        model_name=model_name,
                        system_prompt="You must return JSON format as specified. No extra text outside JSON.",
                        user_prompt=user_prompt,
                        image_path=question.image_path or "",
                        max_tokens=DECISION_MAX_TOKENS,
                    )
            except Exception as e:
                provider_stop.raise_if_stopped(e)
                # VLMClient 内部已按配置重试过; 不再追加调用
                vlm_error = str(e)
                meta_total["calls"] += 1
                meta_total["errors"] += 1
                meta_total["retries"] += int(attempt > 0)
                logger.warning(
                    f"[CantorEngine] 决策生成 VLM 调用失败 (attempt {attempt + 1}): {e}"
                )
                break

            raw_text = result["answer"].strip()
            meta_total = self._merge_meta(meta_total, self._extract_meta(result))
            meta_total["calls"] += 1
            meta_total["retries"] += int(attempt > 0)

            logger.info(
                f"[CantorEngine] 决策原始输出 (attempt {attempt + 1}): {raw_text[:200]}"
            )
            image_summary, principle_analysis, rationale, sub_tasks = (
                self._parse_decision(raw_text)
            )
            if sub_tasks:
                break

        if not sub_tasks:
            # 取证: 打印最终导致兜底的模型原文 (若首次调用即异常则原文为空)
            if raw_text and not vlm_error:
                logger.warning(
                    "[CantorEngine] 决策解析失败 → 兜底单专家 (qid=%s). 最后原文前1200字符:\n%s",
                    question.qid,
                    raw_text[:1200],
                )
            if vlm_error and not rationale:
                rationale = f"VLM error: {vlm_error}"
            sub_tasks = self._fallback_subtasks(question)

        return image_summary, principle_analysis, sub_tasks, rationale, meta_total

    @staticmethod
    def _load_decision(raw_text: str) -> Optional[Dict[str, Any]]:
        """
        宽容地从模型输出中提取并解析决策 JSON 对象。

        依次尝试:
          1. 原文直接 json.loads
          2. 提取 ```json ... ``` 围栏块内容
          3. 截取第一个 '{' 到最后一个 '}' 的子串
        任一成功且结果为 dict 即返回; 全部失败返回 None。
        """
        cleaned = re.sub(r"<think>.*?</think>", " ", raw_text or "", flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"</?think>", " ", cleaned, flags=re.IGNORECASE)
        candidates: List[str] = [cleaned]
        fence = re.search(
            r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE
        )
        if fence:
            candidates.append(fence.group(1))
        s = cleaned.find("{")
        e = cleaned.rfind("}")
        if s != -1 and e > s:
            candidates.append(cleaned[s : e + 1])

        for c in candidates:
            text = (c or "").strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    return obj
            except (json.JSONDecodeError, ValueError, TypeError):
                # Common provider variants: trailing commas and Python-style
                # single quoted dicts.  These repairs are restricted to the
                # extracted object and never alter the prompt or trace.
                repaired = re.sub(r",\s*([}\]])", r"\1", text)
                try:
                    obj = json.loads(repaired)
                    if isinstance(obj, dict):
                        return obj
                except (json.JSONDecodeError, ValueError, TypeError):
                    try:
                        obj = ast.literal_eval(repaired)
                        if isinstance(obj, dict):
                            return obj
                    except (SyntaxError, ValueError, TypeError):
                        pass

                # If the response contains a valid object followed by prose,
                # decode only the first object instead of using the last brace.
                try:
                    start = text.find("{")
                    if start >= 0:
                        obj, _ = json.JSONDecoder().raw_decode(text[start:])
                        if isinstance(obj, dict):
                            return obj
                except (json.JSONDecodeError, ValueError, TypeError):
                    pass
        return None

    @staticmethod
    def _normalize_expert_name(value: Any) -> Optional[str]:
        if not isinstance(value, str):
            return None
        text = re.sub(r"\s+", " ", value.strip().strip("`*[]()"))
        aliases = {
            "textintel": "TextIntel Extractor",
            "text intel": "TextIntel Extractor",
            "objectquant": "ObjectQuant Locator",
            "object quant": "ObjectQuant Locator",
            "visioniq": "VisionIQ Analyst",
            "vision iq": "VisionIQ Analyst",
            "chartsense": "ChartSense Expert",
            "chart sense": "ChartSense Expert",
        }
        low = text.lower()
        for alias, canonical in aliases.items():
            if alias in low:
                return canonical
        for canonical in ("TextIntel Extractor", "ObjectQuant Locator",
                          "VisionIQ Analyst", "ChartSense Expert"):
            if canonical.lower() in low:
                return canonical
        return None

    @classmethod
    def _extract_subtasks_from_text(cls, raw_text: str) -> List[Tuple[str, str]]:
        """Recover expert tasks from provider prose/markdown when JSON is broken."""
        text = re.sub(r"<think>.*?</think>", " ", raw_text or "", flags=re.DOTALL | re.IGNORECASE)
        names = r"TextIntel\s*Extractor|ObjectQuant\s*Locator|VisionIQ\s*Analyst|ChartSense\s*Expert"
        pattern = re.compile(
            rf"(?:^|\n|[-*•]\s*)(?:\d+[.)]\s*)?(?:[\"'`])?({names})(?:[\"'`])?\s*[:：\-–—]\s*(.+?)(?=\n|$)",
            re.IGNORECASE,
        )
        found: List[Tuple[str, str]] = []
        seen = set()
        for match in pattern.finditer(text):
            module = cls._normalize_expert_name(match.group(1))
            task = re.sub(r"[\"'`]+$", "", match.group(2).strip())
            if module and task and module not in seen:
                found.append((module, task))
                seen.add(module)
            if len(found) >= 3:
                break
        return found

    @staticmethod
    def _parse_decision(raw_text: str) -> Tuple[str, str, str, List[Tuple[str, str]]]:
        """解析决策 JSON，提取 image_summary / principle_analysis / decision / sub-tasks。
        JSON 缺失/损坏时退回正则提取子任务。
        返回: (image_summary, principle_analysis, rationale, sub_tasks)
        """
        decision = CantorEngine._load_decision(raw_text)
        if decision is None:
            logger.info("[CantorEngine] Decision JSON unavailable; extracting tasks from provider text")
            decision = {"decision": raw_text, "sub-tasks": []}
            decision["sub-tasks"] = [f"{module}: {task}"
                                     for module, task in CantorEngine._extract_subtasks_from_text(raw_text)]

        image_summary = decision.get("image_summary", "")
        principle_analysis = decision.get("principle_analysis", "")
        rationale = decision.get("decision", "")

        # 兼容 sub-tasks / sub_tasks / subtasks 三种键名
        raw_sub_tasks = decision.get(
            "sub-tasks",
            decision.get("sub_tasks", decision.get("subtasks",
                        decision.get("tasks", decision.get("expert_tasks", [])))),
        )
        if isinstance(raw_sub_tasks, str):
            raw_sub_tasks = [raw_sub_tasks]
        if not isinstance(raw_sub_tasks, list):
            raw_sub_tasks = []
        valid_modules = {
            "TextIntel Extractor",
            "ObjectQuant Locator",
            "VisionIQ Analyst",
            "ChartSense Expert",
        }
        sub_tasks: List[Tuple[str, str]] = []
        for st in raw_sub_tasks[:3]:  # 最多 3 个
            module: Optional[str] = None
            task: Optional[str] = None
            if isinstance(st, dict):
                # 对象形式: {"module"/"expert": ..., "task"/"description": ...}
                module = st.get("module") or st.get("expert")
                task = st.get("task") or st.get("description")
            elif isinstance(st, str):
                match = re.match(
                    r"(?:[-*•]\s*)?(?:\d+[.)]\s*)?(TextIntel\s*Extractor|ObjectQuant\s*Locator|VisionIQ\s*Analyst|ChartSense\s*Expert)\s*[:：\-–—]\s*(.+)",
                    st, re.IGNORECASE,
                )
                if match:
                    module, task = CantorEngine._normalize_expert_name(match.group(1)), match.group(2).strip()
            if module in valid_modules and task:
                sub_tasks.append((module, str(task).strip()))

        # Some providers return a JSON object with an unusable task field but
        # include the expert assignments in surrounding prose.  Recover those
        # assignments before the caller decides to spend a retry.
        if not sub_tasks and raw_text:
            sub_tasks = CantorEngine._extract_subtasks_from_text(raw_text)

        return image_summary, principle_analysis, rationale, sub_tasks

    @staticmethod
    def _fallback_subtasks(question: Question) -> List[Tuple[str, str]]:
        """兜底：用 task_type 映射单个默认专家。"""
        expert = TASK_TO_EXPERT.get(question.task_type, "VisionIQ Analyst")
        return [(expert, f"Analyze the image and answer: {question.question_text}")]

    # ------------------------------------------------------------------
    # 阶段2: 专家执行 (VLM × N)
    # ------------------------------------------------------------------

    def _expert_execution(
        self,
        question: Question,
        model_name: str,
        demos: List[Demonstration],
        sub_tasks: List[Tuple[str, str]],
    ) -> Tuple[Dict[str, str], Dict[str, Any]]:
        expert_answers: Dict[str, str] = {}
        total_meta = {"tokens": 0, "cost": 0.0, "latency": 0.0, "calls": 0, "errors": 0, "retries": 0}

        for idx, (expert_name, task_text) in enumerate(sub_tasks, 1):
            logger.info(f"[CantorEngine]   专家 {idx}/{len(sub_tasks)}: {expert_name}")
            user_prompt = (
                f"## Your Expert Role: {expert_name}\n"
                f"## Your Sub-Task: {task_text}\n\n"
                f"Execute this sub-task using the image."
            )
            try:
                result = self.vlm_client.call_with_image(
                    model_name=model_name,
                    system_prompt=(
                        f"You are a {expert_name}. Execute the assigned sub-task based on the image. "
                        f"Return only the core result, no extra commentary."
                    ),
                    user_prompt=user_prompt,
                    image_path=question.image_path or "",
                )
                expert_answers[expert_name] = result["answer"]
                total_meta = self._merge_meta(total_meta, self._extract_meta(result))
                total_meta["calls"] += 1
            except Exception as e:
                provider_stop.raise_if_stopped(e)
                logger.warning(f"[CantorEngine] 专家 {expert_name} 执行失败: {e}")
                expert_answers[expert_name] = f"Error: {e}"
                total_meta["calls"] += 1
                total_meta["errors"] += 1

        return expert_answers, total_meta

    @staticmethod
    def _find_expert_example(demos: List[Demonstration], expert_name: str) -> str:
        """从 demo trace 中找同名专家的历史答案作为 few-shot。"""
        for demo in demos:
            if demo.trace and expert_name in demo.trace.expert_answers:
                answer = demo.trace.expert_answers[expert_name]
                if answer:
                    return f"[{expert_name}]: {answer}"
        return ""

    # ------------------------------------------------------------------
    # 阶段3: 汇总 (纯代码)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_summary(
        rationale: str,
        sub_tasks: List[Tuple[str, str]],
        expert_answers: Dict[str, str],
    ) -> str:
        parts = [rationale if rationale.startswith("Rationale:") else f"Rationale: {rationale}"]
        for expert_name, task_text in sub_tasks:
            answer = expert_answers.get(expert_name, "")
            parts.append(f"- {expert_name} (task: {task_text}) → Answer: {answer}")
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # 阶段4: 最终答案合成 (VLM)
    # ------------------------------------------------------------------

    def _final_synthesis(
        self,
        question: Question,
        model_name: str,
        demos: List[Demonstration],
        expert_answers: Dict[str, str],
        supplementary_information: str,
    ) -> Tuple[str, Dict[str, Any]]:
        answers_text = "\n".join(
            f"[{exp}]: {ans}" for exp, ans in expert_answers.items()
        )

        choice_text = ""
        if question.choices:
            choice_text = "\nOptions:\n" + "\n".join(question.choices)

        user_prompt = (
            f"## Task: Final Answer Synthesis\n"
            f"{question.question_text}{choice_text}\n\n"
            f"## Expert Answers (multi-expert collaboration):\n"
            f"{answers_text or '(none)'}\n\n"
            f"## Supplementary Information:\n{supplementary_information}\n\n"
            f"---\n"
            f"Synthesize the above information and provide the final answer. "
            f"Prioritize your own reasoning — do not blindly trust expert answers if they conflict. "
            f"For multiple choice: output ONLY the answer letter (e.g., A). "
            f"For free-form: output the final value with brief reasoning."
        )

        if not _FORCE_FINAL_LINE:
            meta_total = {
                "tokens": 0, "cost": 0.0, "latency": 0.0, "calls": 0,
                "errors": 0, "retries": 0, "finish_reasons": [],
                "empty_attempts": 0, "answer_source": "synthesis",
            }
            try:
                result = self.vlm_client.call_with_image(
                    model_name=model_name,
                    system_prompt=FINAL_SYNTHESIS_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    image_path=question.image_path or "",
                    max_tokens=FINAL_SYNTHESIS_MAX_TOKENS,
                )
            except Exception as e:
                provider_stop.raise_if_stopped(e)
                logger.warning(
                    f"[CantorEngine] 最终合成 VLM 调用失败 (qid={question.qid}, "
                    f"backbone={model_name}): {e}"
                )
                meta_total["calls"] += 1
                meta_total["errors"] += 1
                answer, source = self._fallback_answer(question, expert_answers)
                meta_total["answer_source"] = source
                return answer, meta_total
            answer = (result["answer"] or "").strip()
            meta_total = self._merge_meta(meta_total, self._extract_meta(result))
            meta_total["calls"] += 1
            if not answer:
                meta_total["empty_attempts"] += 1
                answer, source = self._fallback_answer(question, expert_answers)
                meta_total["answer_source"] = source
            return answer, meta_total

        # ==== 强制"Final Answer: X"单行模式 (FORCE_FINAL_ANSWER_LINE=True) ====
        # 目标: 收敛长文本。最多 3 次调用:
        #   1) 严格要求单行 Final Answer
        #   2) 输出仍是长文本/空/截断 -> 追加纠错指令
        #   3) 仍失败 -> 精简应急 prompt (只保留题目、选项、专家答案)
        # 全部失败时用专家答案做确定性兜底, 保证 final_answer 非空。
        meta_total = {
            "tokens": 0, "cost": 0.0, "latency": 0.0, "calls": 0,
            "errors": 0, "retries": 0, "finish_reasons": [],
            "empty_attempts": 0, "answer_source": "synthesis",
        }
        answer = ""
        example = "B" if question.question_type == "multi_choice" else "12"
        for attempt in range(FINAL_SYNTHESIS_MAX_ATTEMPTS):
            sys_prompt = FINAL_SYNTHESIS_SYSTEM_PROMPT_STRICT
            if attempt == 1:
                cur_prompt = user_prompt + FINAL_SYNTHESIS_RETRY_SUFFIX.format(
                    example=example)
                logger.warning(
                    "[CantorEngine] 最终答案为空/疑似长文本/截断, 纠错重试 "
                    "(attempt %d/%d, qid=%s)",
                    attempt + 1, FINAL_SYNTHESIS_MAX_ATTEMPTS, question.qid,
                )
            elif attempt >= 2:
                cur_prompt = (
                    f"{question.question_text}{choice_text}\n\n"
                    f"## Expert Answers:\n{answers_text or '(none)'}\n\n"
                    f"Output ONLY one line in exactly this format:\n"
                    f"Final Answer: {example}\n"
                    f"Replace {example!r} with the actual answer. "
                    f"Do not reason, explain, or add any other text."
                )
                logger.warning(
                    "[CantorEngine] 最终答案仍为空/截断, 使用精简应急 prompt "
                    "(attempt %d/%d, qid=%s)",
                    attempt + 1, FINAL_SYNTHESIS_MAX_ATTEMPTS, question.qid,
                )
            else:
                cur_prompt = user_prompt
            try:
                result = self.vlm_client.call_with_image(
                    model_name=model_name,
                    system_prompt=sys_prompt,
                    user_prompt=cur_prompt,
                    image_path=question.image_path or "",
                    max_tokens=FINAL_SYNTHESIS_MAX_TOKENS,
                )
            except Exception as e:
                provider_stop.raise_if_stopped(e)
                logger.warning(
                    f"[CantorEngine] 最终合成 VLM 调用失败 (qid={question.qid}, "
                    f"backbone={model_name}): {e}"
                )
                meta_total["calls"] += 1
                meta_total["errors"] += 1
                meta_total["retries"] += int(attempt > 0)
                # 余额/鉴权类错误重试无意义; 其余异常继续下一次尝试
                if "fatal provider error" in str(e):
                    break
                continue
            raw = (result["answer"] or "").strip()
            finish_reason = result.get("finish_reason")
            meta_total = self._merge_meta(meta_total, self._extract_meta(result))
            meta_total["calls"] += 1
            meta_total["retries"] += int(attempt > 0)
            if not raw:
                meta_total["empty_attempts"] += 1
                logger.warning(
                    "[CantorEngine] 最终合成为空 "
                    "(attempt %d/%d, qid=%s, finish_reason=%s)",
                    attempt + 1, FINAL_SYNTHESIS_MAX_ATTEMPTS,
                    question.qid, finish_reason,
                )
                continue
            # 保留最近一次非空输出: 后续尝试若为空, 不覆盖它
            answer = raw
            # 已合规(短答案且未截断, 或含 Final Answer 行)则结束
            if ("final answer" in answer.lower()) or (
                    len(answer) <= 60 and finish_reason != "length"):
                break
            logger.warning(
                "[CantorEngine] 最终答案疑似长文本/截断 "
                "(attempt %d/%d, qid=%s, finish_reason=%s, len=%d)",
                attempt + 1, FINAL_SYNTHESIS_MAX_ATTEMPTS,
                question.qid, finish_reason, len(answer),
            )

        if not answer.strip():
            answer, source = self._fallback_answer(question, expert_answers)
            meta_total["answer_source"] = source
            logger.warning(
                "[CantorEngine] 最终合成连续失败, 使用 %s 兜底 (qid=%s)",
                source, question.qid,
            )
        return answer, meta_total

    @staticmethod
    def _fallback_answer(
        question: Question,
        expert_answers: Dict[str, str],
    ) -> Tuple[str, str]:
        """确定性兜底: 从专家答案里恢复一个非空答案。

        仅在合成阶段多次失败/空答时调用, 不再发起 API 请求。
        """
        from src.online.answer_extractor import regex_final_answer

        parsed: List[str] = []
        for raw in expert_answers.values():
            text = str(raw or "").strip()
            if not text or text.startswith("Error:"):
                continue
            value, ok = regex_final_answer(
                text, question, terminal_answer_parse=True)
            if ok:
                parsed.append(value)
        if parsed:
            counts = Counter(parsed)
            return counts.most_common(1)[0][0], "expert_consensus"
        for raw in expert_answers.values():
            text = str(raw or "").strip()
            if text and not text.startswith("Error:"):
                return text[:200], "expert_answer"
        return SYNTHESIS_UNAVAILABLE_ANSWER, "unavailable"

    # ------------------------------------------------------------------
    # Demo few-shot 格式化
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_decision_demos(demos: List[Demonstration]) -> None:
        """Validate the complete k=3 DecisionDemoView boundary.

        Historical code used ``demos[:3]`` and skipped records with missing
        traces.  That made ``selected_demo_ids`` differ from the IDs actually
        sent to the provider.  The formal protocol has a fixed ``demo_k=3``
        and forbids silent truncation, so malformed records are a local data
        error and must fail before any API call.
        """
        for demo in demos:
            image_path = demo.question.image_path
            if not image_path or not Path(image_path).is_file():
                raise ValueError(
                    f"Decision demo {demo.drid!r} has no readable image"
                )
            if demo.trace is None or not demo.trace.sub_tasks:
                raise ValueError(
                    f"Decision demo {demo.drid!r} lacks a Cantor decision trace"
                )

    @staticmethod
    def _format_decision_demo_parts(demos: List[Demonstration], max_demos: int = 3) -> List[Dict[str, str]]:
        """Build interleaved Demo image/text parts for Decision Generation."""
        if len(demos) > max_demos:
            raise ValueError(
                f"Decision demo count exceeds formatter limit: {len(demos)} > {max_demos}"
            )
        parts: List[Dict[str, str]] = []
        for demo in demos:
            parts.append({"type": "text", "text": f"\n===== DEMONSTRATION {demo.question.qid} =====\n"})
            parts.append({"type": "image", "path": demo.question.image_path or ""})
            lines = [f"Question: {demo.question.question_text[:120]}"]
            if demo.trace.image_summary:
                lines.append(f"Image Summary: {demo.trace.image_summary}")
            if demo.trace.principle_analysis:
                lines.append(f"Principle Analysis: {demo.trace.principle_analysis}")
            lines.append(f"Decision: {demo.trace.decision_rationale or ''}")
            for expert, task in demo.trace.sub_tasks:
                lines.append(f"  - {expert}: {task}")
            parts.append({"type": "text", "text": "\n".join(lines)})
        return parts

    @staticmethod
    def _format_decision_demos(demos: List[Demonstration], max_demos: int = 3) -> str:
        """Text-only compatibility formatter for diagnostics and old callers."""
        parts = CantorEngine._format_decision_demo_parts(demos, max_demos=max_demos)
        return "\n".join(p.get("text", "") for p in parts if p.get("type") == "text")

    @staticmethod
    def _format_synthesis_demos(demos: List[Demonstration], max_demos: int = 1) -> str:
        """把 demo 的最终答案格式化为合成阶段 few-shot。"""
        lines: List[str] = []
        for demo in demos[:max_demos]:
            if demo.trace is None or not demo.trace.final_answer:
                continue
            lines.append(f"Example ({demo.question.qid}):")
            lines.append(f"Question: {demo.question.question_text[:120]}")
            lines.append(f"Final Answer: {demo.trace.final_answer}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 元数据
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_meta(result: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "tokens": result.get("tokens_used", 0),
            "cost": result.get("cost", 0.0),
            "latency": result.get("latency", 0.0),
            "finish_reason": result.get("finish_reason"),
        }

    @staticmethod
    def _record_stage(
        trace: CantorTrace,
        stage: str,
        meta: Dict[str, Any],
        calls: int = 1,
        errors: int = 0,
        retry_count: int = 0,
    ) -> None:
        calls = int(meta.get("calls", calls))
        errors = int(meta.get("errors", errors))
        retry_count = int(meta.get("retries", retry_count))
        trace.stage_calls[stage] = trace.stage_calls.get(stage, 0) + calls
        trace.stage_tokens[stage] = trace.stage_tokens.get(stage, 0) + int(meta.get("tokens", 0))
        trace.stage_cost[stage] = trace.stage_cost.get(stage, 0.0) + float(meta.get("cost", 0.0))
        trace.stage_latency[stage] = trace.stage_latency.get(stage, 0.0) + float(meta.get("latency", 0.0))
        trace.stage_errors[stage] = trace.stage_errors.get(stage, 0) + errors
        trace.retry_count += retry_count
        CantorEngine._accumulate(trace, meta)

    @staticmethod
    def _merge_meta(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
        finish_reasons = list(base.get("finish_reasons", []))
        if "finish_reason" in extra:
            finish_reasons.append(extra.get("finish_reason"))
        finish_reasons.extend(extra.get("finish_reasons", []))
        return {
            "tokens": base.get("tokens", 0) + extra.get("tokens", 0),
            "cost": base.get("cost", 0.0) + extra.get("cost", 0.0),
            "latency": base.get("latency", 0.0) + extra.get("latency", 0.0),
            "calls": base.get("calls", 0) + extra.get("calls", 0),
            "errors": base.get("errors", 0) + extra.get("errors", 0),
            "retries": base.get("retries", 0) + extra.get("retries", 0),
            "finish_reasons": finish_reasons,
            "empty_attempts": (int(base.get("empty_attempts", 0))
                               + int(extra.get("empty_attempts", 0))),
            "answer_source": extra.get(
                "answer_source", base.get("answer_source", "synthesis")),
        }

    @staticmethod
    def _accumulate(trace: CantorTrace, meta: Dict[str, Any]) -> None:
        trace.total_tokens += meta.get("tokens", 0)
        trace.total_cost += meta.get("cost", 0.0)
        trace.total_latency += meta.get("latency", 0.0)


# ===== 调试入口 =====
if __name__ == "__main__":
    from src.offline.m1_dataloader import load_dataset

    print("===== Cantor 引擎: 真实模型调试 =====\n")

    # 加载第一道带图片的题目 (MathVista)
    train_qs, _ = load_dataset("mathvista", n_train=5)
    img_qs = [q for q in train_qs if q.image_path]
    if not img_qs:
        print("未找到带图片的题目，退出")
        sys.exit(0)
    q = img_qs[0]

    print(f"题目: {q.qid}")
    print(f"文本: {q.question_text[:120]}")
    print(f"图片: {q.image_path}")
    print(f"选项: {q.choices}")
    print(f"答案: {q.answer}")
    print()

    engine = CantorEngine()
    print("=== 开始 4 阶段 Cantor 推理 (Qwen3-VL) ===\n")
    trace = engine.run(q, "Qwen3-VL", selected_demos=[], expert_prior=None)

    print("\n=== CantorTrace 结果 ===")
    print(f"[阶段1] image_summary:      {trace.image_summary}")
    print(f"[阶段1] principle_analysis: {trace.principle_analysis}")
    print(f"[阶段1] decision_rationale: {trace.decision_rationale}")
    print(f"[阶段1] sub_tasks:          {trace.sub_tasks}")
    print(f"[阶段2] expert_answers:     {trace.expert_answers}")
    print(f"[阶段3] supplementary_info: {trace.supplementary_information[:300]}")
    print(f"[阶段4] final_answer:       {trace.final_answer}")
    print(f"标准答案:                   {q.answer}")
    print(f"tokens={trace.total_tokens}, cost={trace.total_cost:.4f}, latency={trace.total_latency:.2f}s")

    print("\n✓ Cantor 引擎调试完成")
