"""
VLM 客户端

封装对多模态大模型的 API 调用，支持 zero-shot 评测和带图像的自定义调用。

Provider 支持:
  - openai_compatible: 云端 API (阿里、智谱、DeepSeek 等)
  - local_vllm: 本地 vLLM/SGLang 部署
"""

import base64
import hashlib
import random
import re
import threading
import time
import warnings
from typing import Any, Dict, List, Optional

from openai import OpenAI
from src.utils import provider_stop

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (VLM_CLIENT_CONFIG, BACKBONE_MODELS, EVAL_MODE, RATE_LIMIT_BACKOFF,
                    PROVIDER_RATE_LIMIT_QPS, PROVIDER_RATE_LIMIT_QPS_DEFAULT)
from common.data_structures import Question


class _TokenBucket:
    """Thread-safe token bucket: at most ``rate`` acquisitions per second."""

    def __init__(self, rate: float, burst: int = 1):
        self.rate = max(0.05, float(rate))
        self.capacity = max(1, int(burst))
        self._tokens = float(self.capacity)
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            self._tokens = min(self.capacity,
                               self._tokens + (now - self._last) * self.rate)
            self._last = now
            if self._tokens < 1.0:
                wait = (1.0 - self._tokens) / self.rate
                time.sleep(wait)
                self._tokens = 0.0
                self._last = time.monotonic()
            else:
                self._tokens -= 1.0


_BUCKETS: Dict[str, _TokenBucket] = {}
_BUCKETS_LOCK = threading.Lock()


def _rate_limit_acquire(base_url: str) -> None:
    """Block until the provider's token bucket allows one more request."""
    base_url = base_url or ""
    with _BUCKETS_LOCK:
        bucket = _BUCKETS.get(base_url)
        if bucket is None:
            qps = PROVIDER_RATE_LIMIT_QPS_DEFAULT
            for needle, val in PROVIDER_RATE_LIMIT_QPS.items():
                if needle in base_url:
                    qps = val
                    break
            bucket = _TokenBucket(qps)
            _BUCKETS[base_url] = bucket
    bucket.acquire()


def _classify_provider_error(err_text: str) -> str:
    """Bucket a provider error string into a retry policy.

    Returns one of: ``fatal`` (balance/auth — stop), ``rate_limit`` (retry with
    long backoff), ``content_filter`` (do not retry), ``size`` (oversized image,
    do not retry here), ``other`` (exponential-backoff retry).
    """
    if ("balance" in err_text or "insufficient balance" in err_text
            or "余额不足" in err_text or "充值" in err_text
            or "unauthorized" in err_text or "invalid api key" in err_text
            or "error code: 401" in err_text or "error code: 402" in err_text):
        return "fatal"
    # Aliyun serves "insufficient_quota" as a 429 token-per-minute limit, not a
    # billing failure; treating it as fatal silently voids every question that
    # happens to land inside the limit window.
    if ("insufficient_quota" in err_text
            or "请求过于频繁" in err_text or "too many requests" in err_text
            or "rate limit" in err_text or "concurrency" in err_text
            or "error code: 429" in err_text):
        return "rate_limit"
    if ("敏感" in err_text or "content_filter" in err_text
            or "content policy" in err_text or "unsafe" in err_text
            or "会话已关闭" in err_text):
        return "content_filter"
    if ("multimodal file size" in err_text or "file size is too large" in err_text
            or "image too large" in err_text or "invalid image" in err_text):
        return "size"
    return "other"


# =====================================================================
# Zero-shot profile 的口径常量
#
# 为什么提成模块级: profile 产物必须能事后核对"锚点侧(M5)、demo 侧(M7)、
# 在线查询(M8)"是不是同一套口径。原先 demo_profiles.json 的 panel 只记了
# probe 名单和 prompt 版本号, **没记 max_tokens**; anchor_profiles.json 连版本号
# 都没有(裸 list); .git 是空目录。结果 2026-09-14 想核对 800 条 demo 是不是
# 在 max_tokens=1024 下收的, 无从查证 —— 而两侧口径不一致时, "最近邻"就是在
# 比两套不同分布下的向量。见 profile_provenance()。
# =====================================================================

ZERO_SHOT_SYSTEM_PROMPT = (
    "You are a helpful visual reasoning assistant. "
    "Answer the question based on the provided image and question text. "
    "Be concise and accurate."
)

ZERO_SHOT_USER_TEMPLATE = (
    "Question: {question_text}\n"
    "{choice_text}\n\n"
    "Please provide your answer. "
    "First output the answer (just the option letter for multiple choice), "
    "then on a new line output 'CONFIDENCE: <number>' where number is "
    "your confidence from 0 to 100."
)

# 语义版本号: 改上面两个模板时必须同步改, 否则指纹会骗人。
PROFILE_PROMPT_VERSION = "m8_zero_shot_confidence_v1"

# 模板内容的哈希: 即使忘了改版本号, 哈希也会变。
PROFILE_PROMPT_SHA256 = hashlib.sha256(
    (ZERO_SHOT_SYSTEM_PROMPT + "\x00" + ZERO_SHOT_USER_TEMPLATE).encode("utf-8")
).hexdigest()[:16]

# 解析与特征口径的版本号。改动以下任一处都要改:
#   _parse_answer_confidence / normalize_answer_for_agreement /
#   M8.build_profile 与 M5._build_profile 的汇总逻辑 / M9._profile_to_vector
PROFILE_PARSER_VERSION = "parse_v2_no_default_conf"
PROFILE_FEATURE_VERSION = "feat_v2_conf_valid_agreement_nvalid"


def profile_provenance(probe_models: Optional[List[Dict]] = None) -> Dict[str, Any]:
    """
    返回 profile 产物的口径指纹, 用于事后核对三处 profile 是否同口径。

    写入位置:
      * demo 侧  → demo_profiles.json 的 "panel"
      * 锚点侧   → anchor_profiles.panel.json (sidecar)
                   注: anchor_profiles.json 本体是裸 list, 有 12 处加载点,
                   包一层 dict 会全部加载失败, 所以用 sidecar。
      * 在线查询 → M8 现场构建, 口径即当前 config

    Returns
    -------
    Dict
        含 probe 名单、temperature、逐模型实际生效的 max_tokens、
        图片阈值、prompt 版本与哈希、parser / feature 版本等。
    """
    if probe_models is None:
        from config import PROBE_MODELS
        probe_models = PROBE_MODELS
    _global = VLM_CLIENT_CONFIG.get("max_tokens")

    def _effective(m):
        req = m.get("request_max_tokens", _global)
        cap = m.get("max_tokens")
        return min(req, int(cap)) if cap is not None else req

    return {
        "probe_models": [
            {"name": m["name"], "model_id": m.get("model_id", m["name"])}
            for m in probe_models
        ],
        "n_probe": len(probe_models),
        "temperature": VLM_CLIENT_CONFIG.get("temperature", 0.0),
        # 全局默认请求值。只对没写 request_max_tokens 的模型成立。
        "max_tokens": _global,
        # ↓ 真正发出去的逐模型值 —— 这才决定产物口径。
        # 旧版只记 cap, 而 internVL 是"全局 2048 + request_max_tokens 8192",
        # 单看 max_tokens=2048 会让人以为它跑在 2048, 属于误导。
        "per_model_effective_max_tokens": {
            m["name"]: _effective(m) for m in probe_models
        },
        "per_model_max_tokens_cap": {
            m["name"]: m["max_tokens"] for m in probe_models if "max_tokens" in m
        },
        "per_model_request_max_tokens": {
            m["name"]: m["request_max_tokens"] for m in probe_models
            if "request_max_tokens" in m
        },
        "image_data_uri_max_bytes": VLM_CLIENT_CONFIG.get("image_data_uri_max_bytes"),
        "profile_prompt_version": PROFILE_PROMPT_VERSION,
        "profile_prompt_sha256": PROFILE_PROMPT_SHA256,
        "profile_parser_version": PROFILE_PARSER_VERSION,
        "profile_feature_version": PROFILE_FEATURE_VERSION,
        "agreement_normalized": True,
    }


def _strip_thinking(raw: str) -> str:
    """
    剥掉模型输出里的思考块, 便于后续抽答案。

    处理:
      - `<think>...</think>` (MiniMax-M3 会用它包住整段推理)
      - 未闭合的 `<think>` / 单独的 `</think>`
      - `<|...|>` 这类特殊标记 (部分开源模型的 chat template 残留)

    保留此函数为模块级, 便于单测。
    """
    t = re.sub(r"<think>.*?</think>", " ", raw or "", flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"</?think>", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"<\|[^|]*\|>", " ", t)
    return t


def normalize_answer_for_agreement(
    answer: str,
    question_type: Optional[str] = None,
    choices: Optional[List[str]] = None,
) -> str:
    """
    把模型答案压成"可比较的短串", 供 profile 的 agreement / entropy 使用。

    为什么必须归一化
    ----------------
    原实现是 `Counter(answers)` —— **精确字符串匹配**。而 probe 面板里各模型的
    作答形态完全不同: internvl3.5 惯用整句 ("The perimeter ... = 10 cm."),
    Qwen / GLM 给裸字母或数字。这两者永远不可能相等。

    实测(800 条 demo): 243 条是"Qwen 与 GLM 精确一致、internVL 不等",
    其中 100 条 (41.2%) 的散文里确实含有那个短答案(词边界判据) —— 纯格式差异。
    未归一化时 agreement 均值 0.7454、"三模型全一致"只占 42.1%;
    按语义应分别是 0.8467 和 72.5%。

    抽取优先级 (选择题)
    ------------------
      1. 整串就是一个选项字母 / "(A)" / "A." / "A、"
      2. 文本里的 "(A)" "(a)" 括号形式 —— 取**最后**一个(结论通常在后)
      3. "answer is A" / "option A" / "choice: A" 这类
      4. 整串等于某个选项内容 (忽略大小写/空白)
      5. 文本里**唯一**地含有某个选项内容
      6. 退化: 抽最后一个数字
    非选择题: 抽最后一个数字; 再退化则压空白小写取前 40 字符。

    Parameters
    ----------
    answer : str
        模型原始答案 (已由 _parse_answer_confidence 抽出的那一小段)。
    question_type : Optional[str]
        "multi_choice" / "free_form"。
    choices : Optional[List[str]]
        选项**内容**列表 (不含字母前缀, 与 Question.choices 一致)。

    Returns
    -------
    str
        归一化后的短串; 输入为空时返回 ""。
    """
    text = (answer or "").strip()
    if not text:
        return ""
    # 去掉 markdown 强调、引号、首尾标点
    t = re.sub(r"[*_`]+", "", text).strip()
    t = t.strip("\"'“”‘’").strip()
    if not t:
        return ""

    def _squash(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower().rstrip(".。")

    if question_type == "multi_choice" and choices:
        n = len(choices)
        letters = [chr(ord("A") + i) for i in range(n)]

        # 1) 整串就是一个字母
        m = re.fullmatch(r"[\(\[]?\s*([A-Za-z])\s*[\)\]]?\s*[.。、,:：]?", t)
        if m and m.group(1).upper() in letters:
            return m.group(1).upper()

        # 2) 括号形式, 取最后一个
        hits = [h.upper() for h in re.findall(r"[\(\[]\s*([A-Za-z])\s*[\)\]]", t)]
        hits = [h for h in hits if h in letters]
        if hits:
            return hits[-1]

        # 3) "answer is A" 这类
        hits = [h.upper() for h in re.findall(
            r"(?i)\b(?:answer|option|choice)\b\s*(?:is|:)?\s*[\(\[]?\s*([A-Za-z])\b", t)]
        hits = [h for h in hits if h in letters]
        if hits:
            return hits[-1]

        # 4) 整串等于某个选项内容
        sq = _squash(t)
        for i, c in enumerate(choices):
            if sq and sq == _squash(str(c)):
                return letters[i]

        # 5) 唯一地含有某个选项内容 (答案比选项长)
        hit_idx = [i for i, c in enumerate(choices)
                   if len(_squash(str(c))) >= 2 and _squash(str(c)) in sq]
        if len(hit_idx) == 1:
            return letters[hit_idx[0]]

        # 5b) 反过来: 答案比选项短, 被**唯一一个**选项内容包含
        #     (例: 选项 "Around 21%", 模型只答 "21%")
        short_idx = [i for i, c in enumerate(choices)
                     if len(sq) >= 2 and sq in _squash(str(c))]
        if len(short_idx) == 1:
            return letters[short_idx[0]]

        # 选择题的答案空间就是选项字母。映射不到就明确返回"未知" ——
        # **不要**再退化去抽数字: 实测那样会让 internVL 的 141 条选择题答案
        # 变成 '3'/'2'/'4' 这种非选项值, 既无法与任何字母相等, 又可能让两条
        # 都抽到数字的答案"假一致"。
        return ""

    # 数值: 取最后一个数字 (含负号、小数、千分位)
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", t)
    if nums:
        v = nums[-1].replace(",", "")
        try:
            f = float(v)
            return str(int(f)) if f == int(f) else str(round(f, 4))
        except ValueError:
            return v

    return _squash(t)[:40]


class VLMClient:
    """
    统一的多模态大模型 API 客户端。

    负责根据模型配置创建 OpenAI-compatible 客户端，
    处理图像编码、prompt 构造、调用、重试和结果解析。

    Parameters
    ----------
    config : Optional[Dict]
        VLM 调用配置，默认使用 VLM_CLIENT_CONFIG。
    model_list : Optional[List[Dict]]
        模型注册列表，默认使用 BACKBONE_MODELS。
        """

    def __init__(
        self,
        config: Optional[Dict] = None,
        model_list: Optional[List[Dict]] = None,
    ) -> None:
        self.config = config or VLM_CLIENT_CONFIG
        self.model_list = model_list or BACKBONE_MODELS

        # 构建 model_name → model_info 映射
        self._model_info: Dict[str, Dict] = {}
        for m in self.model_list:
            self._model_info[m["name"]] = m

        # 延迟创建的 OpenAI client 缓存
        self._clients: Dict[str, OpenAI] = {}

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def call_zero_shot(
        self,
        model_name: str,
        question: Question,
    ) -> Dict[str, Any]:
        """
        对指定模型和题目执行 zero-shot 评测。

        Parameters
        ----------
        model_name : str
            模型名称 (需在 model_list 中注册)。
        question : Question
            待评测的题目。

        Returns
        -------
        Dict
            {
                "answer": str,          # 模型输出答案
                "confidence": float,    # 置信度 0~1
                "tokens_used": int,     # 消耗 token 数
                "cost": float,          # 预估成本
                "latency": float,       # 调用耗时 (秒)
                "format_ok": bool,      # 输出格式是否符合预期
                "visual_ground": float, # 视觉锚定质量 0~1
            }
        """
        system_prompt, user_prompt = self._build_zero_shot_prompt(question)
        raw_answer, tokens_used, cost, latency, finish_reason = self._call_api(
            model_name, system_prompt, user_prompt, question.image_path
        )
        answer, confidence, format_ok = self._parse_answer_confidence(raw_answer)
        visual_ground = self._estimate_visual_ground(raw_answer)

        return {
            "answer": answer,
            "confidence": confidence,
            "tokens_used": tokens_used,
            "cost": cost,
            "latency": latency,
            "format_ok": format_ok,
            "visual_ground": visual_ground,
            "finish_reason": finish_reason,
        }

    def call_with_image(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        image_path: Optional[str],
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        带图像的自定义 API 调用。

        Parameters
        ----------
        model_name : str
            模型名称。
        system_prompt : str
            系统提示。
        user_prompt : str
            用户提示。
        image_path : Optional[str]
            图片路径，可为 None。
        max_tokens : Optional[int]
            本调用覆盖的 max_tokens 上限; None 时用 VLM_CLIENT_CONFIG。

        Returns
        -------
        Dict
            {
                "answer": str,
                "tokens_used": int,
                "cost": float,
                "latency": float,
            }
        """
        raw_answer, tokens_used, cost, latency, finish_reason = self._call_api(
            model_name, system_prompt, user_prompt, image_path, max_tokens=max_tokens
        )
        return {
            "answer": raw_answer,
            "tokens_used": tokens_used,
            "cost": cost,
            "latency": latency,
            "finish_reason": finish_reason,
        }

    def call_with_multimodal_parts(
        self,
        model_name: str,
        system_prompt: str,
        parts: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Call a VLM with interleaved text and image parts.

        ``parts`` uses ``{"type": "text", "text": ...}`` and
        ``{"type": "image", "path": ...}``. This keeps Demo image order
        explicit in the Decision prompt while preserving call_with_image's
        backwards-compatible API.
        """
        raw_answer, tokens_used, cost, latency, finish_reason = self._call_api(
            model_name,
            system_prompt,
            "",
            image_path=None,
            max_tokens=max_tokens,
            content_parts=parts,
        )
        return {
            "answer": raw_answer,
            "tokens_used": tokens_used,
            "cost": cost,
            "latency": latency,
            "finish_reason": finish_reason,
        }

    # ------------------------------------------------------------------
    # 内部：API 调用
    # ------------------------------------------------------------------

    def _get_client(self, model_name: str) -> OpenAI:
        """根据模型名获取或创建 OpenAI 客户端。"""
        if model_name not in self._clients:
            if model_name not in self._model_info:
                raise ValueError(
                    f"模型 '{model_name}' 未在 model_list 中注册。"
                    f"可用模型: {list(self._model_info.keys())}"
                )
            info = self._model_info[model_name]
            # 逐模型超时覆盖 (2026-09-18 加)。
            # 为什么: 全局 300s 对 internvl 太紧 —— 它思维链很长, 冒烟实测单次
            # 就要 151.7s, 难题上会超过 300s, 于是 3 次重试全超时、槽位变 ERROR,
            # 而且是**静默**进 profile 缓存 (实测 200 题里坏了 7 题)。
            # client 本来就是逐模型创建的, 所以覆盖只在条目里加一个 "timeout" 键。
            self._clients[model_name] = OpenAI(
                api_key=info.get("api_key", ""),
                base_url=info.get("base_url", ""),
                timeout=self.config.get(
                    "timeout_override",
                    info.get("timeout", self.config.get("timeout", 120)),
                ),
                max_retries=0,  # 我们自己控制重试
                default_headers={
                    "X-Stainless-OS": "Windows",
                    "X-Stainless-Arch": "x64",
                },
            )
        return self._clients[model_name]

    def _call_api(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        image_path: Optional[str] = None,
        max_tokens: Optional[int] = None,
        content_parts: Optional[List[Dict[str, str]]] = None,
    ) -> tuple:
        """
        调用 VLM API，带自动重试。

        Parameters
        ----------
        max_tokens : Optional[int]
            本调用覆盖的 max_tokens; None 时用 VLM_CLIENT_CONFIG 默认值。

        Returns
        -------
        (content, tokens_used, cost, latency)
        """
        info = self._model_info[model_name]
        client = self._get_client(model_name)
        model_id = info.get("model_id", model_name)
        # Proactive per-provider rate limiting (token bucket) so concurrent
        # workers do not slam a provider into 429 / "请求过于频繁".
        _rate_limit_acquire(info.get("base_url", ""))

        max_retries = self.config.get("max_retries", 3)
        retry_delay_base = self.config.get("retry_delay_base", 2.0)
        temperature = self.config.get("temperature", 0.0)
        if max_tokens is None:
            # 逐模型请求值优先。为什么需要这个字段 (2026-09-14 加):
            #   条目里的 "max_tokens" 语义是**服务端上限** (cap), 走下面的 min()。
            #   GLM 的注释就是这么写的 ("该 API 的 max_tokens 上限 [1, 2048]")。
            #   于是"给某个模型单独加大预算"用 cap 是做不到的 —— cap 只会往下压。
            #   而 internVL 在 2048 下会截断在思维链中途 (demo 侧 213/800 写不出
            #   CONFIDENCE), 需要单独提到 8192。
            max_tokens = info.get(
                "request_max_tokens", self.config.get("max_tokens", 1024)
            )
        # 模型级上限 (如 GLM API 只允许 [1, 2048]), 调用方请求值超过时截断
        model_cap = info.get("max_tokens")
        if model_cap is not None:
            max_tokens = min(max_tokens, int(model_cap))

        # 构建 messages
        if content_parts is not None:
            messages = self._build_messages_from_parts(system_prompt, content_parts)
        else:
            messages = self._build_messages(system_prompt, user_prompt, image_path)

        last_error = None
        for attempt in range(max_retries):
            try:
                t_start = time.time()
                create_kwargs = {
                    "model": model_id,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                extra_body = info.get("extra_body")
                if extra_body:
                    create_kwargs["extra_body"] = extra_body
                provider_stop.check()
                response = client.chat.completions.create(**create_kwargs)
                latency = time.time() - t_start

                message = response.choices[0].message
                content = message.content or ""
                # Persist the provider finish reason so truncation ("length") is
                # observable instead of silently turning into an empty answer.
                finish_reason = getattr(response.choices[0], "finish_reason", None)

                if not content.strip():
                    # Reasoning models (DeepSeek/Qwen) put their chain of thought
                    # in reasoning_content.  When max_tokens is exhausted mid-thought
                    # the visible content is empty, which used to become a silent
                    # empty answer.  Keep the reasoning text as a last-resort raw
                    # output so the caller's extractor can still inspect it.
                    reasoning = getattr(message, "reasoning_content", None)
                    if reasoning is None:
                        extra = getattr(message, "model_extra", None) or {}
                        reasoning = extra.get("reasoning_content")
                    reasoning = str(reasoning or "").strip()
                    if reasoning:
                        warnings.warn(
                            f"[VLMClient] {model_name} 返回空 content "
                            f"(finish_reason={finish_reason}), 回退到 "
                            f"reasoning_content ({len(reasoning)} chars)."
                        )
                        content = reasoning

                usage = response.usage
                tokens_used = usage.total_tokens if usage else 0
                cost = self._calc_cost(model_name, tokens_used)
                provider_stop.record_request("ok", model=model_name, provider=info.get("base_url"),
                                             tokens=tokens_used, cost_units=cost, latency=latency)

                if not content.strip() and attempt + 1 < max_retries:
                    # A provider can return a 200 with no text at all.  Treat it
                    # as a transient empty completion instead of an answer.
                    delay = retry_delay_base * (2 ** attempt)
                    warnings.warn(
                        f"[VLMClient] {model_name} 返回空 content "
                        f"(finish_reason={finish_reason}), "
                        f"{delay:.1f}s 后重试..."
                    )
                    time.sleep(delay)
                    continue

                return content, tokens_used, cost, latency, finish_reason

            except Exception as e:
                provider_stop.raise_if_stopped(e, model=model_name, provider=info.get("base_url"))
                provider_stop.record_request("api_error", model=model_name, provider=info.get("base_url"),
                                             status_code=getattr(e, "status_code", None))
                last_error = e
                # Classify instead of treating every error uniformly:
                #   fatal / content_filter / size -> do not retry here
                #   rate_limit -> long jittered backoff, more attempts
                #   other      -> exponential backoff
                kind = _classify_provider_error(str(e).lower())
                if kind == "fatal":
                    raise RuntimeError(
                        f"[VLMClient] {model_name} fatal provider error "
                        f"(balance/auth) -- stopping, not retrying: {e}"
                    ) from e
                if kind == "content_filter":
                    raise RuntimeError(
                        f"[VLMClient] {model_name} content_filtered: {e}"
                    ) from e
                if kind == "size":
                    raise RuntimeError(
                        f"{model_name} non-retryable multimodal input error: {e}"
                    ) from e
                attempt_limit = (
                    len(RATE_LIMIT_BACKOFF) + 1 if kind == "rate_limit" else max_retries)
                if attempt + 1 < attempt_limit:
                    if kind == "rate_limit":
                        delay = RATE_LIMIT_BACKOFF[min(attempt, len(RATE_LIMIT_BACKOFF) - 1)]
                        delay += random.uniform(0.0, 1.5)
                    else:
                        delay = retry_delay_base * (2 ** attempt)
                    import traceback
                    full_tb = traceback.format_exc()
                    warnings.warn(
                        f"[VLMClient] {model_name} API 调用失败 "
                        f"({kind}, 尝试 {attempt + 1}/{attempt_limit}): {e}. "
                        f"{delay:.1f}s 后重试...\n{full_tb}"
                    )
                    time.sleep(delay)

        raise RuntimeError(
            f"[VLMClient] {model_name} API 调用在多次尝试后仍失败: {last_error}"
        )

    def _build_messages(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: Optional[str] = None,
    ) -> List[Dict]:
        """构造 OpenAI-compatible messages，可选附带图片。"""
        messages = [{"role": "system", "content": system_prompt}]

        if image_path and not os.path.isfile(image_path):
            raise FileNotFoundError(f"VLM request image not found: {image_path}")
        if image_path:
            image_base64, mime = self._encode_image_payload(image_path)

            user_content = [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_base64}"}},
                {"type": "text", "text": user_prompt},
            ]
        else:
            user_content = user_prompt

        messages.append({"role": "user", "content": user_content})
        return messages

    def _build_messages_from_parts(
        self,
        system_prompt: str,
        parts: List[Dict[str, str]],
    ) -> List[Dict]:
        """Build an OpenAI-compatible interleaved multimodal user message."""
        content = []
        for part in parts:
            kind = part.get("type")
            if kind == "text":
                content.append({"type": "text", "text": part.get("text", "")})
            elif kind == "image":
                path = part.get("path", "")
                if not path or not os.path.isfile(path):
                    raise FileNotFoundError(f"VLM request image not found: {path!r}")
                ext = os.path.splitext(path)[1].lower()
                mime = "image/png" if ext == ".png" else "image/jpeg"
                data, mime = self._encode_image_payload(path)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{data}"},
                })
            else:
                raise ValueError(f"Unsupported multimodal part type: {kind!r}")
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

    def _encode_image(self, image_path: str) -> str:
        """将图片编码为 base64 字符串。

        若原图过大 (base64 后会超过网关 data-uri 上限, 如 Qwen 20MiB),
        先用 PIL 等比压缩/重编码到安全尺寸, 其余图片保持原样。
        """
        encoded, _mime = self._encode_image_payload(image_path)
        return encoded

    def _encode_image_payload(self, image_path: str) -> tuple[str, str]:
        """Return ``(base64, mime)`` with a MIME type matching the bytes.

        Large PNGs are re-encoded as JPEG.  The previous implementation kept
        the original ``image/png`` MIME label after re-encoding, which caused
        provider-side ``-20048`` multimodal input errors even though the bytes
        themselves were valid.  Keeping encoding and MIME together prevents
        that mismatch.
        """
        with open(image_path, "rb") as f:
            data = f.read()

        max_bytes = self.config.get("image_data_uri_max_bytes", 20 * 1024 * 1024)
        # base64 膨胀约 4/3, 反推"原图不压缩也不超限"的阈值
        raw_threshold = int(max_bytes * 3 / 4)

        if len(data) <= raw_threshold:
            ext = os.path.splitext(image_path)[1].lower()
            mime = "image/png" if ext == ".png" else "image/jpeg"
            return base64.b64encode(data).decode("utf-8"), mime

        compressed = self._compress_image(image_path, raw_threshold)
        warnings.warn(
            f"[VLMClient] 图片 {os.path.basename(image_path)} 过大 "
            f"({len(data) / 1e6:.1f}MB, base64 超 {max_bytes / 1e6:.0f}MB 上限), "
            f"已压缩至 {len(compressed) / 1e6:.2f}MB 再发送"
        )
        return base64.b64encode(compressed).decode("utf-8"), "image/jpeg"

    @staticmethod
    def _compress_image(image_path: str, target_bytes: int) -> bytes:
        """
        用 PIL 把图片压缩到 target_bytes 以内 (JPEG 重编码 + 逐级缩小)。

        透明通道展平到白底; 不改变原始文件, 只影响发送给 API 的字节。
        """
        import io

        # PIL is optional in the mcot environment.  Prefer it when available,
        # but use OpenCV as a dependency-light fallback so a large image never
        # turns into a deterministic API failure merely because PIL is absent.
        try:
            from PIL import Image
        except ImportError:
            try:
                import cv2
                import numpy as np
            except ImportError as exc:
                raise RuntimeError(
                    "large image requires Pillow or OpenCV for compression"
                ) from exc
            # ``cv2.imread`` on Windows cannot reliably open non-ASCII paths;
            # read bytes first and decode from memory instead.
            raw_bytes = np.fromfile(image_path, dtype=np.uint8)
            raw = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if raw is None:
                raise RuntimeError(f"cannot decode image for compression: {image_path}")
            h, w = raw.shape[:2]
            scale = max(0.05, min(1.0, (target_bytes / max(1, os.path.getsize(image_path))) ** 0.5 * 0.8))
            size = (max(1, int(w * scale)), max(1, int(h * scale)))
            quality = 90
            for _ in range(10):
                resized = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
                if ok and len(encoded) <= target_bytes:
                    return encoded.tobytes()
                size = (max(1, int(size[0] * 0.7)), max(1, int(size[1] * 0.7)))
                quality = max(20, quality - 10)
            ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
            if not ok:
                raise RuntimeError(f"OpenCV JPEG encoding failed: {image_path}")
            return encoded.tobytes()

        with Image.open(image_path) as im:
            if im.mode in ("RGBA", "LA", "P"):
                rgba = im.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                img = background
            else:
                img = im.convert("RGB")

            # 初始缩放估计 (JPEG 压缩率远高于 PNG, 给保守系数)
            raw_size = max(1, os.path.getsize(image_path))
            scale = max(0.05, min(1.0, (target_bytes / raw_size) ** 0.5 * 0.8))
            size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
            quality = 90

            for _ in range(8):
                buf = io.BytesIO()
                img.resize(size, Image.LANCZOS).save(buf, format="JPEG", quality=quality)
                if buf.tell() <= target_bytes:
                    return buf.getvalue()
                # 仍超限: 缩小边长并降低质量, 继续迭代
                size = (max(1, int(size[0] * 0.7)), max(1, int(size[1] * 0.7)))
                quality = max(20, quality - 15)

            # 兜底: 用最低质量再压一次
            buf = io.BytesIO()
            img.resize(size, Image.LANCZOS).save(buf, format="JPEG", quality=20)
            return buf.getvalue()

    def _calc_cost(self, model_name: str, tokens_used: int) -> float:
        """根据 token 数和模型定价因子估算成本。"""
        info = self._model_info.get(model_name, {})
        cost_factor = info.get("cost", 1.0)
        return round(cost_factor * tokens_used / 1000.0, 6)

    # ------------------------------------------------------------------
    # 内部：Prompt 构造
    # ------------------------------------------------------------------

    def _build_zero_shot_prompt(self, question: Question) -> tuple:
        """
        构造 zero-shot 评测的 system/user prompt。

        模板定义在模块级 (ZERO_SHOT_SYSTEM_PROMPT / ZERO_SHOT_USER_TEMPLATE),
        这样 PROFILE_PROMPT_SHA256 才能真实对应**实际发出去的** prompt。
        """
        system_prompt = ZERO_SHOT_SYSTEM_PROMPT
        choice_text = ""
        if question.choices:
            choice_text = "\nChoices:\n" + "\n".join(question.choices)

        user_prompt = ZERO_SHOT_USER_TEMPLATE.format(
            question_text=question.question_text,
            choice_text=choice_text,
        )
        return system_prompt, user_prompt

    # ------------------------------------------------------------------
    # 内部：响应解析
    # ------------------------------------------------------------------

    def _parse_answer_confidence(self, raw: str) -> tuple:
        """
        从模型输出中解析答案和置信度。

        抽取优先级 (2026-09 修正):
            0. 先剥掉思考块 `<think>...</think>` (MiniMax 会用它包住整段推理)
            1. `ANSWER:` 标记
            2. **`CONFIDENCE:` 那一行之前的最后一行非空内容**
               ← 覆盖"先推理、末尾才给答案"的模型 (internVL / Intern-S2 等)
            3. 独占一行的选项字母 / 数值
            4. 首行非空 (旧行为兜底)

        为什么加第 2 条: 旧实现一律取首行, 对"思维链在前"的模型会抽出推理文字,
        既让 M5 的判分拿错东西去比, 也让 M8 的 agreement/entropy 完全失真。

        Returns
        -------
        (answer, confidence, format_ok)
        """
        raw = (raw or "").strip()
        text = _strip_thinking(raw)

        # 提取置信度
        conf_match = re.search(
            r'CONFIDENCE\s*[:：]\s*(\d+(?:\.\d+)?)', text, re.IGNORECASE
        )
        if conf_match:
            confidence = float(conf_match.group(1)) / 100.0
            confidence = round(max(0.0, min(1.0, confidence)), 4)
        else:
            # 无标记 → 0.0, **不再**给 0.5。
            # 旧实现给 0.5 的后果 (2026-09-14 实测): "没答出来" 与 "模型真报 50%"
            # 在产物里编码完全相同, 2400 个 probe 槽位里 221 个 (9.2%) 是假的 0.5,
            # 其中 demo 侧 internVL 213/800。而 0.5 会进 M9 特征向量的
            # mean(conf)/std(conf) 两维, 直接把这道题的 SVD 坐标带偏
            # (换成 0.0 时坐标余弦均值只剩 0.89, 最小 0.36)。
            # 现在用 format_ok=False + profile 的 slot_ok 来区分"没标记", 不再靠数值伪装。
            confidence = 0.0

        lines = [l.strip() for l in text.split('\n') if l.strip()]

        # 提取答案
        answer = ""
        ans_match = re.search(
            r'ANSWER\s*[:：]\s*(.{1,80})', text, re.IGNORECASE | re.DOTALL
        )
        if ans_match:
            answer = ans_match.group(1).strip().split('\n')[0].strip()
        elif conf_match:
            # CONFIDENCE 行之前的最后一行
            before = text[:conf_match.start()]
            bl = [l.strip() for l in before.split('\n') if l.strip()]
            if bl:
                answer = bl[-1]

        if not answer:
            # 找独占一行的选项字母或数值。
            # 字母范围从 [A-E] 扩到 [A-H]: MathVista 的选项数最多到 8
            # (train_questions 分布: 4→221, 2→146, 5→42, 3→14, 6→6, 7→3, 8→1),
            # 真值里实际出现过 F (2 条) 与 G (2 条)。原先只到 E, 这类答案
            # 在没有 CONFIDENCE 标记时会漏掉。上界只取到 H, 不引入 I/J
            # 这类容易在英文散文里独占一行的词。
            for pat in (r'[\(\[]?([A-Ha-h])[\)\]]?[.。]?', r'-?\d+(?:\.\d+)?%?'):
                for l in reversed(lines):
                    if re.fullmatch(pat, l):
                        answer = l
                        break
                if answer:
                    break

        if not answer:
            answer = lines[0] if lines else raw[:100]

        # 判断格式是否合规
        format_ok = bool(conf_match or ans_match)

        return answer, confidence, format_ok

    def _estimate_visual_ground(self, text: str) -> float:
        """
        根据模型回答是否引用视觉信息，估算视觉锚定质量。

        启发式: 检测回答中是否包含图像相关词汇。
        """
        text_lower = text.lower()
        visual_keywords = [
            "image", "picture", "figure", "diagram", "photo",
            "shown", "displayed", "depicted", "illustrated",
            "图中", "图像", "图片", "如图所示",
        ]
        hits = sum(1 for kw in visual_keywords if kw in text_lower)
        # 0 命中 → 0.3, 2+ 命中 → 0.9
        return round(min(0.9, 0.3 + 0.3 * hits), 4)


# ===== 快速入口 =====
if __name__ == "__main__":
    print("===== VLMClient 单元测试 =====\n")
    print("VLMClient 需要真实 API 密钥才能测试。")
    print(f"已注册模型 ({len(BACKBONE_MODELS)} 个):")
    for m in BACKBONE_MODELS:
        print(f"  - {m['name']} ({m.get('provider', '?')}) → {m.get('model_id', '?')}")

    # 创建客户端 (不实际调用)
    client = VLMClient()

    # 构造一个测试题目测试 prompt 构造
    from common.data_structures import Question
    test_q = Question(
        qid="test_1",
        image_path=None,
        question_text="What is shown in the image?",
        choices=["A. Cat", "B. Dog", "C. Bird", "D. Fish"],
        answer="B",
        question_type="multi_choice",
        task_type="视觉常识",
        difficulty=0.5,
    )

    sys_p, usr_p = client._build_zero_shot_prompt(test_q)
    print(f"\nZero-shot system prompt:\n{sys_p}")
    print(f"\nZero-shot user prompt:\n{usr_p}")

    print("\n✓ VLMClient 测试通过 (未实际调用 API)")
