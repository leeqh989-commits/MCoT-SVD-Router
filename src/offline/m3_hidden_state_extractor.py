"""
M3 Hidden-State 提取器
从 VLM 模型中提取题目的 hidden-state 向量，用于后续 SVD 分解。
"""
import os
import numpy as np
from typing import List, Optional

from PIL import Image

# 国内 HuggingFace 镜像加速 Qwen2.5-VL 下载
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from src.common.data_structures import Question
from src.config import HIDDEN_STATE_EXTRACTOR


class HiddenStateExtractor:
    """
    从 VLM 模型中提取 hidden-state 向量。

    Parameters
    ----------
    model_name : str
        VLM 模型名称或 HuggingFace 模型 ID，默认使用 config 中的配置。
    dim : int
        hidden-state 维度，默认 4096。
    device : str
        计算设备 "cuda" | "cpu" | "auto"。
    layer : int
        提取第几层 hidden-state，-1 表示最后一层。

    Attributes
    ----------
    model_name : str
        当前使用的模型名称。
    dim : int
        hidden-state 维度。
    """

    def __init__(
        self,
        model_name: str = None,
        dim: int = None,
        device: str = "auto",
        layer: int = None,
    ) -> None:
        self.model_name = model_name or HIDDEN_STATE_EXTRACTOR.get("model_name", "Qwen2.5-VL-7B")
        self.dim = dim or HIDDEN_STATE_EXTRACTOR.get("dim", 4096)
        self.device = device
        self.layer = layer if layer is not None else HIDDEN_STATE_EXTRACTOR.get("layer", -1)
        self._model = None
        self._processor = None

        self._load_model()

    def _resolve_model_id(self) -> str:
        """
        将逻辑模型名解析为 HuggingFace 模型 ID。

        Returns:
            HuggingFace 模型 ID 字符串。
        """
        name = self.model_name

        # 已经是完整路径 (含 /)
        if "/" in name:
            return name

        # 常见别名映射
        alias_map = {
            "Qwen2.5-VL-7B": "Qwen/Qwen2.5-VL-7B-Instruct",
            "Qwen2-VL-7B": "Qwen/Qwen2-VL-7B-Instruct",
            "Qwen2.5-VL-3B": "Qwen/Qwen2.5-VL-3B-Instruct",
            "Qwen2-VL-2B": "Qwen/Qwen2-VL-2B-Instruct",
        }
        if name in alias_map:
            return alias_map[name]

        # 通用回退: 加 Qwen/ 前缀
        return f"Qwen/{name}"

    def _load_model(self) -> None:
        """
        加载 VLM 模型和处理器。

        Raises:
            RuntimeError: 模型文件不存在或加载失败 (OOM 等)
        """
        import torch
        from transformers import Qwen2VLProcessor, Qwen2VLForConditionalGeneration

        model_id = self._resolve_model_id()

        # 尝试加载 processor
        try:
            self._processor = Qwen2VLProcessor.from_pretrained(model_id)
        except Exception as e:
            raise RuntimeError(
                f"无法加载 Qwen2VL Processor (model_id={model_id}): {e}"
            ) from e

        # 尝试加载 model
        try:
            self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                device_map=self.device,
            )
            self._model.eval()
        except torch.cuda.OutOfMemoryError as e:
            raise RuntimeError(
                f"加载模型时 GPU 内存不足 (model_id={model_id}): {e}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"无法加载 Qwen2VL 模型 (model_id={model_id}): {e}"
            ) from e

    def extract(
        self,
        questions: List[Question],
        model_name: Optional[str] = None,
    ) -> np.ndarray:
        """
        提取题目列表的 hidden-state 向量。

        Parameters
        ----------
        questions : List[Question]
            题目列表。
        model_name : Optional[str]
            覆盖默认模型名称（仅在首次调用前有效）。

        Returns
        -------
        np.ndarray
            shape=(N, dim) 的 hidden-state 矩阵，每行 L2 归一化。
        """
        if model_name is not None:
            self.model_name = model_name

        return self.extract_batch(questions)

    def extract_batch(self, questions: List[Question]) -> np.ndarray:
        """
        逐题提取 hidden-state 向量。

        Parameters
        ----------
        questions : List[Question]
            题目列表。

        Returns
        -------
        np.ndarray
            shape=(N, dim) 的 hidden-state 矩阵，每行 L2 归一化。
        """
        N = len(questions)
        hidden_states = np.zeros((N, self.dim), dtype=np.float32)

        for i, question in enumerate(questions):
            vec = self._extract_single(question, layer=self.layer)
            hidden_states[i] = self._l2_normalize(vec)

        return hidden_states

    def _extract_single(self, question: Question, layer: int = -1) -> np.ndarray:
        """
        提取单道题目的 hidden-state 向量。

        Parameters
        ----------
        question : Question
            题目对象。
        layer : int
            提取第几层，-1 为最后一层。

        Returns
        -------
        np.ndarray
            shape=(dim,), float32 的原始向量（未归一化）。
        """
        # 加载图片
        image = self._load_image(question.image_path)

        # 构造多模态消息
        content: list = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": question.question_text})

        messages = [{"role": "user", "content": content}]

        # 应用 chat template
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # 构建输入
        if image is not None:
            inputs = self._processor(
                text=text, images=image, return_tensors="pt"
            ).to(self._model.device)
        else:
            inputs = self._processor(
                text=text, return_tensors="pt"
            ).to(self._model.device)

        # 前向传播
        import torch
        with torch.no_grad():
            outputs = self._model(**inputs, output_hidden_states=True)
            hidden = outputs.hidden_states[layer]  # (1, seq_len, dim)
            pooled = hidden.mean(dim=1)             # mean pooling over tokens
            return pooled.cpu().float().numpy().flatten()

    @staticmethod
    def _load_image(image_path: Optional[str]) -> Optional[Image.Image]:
        """
        加载图片文件。

        Parameters
        ----------
        image_path : Optional[str]
            图片路径，None 表示无图片。

        Returns
        -------
        Optional[PIL.Image.Image]
            加载的 RGB 图片，或 None。
        """
        if not image_path:
            return None

        try:
            return Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            # 图片文件不存在，用白色占位图
            return Image.new("RGB", (224, 224), (255, 255, 255))
        except Exception as e:
            raise RuntimeError(
                f"无法加载图片 ({image_path}): {e}"
            ) from e

    @staticmethod
    def _l2_normalize(vector: np.ndarray) -> np.ndarray:
        """
        L2 归一化。

        Parameters
        ----------
        vector : np.ndarray
            输入向量。

        Returns
        -------
        np.ndarray
            L2 归一化后的向量。
        """
        norm = np.linalg.norm(vector)
        if norm > 1e-12:
            return vector / norm
        return vector


# ===== 调试入口 =====
if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    from src.config import N_TRAIN_SUBSET
    from src.offline.m1_dataloader import load_dataset

    print(f"===== M3 Hidden-State 提取器 =====")

    # 加载少量数据
    N = min(N_TRAIN_SUBSET, 5)
    train_qs, _ = load_dataset("scienceqa", n_train=N)
    print(f"加载 ScienceQA 训练题: {len(train_qs)} 道")
    with_img = sum(1 for q in train_qs if q.image_path)
    print(f"  有图片: {with_img}/{len(train_qs)}")

    # 初始化提取器 (会加载 Qwen2.5-VL-7B, 约15GB显存)
    print(f"\n加载 VLM 模型 (Qwen2.5-VL-7B)...")
    extractor = HiddenStateExtractor()
    print(f"  模型已加载, device={extractor._model.device}")

    # 提取
    print(f"\n提取 hidden-states...")
    hidden_states = extractor.extract(train_qs)

    print(f"\n提取结果:")
    print(f"  shape:       {hidden_states.shape}")
    print(f"  dtype:       {hidden_states.dtype}")
    print(f"  L2 norm:     {np.linalg.norm(hidden_states[0]):.4f} (应为 1.0)")
    print(f"  min/max:     {hidden_states.min():.4f} / {hidden_states.max():.4f}")

    # 前3道题相似度
    if len(hidden_states) >= 3:
        sim = np.dot(hidden_states[:3], hidden_states[:3].T)
        print(f"\n前 3 道题 hidden-state 相似度矩阵:")
        for i in range(3):
            row = " | ".join(f"{sim[i][j]:.3f}" for j in range(3))
            print(f"  [{i}] {row}")

    # MathVista
    print(f"\n--- MathVista 测试 ---")
    train_qs2, _ = load_dataset("mathvista", n_train=N)
    print(f"MathVista → train={len(train_qs2)} 道")
    with_img2 = sum(1 for q in train_qs2 if q.image_path)
    print(f"  有图片: {with_img2}/{len(train_qs2)}")

    hidden_states2 = extractor.extract(train_qs2)
    print(f"提取结果: shape={hidden_states2.shape}, L2 norm={np.linalg.norm(hidden_states2[0]):.4f} (应为 1.0)")

    if len(hidden_states2) >= 3:
        sim2 = np.dot(hidden_states2[:3], hidden_states2[:3].T)
        print(f"前 3 道题 hidden-state 相似度矩阵:")
        for i in range(3):
            row = " | ".join(f"{sim2[i][j]:.3f}" for j in range(3))
            print(f"  [{i}] {row}")

    print(f"\n✓ M3 调试通过")
