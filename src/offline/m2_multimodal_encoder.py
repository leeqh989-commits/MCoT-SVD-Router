"""
M2 多模态语义编码器
图片+文本 → 多模态语义向量 (CLIP ViT-L/14)
"""
import os
from typing import List

import numpy as np

# 国内 HuggingFace 镜像加速 CLIP 模型下载
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from src.common import Question
from src.config import MULTIMODAL_ENCODER


class MultimodalEncoder:
    """
    基于 CLIP 的多模态语义编码器。

    将图片和文本联合编码为语义向量，融合后做 L2 归一化。
    """

    def __init__(self):
        self._model = None
        self._processor = None
        self._device = None
        self._initialized = False

    def _lazy_init(self) -> None:
        """延迟初始化: 首次调用 encode 时加载 CLIP 模型。"""
        if self._initialized:
            return

        import torch
        from transformers import CLIPModel, CLIPProcessor

        model_name = MULTIMODAL_ENCODER.get("model_name", "openai/clip-vit-large-patch14")
        device_str = MULTIMODAL_ENCODER.get("device", "cuda")

        self._device = device_str if torch.cuda.is_available() else "cpu"

        self._model = CLIPModel.from_pretrained(model_name).to(self._device)
        self._processor = CLIPProcessor.from_pretrained(model_name)
        self._model.eval()

        self._initialized = True

    def encode(self, questions: List[Question]) -> np.ndarray:
        """
        对题目列表进行多模态语义编码。

        Args:
            questions: 需要编码的题目列表 (必须有 image_path + question_text)

        Returns:
            np.ndarray, shape=(N, 768), 每个向量已做 L2 归一化
        """
        self._lazy_init()

        if not questions:
            return np.empty((0, MULTIMODAL_ENCODER.get("dim", 768)), dtype=np.float32)

        batch_size = MULTIMODAL_ENCODER.get("batch_size", 16)
        all_embeddings: List[np.ndarray] = []

        for i in range(0, len(questions), batch_size):
            batch = questions[i : i + batch_size]
            batch_embs = self._encode_batch(batch)
            all_embeddings.append(batch_embs)

        return np.concatenate(all_embeddings, axis=0)

    def _encode_batch(self, batch: List[Question]) -> np.ndarray:
        """
        批量编码题目。

        Args:
            batch: 一批题目

        Returns:
            np.ndarray, shape=(batch_size, 768), L2 归一化
        """
        import torch

        images = []
        texts = []

        for q in batch:
            # 加载图片
            if q.image_path and self._image_exists(q.image_path):
                try:
                    img = self._read_image_rgb(q.image_path)
                except Exception:
                    img = np.full((224, 224, 3), 255, dtype=np.uint8)
            else:
                img = np.full((224, 224, 3), 255, dtype=np.uint8)
            images.append(img)
            texts.append(q.question_text)

        # 编码图片
        img_inputs = self._processor(images=images, return_tensors="pt", padding=True)
        img_inputs = {k: v.to(self._device) for k, v in img_inputs.items()}
        with torch.no_grad():
            img_out = self._model.get_image_features(**img_inputs)
            img_features = img_out.pooler_output if hasattr(img_out, "pooler_output") else img_out

        # 编码文本
        txt_inputs = self._processor(
            text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77
        )
        txt_inputs = {k: v.to(self._device) for k, v in txt_inputs.items()}
        with torch.no_grad():
            txt_out = self._model.get_text_features(**txt_inputs)
            txt_features = txt_out.pooler_output if hasattr(txt_out, "pooler_output") else txt_out

        # 融合: img + txt → L2 归一化
        combined = img_features + txt_features
        combined = torch.nn.functional.normalize(combined, p=2, dim=-1)

        return combined.cpu().numpy().astype(np.float32)

    @staticmethod
    def _read_image_rgb(path: str):
        """Read RGB image with Pillow when present, OpenCV otherwise.

        The mcot environment used for formal runs does not always include
        Pillow. OpenCV's ``imdecode(fromfile(...))`` also handles the Chinese
        workspace path on Windows, unlike ``cv2.imread``.
        """
        try:
            from PIL import Image
            return Image.open(path).convert("RGB")
        except ImportError:
            import cv2
            raw = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"cannot decode image: {path}")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _image_exists(path: str) -> bool:
        """检查图片文件是否存在且可读。"""
        try:
            return bool(path) and os.path.isfile(path)
        except Exception:
            return False


# ===== 调试入口 =====
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    from src.config import N_TRAIN_SUBSET
    from src.offline.m1_dataloader import load_dataset

    print(f"===== M2 多模态语义编码器 =====")

    # 加载少量数据
    train_qs, _ = load_dataset("scienceqa", n_train=min(N_TRAIN_SUBSET, 20))
    print(f"加载 ScienceQA 训练题: {len(train_qs)} 道")

    # 统计
    with_img = sum(1 for q in train_qs if q.image_path)
    print(f"  有图片: {with_img}/{len(train_qs)}")

    # 编码
    print(f"\n初始化 CLIP 模型 (首次运行需下载)...")
    encoder = MultimodalEncoder()
    embeddings = encoder.encode(train_qs)

    print(f"\n编码结果:")
    print(f"  shape:       {embeddings.shape}")
    print(f"  dtype:       {embeddings.dtype}")
    print(f"  L2 norm:     {np.linalg.norm(embeddings[0]):.4f} (应为 1.0)")

    # 前3道题的语义相似度
    if len(embeddings) >= 3:
        sim = np.dot(embeddings[:3], embeddings[:3].T)
        print(f"\n前 3 道题语义相似度矩阵:")
        for i in range(3):
            row = " | ".join(f"{sim[i][j]:.3f}" for j in range(3))
            print(f"  [{i}] {row}")

    print(f"\n✓ ScienceQA 调试通过")

    # --- MathVista ---
    print(f"\n--- MathVista 测试 ---")
    train_qs2, _ = load_dataset("mathvista", n_train=min(N_TRAIN_SUBSET, 20))
    print(f"MathVista → train={len(train_qs2)} 道")
    with_img2 = sum(1 for q in train_qs2 if q.image_path)
    print(f"  有图片: {with_img2}/{len(train_qs2)}")

    embeddings2 = encoder.encode(train_qs2)
    print(f"编码结果: shape={embeddings2.shape}, L2 norm={np.linalg.norm(embeddings2[0]):.4f} (应为 1.0)")

    if len(embeddings2) >= 3:
        sim2 = np.dot(embeddings2[:3], embeddings2[:3].T)
        print(f"前 3 道题语义相似度矩阵:")
        for i in range(3):
            row = " | ".join(f"{sim2[i][j]:.3f}" for j in range(3))
            print(f"  [{i}] {row}")

    print(f"\n✓ M2 调试通过")
