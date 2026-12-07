"""
I/O 辅助模块
提供 JSON、numpy 数组、文本等数据的保存与加载功能。
"""
import json
import os
import pickle
from typing import Any, Dict, List

import numpy as np


class IOHelper:
    """静态工具类，封装常用 I/O 操作。"""

    @staticmethod
    def ensure_dir(path: str) -> str:
        """
        确保目标路径的父目录存在，若不存在则递归创建。

        Args:
            path: 文件路径或目录路径

        Returns:
            返回原路径（可用于链式调用）
        """
        directory = os.path.dirname(path) if os.path.splitext(path)[1] else path
        os.makedirs(directory, exist_ok=True)
        return path

    @staticmethod
    def save_json(data: Any, filepath: str) -> None:
        """
        将数据以 JSON 格式保存到文件。

        Args:
            data: 要保存的数据（需可序列化）
            filepath: 目标文件路径
        """
        IOHelper.ensure_dir(filepath)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load_json(filepath: str) -> Any:
        """
        从 JSON 文件加载数据。

        Args:
            filepath: JSON 文件路径

        Returns:
            解析后的数据

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON 解析失败
        """
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def save_array(arr: np.ndarray, filepath: str) -> None:
        """
        将 numpy 数组保存为 .npy 文件。

        Args:
            arr: numpy 数组
            filepath: 目标文件路径
        """
        IOHelper.ensure_dir(filepath)
        np.save(filepath, arr)

    @staticmethod
    def load_array(filepath: str) -> np.ndarray:
        """
        从 .npy 文件加载 numpy 数组。

        Args:
            filepath: .npy 文件路径

        Returns:
            numpy 数组

        Raises:
            FileNotFoundError: 文件不存在
        """
        return np.load(filepath)

    @staticmethod
    def save_pickle(obj: Any, filepath: str) -> None:
        """
        将对象以 pickle 格式保存到文件。

        Args:
            obj: 任意 Python 对象
            filepath: 目标文件路径
        """
        IOHelper.ensure_dir(filepath)
        with open(filepath, "wb") as f:
            pickle.dump(obj, f)

    @staticmethod
    def load_pickle(filepath: str) -> Any:
        """
        从 pickle 文件加载对象。

        Args:
            filepath: pickle 文件路径

        Returns:
            反序列化后的 Python 对象

        Raises:
            FileNotFoundError: 文件不存在
        """
        with open(filepath, "rb") as f:
            return pickle.load(f)

    @staticmethod
    def save_text(text: str, filepath: str) -> None:
        """
        将文本内容保存到文件。

        Args:
            text: 文本内容
            filepath: 目标文件路径
        """
        IOHelper.ensure_dir(filepath)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text)

    @staticmethod
    def load_text(filepath: str) -> str:
        """
        从文本文件加载内容。

        Args:
            filepath: 文本文件路径

        Returns:
            文件全部文本内容

        Raises:
            FileNotFoundError: 文件不存在
        """
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
