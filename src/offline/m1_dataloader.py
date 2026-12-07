"""
M1 数据加载器
加载 ScienceQA 和 MathVista 数据集，统一转换为 Question 格式。
"""
import json
import os
import random
from typing import List, Tuple

from src.common import Question
from src.config import (
    GRADE_DIFFICULTY,
    MATHVISTA_DIR,
    N_TRAIN_SUBSET,
    N_TEST_SUBSET,
    SCIENCEQA_DIR,
    TASK_TYPE_KEYWORDS,
)


def _infer_task_type(skill: str) -> str:
    """
    根据 skill 字段关键词推断题型。

    Args:
        skill: ScienceQA 中的 skill 字段

    Returns:
        题型名称，如 "OCR提取"、"数学推导" 等，默认 "unknown"
    """
    if not skill:
        return "unknown"
    skill_lower = skill.lower()
    for task_name, keywords in TASK_TYPE_KEYWORDS.items():
        for kw in keywords:
            if kw in skill_lower:
                return task_name
    return "unknown"


def _grade_to_difficulty(grade: str) -> float:
    """
    将 grade 字符串映射为难度值 0~1。

    Args:
        grade: 年级字符串

    Returns:
        难度浮点数，默认 0.5
    """
    if not grade:
        return GRADE_DIFFICULTY.get("not specified", 0.5)
    grade_lower = grade.lower().strip()
    for key, value in GRADE_DIFFICULTY.items():
        if key in grade_lower:
            return value
    return GRADE_DIFFICULTY.get("not specified", 0.5)


def _convert_answer(answer_raw, choices: List[str]) -> str:
    """
    统一转换答案字段为字符串格式。

    支持:
        - int: 0→A, 1→B, 2→C, 3→D ...
        - str: 保持原样; 若存在 choices 则尝试匹配
        - list: 取第一个元素后递归处理

    Args:
        answer_raw: 原始答案字段
        choices: 选项列表

    Returns:
        标准化答案字符串
    """
    if isinstance(answer_raw, list):
        # 取第一个元素递归处理
        answer_raw = answer_raw[0] if answer_raw else ""

    if isinstance(answer_raw, int):
        # 整数 → 字母 (0→A, 1→B, ...)
        if 0 <= answer_raw < 26:
            return chr(ord("A") + answer_raw)
        return str(answer_raw)

    if isinstance(answer_raw, str):
        # 如果 choices 存在，尝试将答案字符串匹配到选项字母
        if choices:
            for i, choice in enumerate(choices):
                if choice.strip().lower() == answer_raw.strip().lower():
                    return chr(ord("A") + i)
        return answer_raw

    return str(answer_raw)


def _load_scienceqa(data_dir: str) -> Tuple[List[Question], List[Question]]:
    """
    加载 ScienceQA 数据集。

    Args:
        data_dir: 数据集目录路径

    Returns:
        (train_questions, test_questions)

    Raises:
        FileNotFoundError: 数据目录或 JSON 文件不存在
        json.JSONDecodeError: JSON 解析失败
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"ScienceQA 数据目录不存在: {data_dir}")

    json_path = os.path.join(data_dir, "new_problem.json")
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"ScienceQA 数据文件不存在: {json_path}")

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(
            f"ScienceQA JSON 解析失败 ({json_path}): {e.msg}",
            e.doc,
            e.pos,
        )

    train_questions: List[Question] = []
    test_questions: List[Question] = []

    # raw_data 是一个 dict, key 是条目 ID
    if isinstance(raw_data, dict):
        entries = raw_data.items()
    elif isinstance(raw_data, list):
        entries = [(str(i), item) for i, item in enumerate(raw_data)]
    else:
        raise ValueError(f"ScienceQA 数据格式异常: {type(raw_data)}")

    for key, item in entries:
        qid = f"scienceqa_{key}"

        # 基础字段
        question_body = item.get("question", "")
        hint = item.get("hint", "")
        question_text = f"{question_body}\nHint: {hint}" if hint else question_body

        # 选项
        raw_choices = item.get("choices")
        if raw_choices is None or not isinstance(raw_choices, list):
            choices: List[str] = []
        else:
            choices = raw_choices

        question_type = "multi_choice" if len(choices) > 0 else "free_form"

        # 答案
        answer_raw = item.get("answer", "")
        answer = _convert_answer(answer_raw, choices)

        # 题型
        skill = item.get("skill", "")
        task_type = _infer_task_type(skill)

        # 领域
        domain = item.get("subject", "general")

        # 难度
        grade = item.get("grade", "")
        difficulty = _grade_to_difficulty(grade)

        # 图片路径
        image_rel = item.get("image", "")
        if image_rel and isinstance(image_rel, str) and image_rel.strip():
            image_path = os.path.join(data_dir, "test", key, os.path.basename(image_rel))
            if not os.path.isfile(image_path):
                image_path = None  # 图片文件实际不存在
        else:
            image_path = None

        question = Question(
            qid=qid,
            image_path=image_path,
            question_text=question_text,
            choices=choices,
            answer=answer,
            question_type=question_type,
            task_type=task_type,
            domain=domain,
            difficulty=difficulty,
            metadata=item,
        )

        # 按 split 划分
        split = item.get("split", "train")
        if split == "test":
            test_questions.append(question)
        else:
            # train 和 val 都放入训练集
            train_questions.append(question)

    return train_questions, test_questions


def _load_mathvista(data_dir: str) -> Tuple[List[Question], List[Question]]:
    """
    加载 MathVista 数据集。

    Args:
        data_dir: 数据集目录路径

    Returns:
        (train_questions, test_questions), 80/20 随机划分

    Raises:
        FileNotFoundError: 数据目录或 JSON 文件不存在
        json.JSONDecodeError: JSON 解析失败
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"MathVista 数据目录不存在: {data_dir}")

    json_path = os.path.join(data_dir, "mathvista_problems.json")
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"MathVista 数据文件不存在: {json_path}")

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(
            f"MathVista JSON 解析失败 ({json_path}): {e.msg}",
            e.doc,
            e.pos,
        )

    if not isinstance(raw_data, list):
        raise ValueError(f"MathVista 数据格式异常，期望 list: {type(raw_data)}")

    all_questions: List[Question] = []

    for item in raw_data:
        pid = str(item.get("pid", item.get("id", "")))
        qid = f"mathvista_{pid}"

        # 基础字段
        question_body = item.get("question", "")
        query = item.get("query", "")
        question_text = f"{question_body}\n{query}" if query else question_body

        # 选项
        raw_choices = item.get("choices")
        if raw_choices is None or not isinstance(raw_choices, list):
            choices: List[str] = []
        else:
            choices = raw_choices

        question_type = "multi_choice" if len(choices) > 0 else "free_form"

        # 答案
        answer_raw = item.get("answer", "")
        answer = _convert_answer(answer_raw, choices)

        # 题型: 从 metadata.category 直接取
        metadata = item.get("metadata", {})
        if isinstance(metadata, dict):
            task_type = metadata.get("category", "unknown")
        else:
            task_type = "unknown"

        # 领域
        domain = item.get("subject", "math")

        # 难度: MathVista 可能没有 grade 字段, 根据 metadata 推断
        grade = item.get("grade", "")
        difficulty = _grade_to_difficulty(grade) if grade else 0.5

        # 图片路径: 纠正 .jpg → .png
        image_rel = item.get("image", "")
        if image_rel and isinstance(image_rel, str) and image_rel.strip():
            # 替换 .jpg / .jpeg → .png
            img_name = os.path.basename(image_rel)
            img_name = os.path.splitext(img_name)[0] + ".png"
            image_path = os.path.join(data_dir, "MathVista_image", img_name)
            if not os.path.isfile(image_path):
                # 尝试用 pid 作为文件名
                alt_path = os.path.join(data_dir, "MathVista_image", f"{pid}.png")
                if os.path.isfile(alt_path):
                    image_path = alt_path
                else:
                    image_path = None
        else:
            image_path = None

        question = Question(
            qid=qid,
            image_path=image_path,
            question_text=question_text,
            choices=choices,
            answer=answer,
            question_type=question_type,
            task_type=task_type,
            domain=domain,
            difficulty=difficulty,
            metadata=item,
        )

        all_questions.append(question)

    # 80/20 随机划分
    random.seed(42)
    indices = list(range(len(all_questions)))
    random.shuffle(indices)
    split_idx = int(len(all_questions) * 0.8)

    train_questions = [all_questions[i] for i in indices[:split_idx]]
    test_questions = [all_questions[i] for i in indices[split_idx:]]

    return train_questions, test_questions


def load_dataset(
    dataset_name: str,
    data_dir: str = None,
    n_train: int = None,
    n_test: int = None,
) -> Tuple[List[Question], List[Question]]:
    """
    加载指定数据集，返回统一格式的 train/test Question 列表。

    Args:
        dataset_name: 数据集名称, "scienceqa" 或 "mathvista"
        data_dir: 数据集目录路径。若为 None，自动使用 config 中的默认路径
        n_train: 训练集采样数量，None 则使用 config.N_TRAIN_SUBSET (也为 None 时使用全部)
        n_test: 测试集采样数量，None 则使用 config.N_TEST_SUBSET (也为 None 时使用全部)

    Returns:
        (train_questions, test_questions)

    Raises:
        ValueError: 不支持的数据集名称
        FileNotFoundError: 数据目录或 JSON 文件不存在
        json.JSONDecodeError: JSON 解析失败
    """
    dataset_name = dataset_name.lower().strip()

    if dataset_name == "scienceqa":
        target_dir = data_dir or SCIENCEQA_DIR
        train_qs, test_qs = _load_scienceqa(target_dir)
    elif dataset_name == "mathvista":
        target_dir = data_dir or MATHVISTA_DIR
        train_qs, test_qs = _load_mathvista(target_dir)
    else:
        raise ValueError(
            f"不支持的数据集: {dataset_name}，可选值为 'scienceqa' 或 'mathvista'"
        )

    # 子集采样: 参数优先，其次 config，None 表示用全部
    n_train = n_train if n_train is not None else N_TRAIN_SUBSET
    n_test = n_test if n_test is not None else N_TEST_SUBSET

    if n_train is not None and n_train < len(train_qs):
        rng = random.Random(42)
        train_qs = rng.sample(train_qs, n_train)

    if n_test is not None and n_test < len(test_qs):
        rng = random.Random(42)
        test_qs = rng.sample(test_qs, n_test)

    return train_qs, test_qs


# ===== 调试入口 =====
if __name__ == "__main__":
    import json
    from src.config import N_TRAIN_SUBSET, N_TEST_SUBSET

    print(f"===== M1 数据加载器 =====")
    print(f"  N_TRAIN_SUBSET = {N_TRAIN_SUBSET}, N_TEST_SUBSET = {N_TEST_SUBSET}\n")

    # --- ScienceQA ---
    train_qs, test_qs = load_dataset("scienceqa")
    print(f"ScienceQA → train={len(train_qs)}, test={len(test_qs)}")
    with_img = sum(1 for q in train_qs if q.image_path)
    print(f"有图片: {with_img}/{len(train_qs)} ({with_img/len(train_qs):.0%})")

    if train_qs:
        print(f"\n--- 第一道训练题 (完整 Question) ---")
        print(json.dumps(train_qs[0].to_dict(), indent=2, ensure_ascii=False, default=str))

        img_questions = [q for q in train_qs if q.image_path]
        if img_questions:
            print(f"\n--- 第一道有图片的题 (完整 Question) ---")
            print(json.dumps(img_questions[0].to_dict(), indent=2, ensure_ascii=False, default=str))

    # --- MathVista ---
    print(f"\n--- MathVista 测试 ---")
    train_qs2, test_qs2 = load_dataset("mathvista")
    print(f"MathVista → train={len(train_qs2)}, test={len(test_qs2)}")
    with_img2 = sum(1 for q in train_qs2 if q.image_path)
    print(f"有图片: {with_img2}/{len(train_qs2)} ({with_img2/len(train_qs2):.0%})")

    if train_qs2:
        print(f"\n--- 第一道训练题 (完整 Question) ---")
        print(json.dumps(train_qs2[0].to_dict(), indent=2, ensure_ascii=False, default=str))

    print(f"\n✓ M1 调试通过")
