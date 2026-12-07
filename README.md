# MCoT-SVD Router

A training-free router for adaptive backbone and demonstration selection through a shared host interface.

A training-free router for adaptive backbone and demonstration selection through a shared host interface.

MCoT-SVD Router 是面向多模态问答的模型路由与示例检索方法。离线阶段使用语义锚点建立模型正确性矩阵，通过截断 SVD 构建能力空间。推理阶段根据题目画像在固定模型池中选择回答模型、检索上下文示例，或同时启用两者。

正式评估在 MathVista 和 ScienceQA 上各使用 200 道测试题。四种宿主分别是 DirectQA、普通 CoT、CoT-SC 和 Cantor。每种宿主比较 Base（固定模型）、R（模型路由）、S（示例检索）和 J（模型路由与示例检索）。每个数据集与宿主组合记录了一次正式运行。主结果表包含准确率、有效回答率、调用与成本统计，以及逐题配对比较。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/offline/` | 数据加载、语义锚点选择、能力空间和示例库构建 |
| `src/online/` | 题目画像、模型路由、示例检索和宿主适配 |
| `src/experiments/`、`src/evaluation/` | 实验执行、逐题记录和指标计算 |
| `scripts/`、`tests/` | 实验运行、基线、消融、部署验证与结果汇总、已有测试 |

Cantor 基线与示例打分消融见 `scripts/cantor_baselines.py`，并发与门控探测验证见 `scripts/async_gated_probe.py`，稀疏矩阵补全验证见 `scripts/analysis/sparse_svd_completion.py`。

## 查看和复算结果

重算需要本地实验归档 `MCoT-SVD-Router_experiment_20261206.zip`。归档 包含原始数据、冻结的题目划分、离线矩阵和示例库，以及正式运行的逐题结果、指标和文件清单。取得实验归档后，解压并进入其中的 `MCoT-SVD-Router/` 目录。使用 Python 3.12 安装 NumPy 后，可从归档中的已有判题记录重建主结果表。此过程无需模型 API 凭证。

```bash
python -m pip install numpy
python scripts/build_formal_main_table_v5.py
```

DirectQA 和 Cantor 的逐题结果来自 `outputs/formal/formal_v5_fix_20261023/`，普通 CoT 和 CoT-SC 来自 `outputs/formal/formal_cot_main_v1_20261026/`。200 题消融、分析、A01/A02 对照及 Cantor 基线的逐题记录位于 `outputs/formal/` 的相应运行目录。部分较早批次使用过历史源码版本，可通过各自的 `run_manifest.json` 查看记录的源码哈希。

## 重新运行

在线运行需要配置 `.env` 中的模型服务凭证。本项目读取 `QWEN_API_KEY`、`GLM_API_KEY`、`SILICONFLOW_API_KEY`、`DEEPSEEK_API_KEY` 和 `MOONSHOT_API_KEY`，按运行所用的服务配置。常用依赖为 NumPy、Pillow、OpenAI SDK、python-dotenv 和 tqdm。若从头构建 CLIP 特征，还需要 PyTorch 和 Transformers。

```bash
python -m pip install numpy pillow openai python-dotenv tqdm
python scripts/run_phase2.py --help
```

`scripts/run_formal_v5_parallel.py` 调度 DirectQA 和 Cantor，`scripts/run_formal_cot_main_parallel.py` 调度普通 CoT 和 CoT-SC。两者都支持 `--dry-run`，会检查输入文件和默认输出目录后列出命令。默认输出目录指向已归档的结果，重跑请使用独立工作副本，或直接调用 `run_phase2.py` 并通过 `--out-dir` 指定新目录。归档数据中的 `image_path` 包含原运行机器的路径。换机器时请在工作副本中将其改为解压后对应图片的实际路径。

## 数据来源

- MathVista 使用本地 `MathVista_data/mathvista_problems.json` 和 `MathVista_data/MathVista_image/`。[官方数据卡](https://huggingface.co/datasets/AI4Math/MathVista)
- ScienceQA 使用本地 `ScienceQAdata/new_problem.json` 和 `ScienceQAdata/test/`。[官方仓库](https://github.com/lupantech/ScienceQA) · [数据许可](https://github.com/lupantech/ScienceQA/blob/main/LICENSE-DATA)

实验代码和数据分别适用各自的许可。MathVista 汇集了多个来源，原始图片及题目需遵循对应来源的条款。
