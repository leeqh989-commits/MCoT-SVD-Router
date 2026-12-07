"""
MCoT-SVD Router 全局配置
"""
import os

# ===== 加载 .env 文件 =====
try:
    from dotenv import load_dotenv
    _env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if os.path.exists(_env_path):
        load_dotenv(_env_path)
        print(f"[Config] 已加载 .env: {_env_path}")
except ImportError:
    pass

# ===== 项目根目录 =====
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ===== 数据集路径 =====
SCIENCEQA_DIR = os.path.join(PROJECT_ROOT, "ScienceQAdata")
MATHVISTA_DIR = os.path.join(PROJECT_ROOT, "MathVista_data")

# ===== 输出目录 =====
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
# PHASE1_DIR 可用环境变量 MCOT_PHASE1_DIR 整体重定向 (2026-09-19 加)。
# 为什么需要: 消融实验要生成**另一套**离线产物 (例: 随机锚点消融要在
# outputs/phase1_randanchor 下重建 anchor_*/S_ans/P/Z/demo_svd_coords),
# 绝不能覆盖 outputs/phase1 的现有产物 —— 那是主实验 7 组共用的基线。
# 用法 (在启动 python 之前设置, 因为本模块在导入时就把路径算好了):
#     $env:MCOT_PHASE1_DIR="outputs\phase1_randanchor"; python scripts\run_phase2.py ...
# 相对路径按 PROJECT_ROOT 解析; 未设置时行为与改动前完全一致。
_phase1_override = (os.environ.get("MCOT_PHASE1_DIR") or "").strip()
if _phase1_override:
    PHASE1_DIR = (_phase1_override if os.path.isabs(_phase1_override)
                  else os.path.abspath(os.path.join(PROJECT_ROOT, _phase1_override)))
else:
    PHASE1_DIR = os.path.join(OUTPUT_DIR, "phase1")
PHASE2_DIR = os.path.join(OUTPUT_DIR, "phase2")
os.makedirs(PHASE1_DIR, exist_ok=True)
os.makedirs(PHASE2_DIR, exist_ok=True)

# =====================================================================
# 数据子集控制
#   前期调试时设小值 (如 50), 正式实验改大或设 null 用全部数据
#   None = 使用全部可用数据
# =====================================================================
N_TRAIN_SUBSET = None  # 训练集导出数量 (None=全部)
N_TEST_SUBSET = None   # 测试集导出数量 (None=全部)

# ===== M2: 多模态编码器 =====
MULTIMODAL_ENCODER = {
    "model_name": "openai/clip-vit-large-patch14",
    "dim": 768,
    "batch_size": 16,
    "device": "cuda",
}

# ===== M3: Hidden-State 提取器 =====
HIDDEN_STATE_EXTRACTOR = {
    "model_name": "Qwen2.5-VL-7B",
    "dim": 4096,
    "layer": -1,
}

# ===== M4: 锚点聚类 =====
DEFAULT_ANCHOR_K = 200
ANCHOR_K_VALUES = [50, 100, 150, 200, 300]
CLUSTERING_SEED = 42
CLUSTERING_MAX_ITER = 300
CLUSTERING_TOL = 1e-4

# =====================================================================
# 模型注册表
#   每个模型需指定 API endpoint 或 local 方式
#   provider: "openai_compatible" | "local_vllm" | "local_transformers"
#   多模型评测时, 所有模型逐题调用其对应 API
# =====================================================================

# 主干模型列表 (用于 M5 评测 + M11 路由选择)
BACKBONE_MODELS = [
    # === 云端 API 模型 (通过 OpenAI-compatible 端点) ===
    {
        # 2026-10-11 换池: 原 "Qwen3-VL" (qwen-vl-max) 已于 2026-10-10 退役(404),
        # 且它吃全局 2048 预算 → 实测截断 66 次。换成 qwen3.8-flash:
        # 带示例 .96 / 格式 1.00 / 稳定 1.00; 配 8192 预算防截断。
        "name": "Qwen3.8-Flash",
        "cost": 1.0, "latency": 1.0,
        "provider": "openai_compatible",
        "base_url": os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "api_key": os.environ.get("QWEN_API_KEY", ""),
        "model_id": "qwen3.8-flash",
        "request_max_tokens": 8192,
    },
    {
        "name": "GLM-4.5V",
        "cost": 2.0, "latency": 2.0,
        "provider": "openai_compatible",
        "base_url": os.environ.get("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
        "api_key": os.environ.get("GLM_API_KEY", ""),
        "model_id": "glm-4v",
        "max_tokens": 2048,   # 该 API 的 max_tokens 上限 [1, 2048]
    },
    {
        # 2026-10-11 换池: 原 internvl3.5-241b-a28b(及 internvl3.5-latest)实测在
        # **带示例**时被"示例带偏"——准确率 .86 → .08, 越界率 23%(抄示例选项文本)。
        # 换成 qwen3-vl-plus: 带示例 .82 / 格式 .92 / 稳定 1.00。
        "name": "Qwen3-VL-Plus",
        "cost": 1.0, "latency": 1.0,
        "provider": "openai_compatible",
        "base_url": os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "api_key": os.environ.get("QWEN_API_KEY", ""),
        "model_id": "qwen3-vl-plus",
        "request_max_tokens": 8192,
    },

    # ================================================================
    # 2026-09 追加 (扩充能力空间的可选维度数)
    # ⚠ 2026-09-15 更正: 之前这里和多份文档写的"秩上限 = L−1"是**错的**。
    #   M6 (`m6_svd_space.py:46-48`) 是 `S - S.mean(axis=1)`, 即**按模型去均值**,
    #   约束的是"每一行的和为 0" → 行空间 ⊥ 全 1 向量 → **秩 ≤ min(L, K−1)**。
    #   只有**按题去均值** (`axis=0`) 才会得到 L−1 那个界, 而 M6 并不是这么做的。
    #   实测: 真实 S_ans (3, 200) 行中心化后奇异值 = [8.327, 5.611, 3.777]
    #   → **秩 = 3**, 不是 L−1 = 2。即 L=3 时 k=3 一直是可用的; M6 只选到 k=2
    #   是因为 CVR 阈值 0.85 (k=2 时 0.876)。验证: outputs/debug_tmp/verify_rank_cap.py
    # ⚠ 追加的行只能往后加; 但**删改 3 号及以后的行是安全的** ——
    #    P.npy / S_ans.npy 目前只覆盖前 3 行 (S_ans 实测 shape=(3,200)),
    #    行序绑定只对"已被 M5 真正跑过"的行生效。
    #    ⚠ 一旦用 L 行的列表跑过 M5, 那 L 行就都不能再动/删/重排。
    # ⚠ 下面这些**不会**进入 PROBE_MODELS (那个是硬编码名字过滤), 这是有意的:
    #    probe 面板必须保持 3 个, 否则 anchor_profiles / demo_profiles 全部作废。
    # cost / latency 是**相对档位**(喂给 M11 的 λ/μ 惩罚项), 不是真实价格。
    #
    # 2026-09-15 变更: 删掉 Intern-S2-35B 与 MiniMax-M3。
    #   理由: 两者都是"思维链直接写在 content 里"的推理型, 在 2048 下遇到极难题会
    #   截断并产出垃圾槽位 (pilot: Intern-S2 格式合规 36.7%、MiniMax 准确率 3%)。
    #   按上面那条规则, 删它们是安全的 —— 它们从未进入过任何 M5 产物。
    # ================================================================
    {
        "name": "Qwen3-VL-30B-A3B",
        "cost": 1.5, "latency": 2.0,
        "provider": "openai_compatible",
        "base_url": os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
        "api_key": os.environ.get("SILICONFLOW_API_KEY", ""),
        "model_id": "Qwen/Qwen3-VL-30B-A3B-Instruct",
        # 2026-09-14: 与 internVL 同型的问题 —— 它会写推理, 在全局 2048 下遇到极难题
        # (实测 mathvista_999) 会 finish_reason='length'、content 8117 字符、写不出
        # CONFIDENCE 行, 单次延迟 112.7s。
        # 注意: 百炼的 qwen-vl-max 不受影响 —— 它属"直接作答"型, 完整输出只有
        # 17~19 字符, 根本碰不到上限。同家族不同微调, 行为不同。
        # ⚠ 这个值待 scripts/analysis/check_new_model_budget.py 的 A 段确认服务端
        #    接受后再最终定; 若 A 段报 400, 往下调到被接受的档位。
        "request_max_tokens": 8192,
    },

    # ================================================================
    # 2026-09-15 追加 (调研二的结论)
    # ⚠ 同样只能往后追加。
    # DeepSeek: .env 里 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL **早就配好了但从未使用**。
    # ✅ 2026-09-15 实测确认: **deepseek-flash 确实能读图** (三条独立证据)
    #   1) prompt_tokens 差: 同题带图 368 vs 不带图 149 → **+219 就是图片**;
    #      mathvista_900 上同样 +207。两次调用只有 image_url 一处差别。
    #   2) 描述任务: 带图时它答"这是一张美国各州数据的彩色地图, 标题为
    #      'The Number of reasons in the USA', 图例用绿/黑表示 534-539 至 552-557"
    #      —— 这些内容提示词里没有。**且与其它模型对同一张图的输出
    #      ("Indiana (552-557)") 交叉对上了**, 不可能靠猜。
    #      不带图时它自己说"我看不到图片"。
    #   3) 行为差异: 带图 finish='stop' 直接作答; 不带图会烧满 2048 token 写 8000+
    #      字符推理然后答不出来。
    #   验证脚本: scripts/analysis/check_deepseek_vision_real.py
    # ⚠ 命名教训: **OpenRouter 的 `deepseek/deepseek-v4.1-flash` 是聚合器的路由名,
    #   原生端点会报 400** ("The supported API model names are deepseek-flash,
    #   deepseek-v4-pro")。原生只用 `deepseek-flash`。
    #   注意 `deepseek-v4-flash` 虽也能用, 但更差 (同题撞满 2048 且 content=0), 故不用它。
    # ⚠ 本条目的内部 name 特意叫 **DeepSeek-Flash**(与真实 model_id 对齐), 而不是
    #   "DeepSeek-V4.1-Flash" —— 后者跟失效的那种写法长得太像, 已经造成过一次误解。
    #   规则: `name` 只在本项目内部用 (脚本的 --models、PROBE_MODELS 过滤、
    #   结果里的行标签), 真正发给 API 的永远是 `model_id`。
    # ⚠ 保留意见: 图片只占 **~210 token**, 压得比常见 VLM (1000~4000) 狠得多。
    #   精细读图 (小字/细刻度/密集曲线) 可能吃亏, 要等 200 道锚点实测才知道。
    # 预算 4096 的依据 (2026-09-15 复核实测数据, 不是照抄 internVL):
    #   * 上限: **只验证到 4096 被接受** (test_deepseek_vision.py 的 A 段用 4096 返回 200)。
    #     **8192 从未验证过** —— 之前那版照 internVL 套了 8192, 属于无依据。
    #   * 需求: check_deepseek_vision_real.py 用的是 max_tokens=2048, 而**带图的两道题
    #     都 finish='stop'** (reasoning 1496 / 3195 字符), 即 2048 本来就不紧。
    #     只有"不给图"的消融那两次才撞满 2048 (reasoning 8281/8550) —— 那是它在瞎猜, 不是正常路径。
    #   → 4096 = 已验证可接受 + 约 2~4 倍余量。要提到 8192 需先花 2 次调用探上限。
    # ⚠ 2026-09-15 后续实测 (30 题 pilot, 4096 预算) **推翻了上面这段的宽松判断**:
    #   `mathvista_999` 仍然撞满 4096 (23.5s, total_tokens=4515, content 为空) ——
    #   与 internVL 在 999 上的 4192 token 是同一量级。其余 29 题里 28 题正常作答。
    #   → 要修 999 需要 8192; 但 **DeepSeek 的 8192 上限仍未验证**。
    #   权衡: 999 只占 1/30, 且它答不出来时会被记成"无标记槽", 不会伪装成错误答案。
    # ================================================================
    {
        "name": "DeepSeek-Flash",
        "cost": 1.2, "latency": 1.5,
        "provider": "openai_compatible",
        "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
        "model_id": "deepseek-flash",
        "request_max_tokens": 4096,
    },

    # ================================================================
    # 2026-09-15 追加: GLM-4.6V
    # 为什么是 `glm-4.6v` 而不是 `glm-4.6`: 本项目要读图, `glm-4.6` 是纯文本版,
    #   带 V 的才是视觉版。`glm-4.6v` 已在两处实测可用:
    #     * pilot (9/11): 100% 短输出、格式合规 76.7%、非空回答准确率 91%
    #     * check_thinking_toggle.py (9/15): 基线与关思考都返回 200
    # ⚠ 它是**分离式推理型** —— 思维链写在独立的 `reasoning_content` 里, 所以
    #   `content` 只有 17~19 字符, 看起来像"直接答题", 但 completion_tokens 照样
    #   被推理吃掉 (实测 mathvista_66 用了 1317 个)。pilot 里 7/30 的"空答"
    #   很可能就是 2048 截断长推理、答案没轮到写。所以确实需要比 2048 更大的预算。
    # 预算 4096 的依据 (2026-09-15 复核):
    #   * 上限: **只验证到 4096 被接受** —— check_thinking_toggle.py 发的是
    #     max_tokens=4096, 拿回 200 且 completion 到 1317。**8192 从未验证过**
    #     (之前那版照 internVL 套 8192 是无依据的)。
    #   * ⚠ 另有一个隐患: 本文件里 glm-4v 那条写着 `"max_tokens": 2048` 并注明
    #     "该 API 的 max_tokens 上限 [1, 2048]"。如果那是**智谱整体**的上限, 那
    #     glm-4.6v 请求 4096 会被静默夹到 2048 —— 而观测到的 completion 最大才 1317,
    #     分辨不出来。若真如此, **它的空答靠加预算救不了, 只能靠关思考** (见下)。
    # 🔧 那个更强的杠杆 (也可能是唯一可行的): 智谱支持 `thinking.type="disabled"`,
    #   实测把 reasoning 从 2755/4255 字符压到 0, 延迟 19.2s→0.9s、token 250→11。
    # ⚠ 但**30 题的配对检验说这个杠杆有代价**: 基线 83.3% (25/30) → 关闭 73.3% (22/30),
    #   掉 10pp。McNemar 精确检验 p=0.51 (9 道不一致: 6 变错 / 3 变对) → **统计上不显著**,
    #   方向不利但 30 题分辨不出。要判定需要更多题。
    #   → 所以暂不加 extra_body; 也不该为了省时间在探针面板上贸然关掉思考。
    # ✅ 2026-09-15 复核: **4096 已经解决了它的空答问题** —— 30 题全部写出标记、0 空答
    #   (2048 时是 23/30、7 空答), 准确率 83.3% 为全池最高。
    #   验证脚本: scripts/analysis/check_thinking_toggle.py --pilot30
    # ================================================================
    {
        # 2026-10-11 换池: 原 GLM-4.6V 在主实验里**被路由选中 0 次**(纯死重),
        # 换 qwen3.5-omni-plus: 带示例 .90 / 格式 .94 / 稳定 1.00, 与同池其它
        # 千问系分歧 .09–.17(架构不同, 提供异质性)。
        "name": "Qwen3.5-Omni-Plus",
        "cost": 1.0, "latency": 1.0,
        "provider": "openai_compatible",
        "base_url": os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "api_key": os.environ.get("QWEN_API_KEY", ""),
        "model_id": "qwen3.5-omni-plus",
        "request_max_tokens": 8192,
    },
]

# ===== 固定 backbone =====
# B0/B1/B2/B4 等"固定默认模型"基线组使用的骨干模型, 必须等于 BACKBONE_MODELS
# 中某个 name。设计口径: **中档的"经济默认模型"**, 不是池里最强的 —— 否则
# Base/S 直接顶到天花板, J(路由)反而往弱骨干跑, 路由就测不出意义。
# 2026-10-12: 原设为 Qwen3.8-Flash(池内最强)导致 Base 100% 天花板; 改回
# 与原 Qwen3-VL 定位一致的中档 VL 模型 Qwen3-VL-Plus(带示例 .82 / 格式 .92)。
FIXED_BACKBONE = "Qwen3-VL-Plus"

# Probe 模型 (Profile 构建用, 消融 E-A4)
#   直接复用 3 个可用主干模型作为 probe。2026-10-11 换池: 原 Qwen3-VL / internvl
#   均换掉; 面板 → Qwen3.8-Flash + GLM-4.5V + Qwen3-VL-Plus。
PROBE_MODELS = [
    m for m in BACKBONE_MODELS
    if m["name"] in (
        "Qwen3.8-Flash", "GLM-4.5V", "Qwen3-VL-Plus",
    )
]

# M7 Demo 建库固定 backbone (阶段B 生成 CantorTrace 用, 需在 BACKBONE_MODELS 中注册)
DEMO_BUILD_BACKBONE = "Qwen3.8-Flash"

# M5 评测模式
EVAL_MODE = "zero_shot"  # "zero_shot"

# VLM 调用配置
VLM_CLIENT_CONFIG = {
    "max_retries": 3,
    "retry_delay_base": 2.0,      # 指数退避基数 (秒)
    "timeout": 300,                # 单次请求超时 (秒); internvl 长生成曾撞 120s 超时导致空答案
    "concurrent_limit": 4,         # 并发调用上限
    "temperature": 0.0,            # 评测时用 0 保证确定性
    # 单次生成上限。1024 对"先推理再给答案"的模型 (internVL / Intern-S2 /
    # MiniMax-M3) 会被截断在思维链中途, 连 CONFIDENCE 行都写不出来。
    # 注意: 这是全局默认值, 逐模型上限由条目里的 "max_tokens" 覆盖 (如 GLM 2048)。
    "max_tokens": 2048,
    "image_detail": "auto",        # OpenAI vision 的 detail 参数
    # 单图 base64 data-uri 上限。20MiB 是**请求体**上限, 不是 provider 的**单图**上限:
    #   2026-10-10 实测 MathVista 有图到 6.11MB(原图), 在旧阈值下不压缩、直接被
    #   DashScope(Qwen3-VL) 以 "Multimodal file size is too large" 拒掉(35 次失败)。
    #   改为 4MiB —— 只有原图 > 3MiB 的才会触发压缩(数据集中位数仅 ~0.04MB),
    #   质量影响可忽略, 但把 size 类失败堵死。见 _encode_image_payload。
    "image_data_uri_max_bytes": 4 * 1024 * 1024,
}

# ===== M6: SVD 能力空间 =====
SVD_DEFAULT_K = 5
SVD_CVR_THRESHOLD = 0.85
SVD_TEMPERATURE = 1.0

# ===== M7: Demo 仓库 =====
# 注: DEMO_SOFTWEIGHT_TAU 已废弃(见上方 "Demo 检索: SVD 坐标来源"),
#     仅在 DEMO_COORD_SOURCE="semantic" 时仍被读取。
# M7 构建 demo 时, 每道训练题调用 Cantor 推理
#   N_TRAIN_SUBSET 控制训练题数量 → 间接控制 demo 构建成本

# ===== M8: Profile 构建器 =====
PROFILE_PROBE_COUNT = 3

# ===== M9: SVD 映射器 =====
SVD_MAPPER_NEIGHBOR_K = 5
SVD_MAPPER_TEMPERATURE = 1.0   # 注: 在当前相似度尺度下实际不起作用(权重近似等权)

# ===== Demo 检索: SVD 坐标来源 (2026-09 修正) =====
# 历史缺陷: demo 库的坐标 z_r 与查询坐标 ẑ* 曾由 CLIP 语义对**全部 K 个锚点**做
# softmax 加权平均得到。因 M6 按行中心化, Σ_a Z_a = 0, 近均匀平均会几乎完全相消,
# 实测 ‖z‖ 只剩锚点尺度的 3%, 方向由残差决定; 且该残余方向由 CLIP 几何决定,
# 导致 β 项退化成 α 项的噪声回声 (α/β 排序 Spearman 实测 +0.409)。
# 现统一为: probe profile → M9(top-k) → 坐标, 与模型路由同源。
DEMO_COORD_SOURCE = "profile"        # "profile"(推荐) | "semantic"(旧行为, 仅回归对照)
DEMO_COORD_STRICT = True             # 缺 profile 时: True 报错 / False 回退到最近锚点坐标
# 注: 近邻数统一由 SVD_MAPPER_NEIGHBOR_K 控制 (路由与 demo 检索必须同一口径,
#     否则复用的 z_route 与本地计算的坐标会来自不同的 k)。

# ===== 路由链路: SVD 坐标来源 (2026-10-06 新增, 审计 F5) =====
# DEMO_COORD_SOURCE 只作用于 **demo 检索**; 模型路由一直被硬编码为
# `_anchor_similarities(profile, anchor_profiles)` —— 即 4 维 profile 余弦。
# 审计 F5 / 机制直接检验 §4 指出断点就在这里: 把相似度来源换成 CLIP 语义近邻后,
# 留一命中率 0.780 -> 0.835。本开关把该修法落盘, 供 A10 分解实验与后续协议使用。
#   "profile"  : 现状 (probe profile -> 锚点 profile 余弦), 默认, 逐位不变
#   "semantic" : CLIP 语义向量 -> 锚点语义嵌入余弦 (仍用同一个 top-k 估计器)
ROUTE_COORD_SOURCE = "profile"       # "profile"(默认) | "semantic"
ROUTE_COORD_SOURCE_VALUES = ("profile", "semantic")

# ===== M10: Demo 检索器 =====
DEMOSCORE_ALPHA = 0.4
DEMOSCORE_BETA = 0.4
DEMOSCORE_GAMMA = 0.1
DEMOSCORE_DELTA = 0.1
DEMOSCORE_KAPPA = 0.1
# Explicitly recorded until calibrated model--demo affinity is built.  The
# old implementation silently behaved as if compatibility existed while never
# reading Demonstration.model_affinity.
# Canonical protocol values: independent | joint_proxy | joint_calibrated.
# Legacy aliases (proxy/joint/calibrated) are normalized at the M10 boundary.
DEMO_COMPATIBILITY_MODE = "independent"
DEMO_TOP_K = 3
DEMO_COARSE_MULTIPLIER = 2

# DirectQA 示例渲染模式:
#   "answer_text" — 示例只给题干 + 所选选项文本, 不给选项列表/字母/Final Answer
#                   行, 切断"抄示例字母或选项原文"的物理通道 (默认)
#   "legacy"      — 历史行为 (完整选项 + "Final Answer: X"), 仅用于复现旧口径
DEMO_RENDER_MODE = "answer_text"
DEMO_RENDER_MODES = ("legacy", "answer_text")

# ===== 消融专用开关 (不影响主实验) =====
# 消融「去语义项 α」与「去能力项 β」时, 是否同时把 δ 置 0。
#
# 原因: quality_score 目前是"这条 demo 答对没有"的二值指示 (答对 1.0 / 答错 0.5,
#       见 m7_demo_repository._build_demonstration)。当 α 或 β 被关掉后, 精排阶段
#       剩下的 β / γ 几乎没有区分度, 于是 δ·quality 会顶替它成为决定项 ——
#       这两组测到的就不再是"少了 α/β", 而是"换成了按答案对错挑 demo"。
#       R1 实测佐证: 纯语义检索(δ=0)的题均正确 demo 仅 1.480, 低于随机基线 1.676;
#       而 α=0 时(δ=0.1)反而最高 2.330 —— 即 δ 在替 α 刷分。
#       置 0 后 δ 从"参赛选手"退回背景。
#
# 代价: 这两组的结论应表述为"在移除质量项后, 语义/能力匹配项的贡献"。
# 注: 主实验 (B0-B5) 一律使用 DEMOSCORE_DELTA, 不受本开关影响。
ABLATION_DROP_DELTA = True

# 已废弃: 仅 DEMO_COORD_SOURCE="semantic" 时仍会读取 (保留以便复现 R1 旧结果)
DEMO_SOFTWEIGHT_TAU = 0.5

# ===== M11: 模型路由器 =====
MODELSCORE_ETA = 0.3
MODELSCORE_LAMBDA = 0.1
MODELSCORE_MU = 0.1

# ===== M12: Cantor 适配器 =====
#   共享 CantorEngine (严格 4 阶段) 使用 VLMClient + 选定 backbone 完成推理,
#   M7 与 M12 共用同一引擎; 以下旧版文本 LLM 配置当前未直接引用, 仅作预留。
# 最终合成阶段强制收敛长文本: 要求输出 "Final Answer: X" 单行,
# 长文本且无 Final Answer 行时自动纠错重试 1 次。
FORCE_FINAL_ANSWER_LINE = True
CANTOR_API_CONFIG = {
    "api_key": os.environ.get("MOONSHOT_API_KEY", ""),
    "base_url": "https://api.moonshot.cn/v1",
    "default_model": "moonshot-v1-8k",
    "temperature": 0.7,
    "max_tokens": 2048,
}

# ===== M13: 实验执行器 =====
# ⚠ 2026-09-19 起 B1 不再使用本表。
# 原 B1 用 `EXPERIMENT_SEEDS[question_index % 5]` 选随机 demo, 导致 200 题里
# 只有 5 种 demo 组合(每种还只作用在一个固定的题号余数类上) —— 退化成
# "5 个任意固定组合", 有效样本数 n=5, 不能当随机基线用。
# 现改为由 qid 派生种子 (见 m13_experiment_runner._stable_seed)。
# 保留本表仅供 scripts/analysis/verify_b0b1_reproducibility.py 复现 R1 的历史结果。
EXPERIMENT_SEEDS = [42, 123, 456, 789, 1024]
STABILITY_RUNS = 10

# ===== M14: 评估器 =====
JUDGE_API_CONFIG = {
    "api_key": os.environ.get("QWEN_API_KEY", ""),
    "base_url": os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    "model": "qwen-plus",
}

# ===== 答案抽取器 (2026-10-10): 解析失败时的"只抽取"兜底 =====
# 宿主 / probe 的原始输出若没有 `Final Answer:` 行(典型: InternVL 惯用长散文),
# 用 DeepSeek 做**只抽取**——严禁自行解题; 必须返回答案 + 依据原文片段,
# 且该片段须在原始输出里**逐字命中**, 否则判为代答、拒绝 (见
# src/online/answer_extractor.py)。抽取不改变判分口径, 只还原"答了但没写成格式"的答案。
ANSWER_EXTRACTOR_ENABLED = True
ANSWER_EXTRACTOR_MODEL = "DeepSeek-Flash"
ANSWER_EXTRACTOR_MAX_CHARS = 8000
ANSWER_RERUN_MAX = 2          # 抽取仍 unresolved 时, 重跑宿主的次数上限

# ===== provider 限流退避 (2026-10-10) =====
# 429 / "请求过于频繁" 类错误在单次调用内用长退避序列 (秒) + 抖动重试;
# 余额/鉴权类错误则直接停止, 不再空烧重试。见 src/utils/vlm_client.py。
RATE_LIMIT_BACKOFF = [5.0, 15.0, 45.0]

# ===== provider 出站限速 (令牌桶, 2026-10-10) =====
# 按 base_url 子串匹配, 每个 provider 一个令牌桶; 未列出的用默认值。
# 用于**主动**限流, 别等 provider 回 429/"请求过于频繁"。见 vlm_client._rate_limit_acquire。
PROVIDER_RATE_LIMIT_QPS = {
    "chat.intern-ai.org.cn": 2.0,   # internvl: 实测限流最凶
    "siliconflow.cn": 3.0,
}
PROVIDER_RATE_LIMIT_QPS_DEFAULT = 5.0

# ===== 探测槽位补采 (2026-10-10) =====
# 某个 probe 槽没有吐出可解析标记(或调用失败)时, 对该槽**有界重探**的次数上限。
# 重探的是**输入**(profile 是路由与检索的输入), 不是按结果调参。
PROBE_SLOT_REPAIR_MAX = 3

# ===== 题型映射 =====
GRADE_DIFFICULTY = {
    "grade school": 0.3,
    "middle school": 0.5,
    "high school": 0.7,
    "college": 0.9,
    "not specified": 0.5,
}

TASK_TYPE_KEYWORDS = {
    "OCR提取":    ["ocr", "text", "extract", "read"],
    "图表分析":   ["chart", "graph", "diagram", "plot", "table", "figure"],
    "空间推理":   ["spatial", "geometry", "position", "location", "shape"],
    "数学推导":   ["math", "calculate", "compute", "equation", "formula"],
    "视觉常识":   ["visual", "common sense", "observe", "identify"],
    "科学推理":   ["science", "physics", "chemistry", "biology", "experiment"],
}

# ===== Phase1 产物路径 =====
PHASE1_PRODUCTS = {
    "anchor_questions": os.path.join(PHASE1_DIR, "anchor_questions.json"),
    "anchor_embeddings": os.path.join(PHASE1_DIR, "anchor_embeddings.npy"),
    "anchor_profiles": os.path.join(PHASE1_DIR, "anchor_profiles.json"),
    # 锚点 profile 的口径指纹 (sidecar)。为何不并进 anchor_profiles.json:
    # 那个文件是裸 list, 有 12 处加载点, 包一层 dict 会全部失效。
    "anchor_profiles_panel": os.path.join(PHASE1_DIR, "anchor_profiles.panel.json"),
    "S_ans": os.path.join(PHASE1_DIR, "S_ans.npy"),
    "svd_U": os.path.join(PHASE1_DIR, "Uk.npy"),
    "svd_Sigma": os.path.join(PHASE1_DIR, "sigma_k.npy"),
    "svd_V": os.path.join(PHASE1_DIR, "Vk.npy"),
    "svd_P": os.path.join(PHASE1_DIR, "P.npy"),
    "svd_P_route": os.path.join(PHASE1_DIR, "P_route.npy"),
    "model_bias": os.path.join(PHASE1_DIR, "model_bias.npy"),
    "svd_Z": os.path.join(PHASE1_DIR, "Z.npy"),
    "demo_repository": os.path.join(PHASE1_DIR, "demo_repository"),
    "demo_svd_coords": os.path.join(PHASE1_DIR, "demo_svd_coords.npy"),
    "demo_semantic_vecs": os.path.join(PHASE1_DIR, "demo_semantic_vecs.npy"),
    "demo_cantor_traces": os.path.join(PHASE1_DIR, "demo_cantor_traces.json"),
    "demo_cantor_traces_v2": os.path.join(PHASE1_DIR, "demo_cantor_traces_v2.json"),
    "demo_profiles": os.path.join(PHASE1_DIR, "demo_profiles.json"),
    "demo_model_affinity": os.path.join(PHASE1_DIR, "demo_model_affinity.npy"),
    "cluster_labels": os.path.join(PHASE1_DIR, "cluster_labels.npy"),
    "train_questions": os.path.join(PHASE1_DIR, "train_questions.json"),
}

# ===== 测试集 profile 磁盘缓存 (2026-09 新增) =====
# 为什么需要这一层:
#   M8 的 probe 输出在 temperature=0 下**也不是确定性的** (实测同一题两次调用
#   答案会变, 一致率约 0.95)。而 profile 是模型路由与 demo 检索的共同输入。
#   若 B3/B4/B5 各起一个进程、各自构建 profile, 三组的查询坐标就会不一致 ——
#   R1 实测跨进程时 backbone 有 37/200 (18.5%) 不同, 这部分差异会被误读成
#   "实验组间效应" (见 《MCoT-SVD_Router_实验设计方案_v2》 §3.1 P4)。
#
#   落盘一份共享缓存后:
#     1) 所有进程读同一份 profile -> 跨进程可比, B3/B5 才能构成干净对照;
#     2) 顺带省掉重复的 probe 调用 (三进程各建 = 1800 次, 预建共享 = 600 次)。
#
# 由 scripts/build_test_profile_cache.py 生成; M13._get_profile 优先读它。
TEST_PROFILE_CACHE = os.path.join(PHASE1_DIR, "test_profiles.json")

# ===== Phase2 产物路径 =====
PHASE2_PRODUCTS = {
    "experiment_results": os.path.join(PHASE2_DIR, "experiment_results.json"),
    "routing_logs": os.path.join(PHASE2_DIR, "routing_logs.json"),
    "cantor_traces": os.path.join(PHASE2_DIR, "cantor_traces.json"),
    "metrics": os.path.join(PHASE2_DIR, "metrics.json"),
}
