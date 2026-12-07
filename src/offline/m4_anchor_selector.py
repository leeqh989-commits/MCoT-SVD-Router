"""
M4 锚点聚类选择器
对训练集做多模态语义聚类，选出 K 个代表性锚点题目。
纯 numpy 实现 K-Means + 余弦相似度聚类，不依赖 sklearn。
"""
import numpy as np
from typing import List, Dict, Tuple, Optional

from src.config import CLUSTERING_SEED, CLUSTERING_MAX_ITER, CLUSTERING_TOL
from src.common.data_structures import Question


class AnchorSelector:
    """
    基于 K-Means 聚类的锚点选择器。

    对训练题目进行多模态语义聚类后，从每个簇中选择
    距离簇中心最近的题目作为锚点。

    Parameters
    ----------
    K : int
        锚点数量（簇数），默认 200。
    seed : int
        随机种子，默认 42。
    max_iter : int
        最大迭代次数，默认 300。
    tol : float
        收敛容忍度，默认 1e-4。
    """

    def __init__(
        self,
        K: int = 200,
        seed: int = 42,
        max_iter: int = 300,
        tol: float = 1e-4,
        strategy: str = "cluster",
    ) -> None:
        """
        Parameters
        ----------
        strategy : "cluster" (默认) | "random" | "centroid"
            "cluster" : K-Means 余弦聚类后, 每簇取离簇心最近的样本 (代表性锚点)。
            "random"  : 从训练集**均匀随机**抽 K 个 (消融 E-A1 的字面版)。
            "centroid": 取**全局质心最近的 K 个** (消融 E-A1 的强操纵版)。

            为什么要有 random / centroid:
            主实验的锚点是"聚类代表点", 它们承担两个职能 ——
            ① 提供覆盖面 (每个语义区域都有代表); ② 作为 M5 评测/SVD 分解的样本。
            换掉选法只动 ①, 保留 ② 与 K, 是**单因子**地测"锚点代表性值不值钱"。
            注意锚点池与 demo 池是同一批 800 道训练题 (200 锚点 ⊂ 800 demo),
            所以三种策略下的候选池、数量、下游全部一致。

            实测操纵强度 (scripts/analysis/preview_anchor_variants.py, 零 API):
            mean_nearest_distance 相对现状 —— cluster +0.0% / random **+11.2%** /
            centroid **+66.6%**。原因: N/K=800/200=4, 中位簇只有 3 道题,
            所以"取簇心最近"和"随机挑一个"几乎没区别; 要真正破坏覆盖面,
            得用 centroid 那种把所有锚点挤到最密处的做法。
        """
        if strategy not in ("cluster", "random", "centroid"):
            raise ValueError(
                f"[M4] 未知 strategy={strategy!r}; 只支持 'cluster'/'random'/'centroid'。"
            )
        self.strategy = strategy
        self.K = K
        self.seed = seed
        self.max_iter = max_iter
        self.tol = tol

    def select(
        self,
        train_questions: List[Question],
        encoder,
    ) -> Dict:
        """
        执行锚点选择。

        Parameters
        ----------
        train_questions : List[Question]
            训练题目列表。
        encoder
            多模态编码器实例（需实现 encode 方法，
            返回 shape=(N, D) 的嵌入矩阵）。

        Returns
        -------
        Dict
            包含以下键:
            - anchor_questions: List[Question]，K 个锚点题目。
            - anchor_indices: np.ndarray，锚点在训练集中的索引。
            - anchor_embeddings: np.ndarray, shape=(K, 768)，锚点多模态语义向量。
            - cluster_labels: np.ndarray，每个训练题的簇标签。
            - coverage_metrics: Dict，覆盖率指标。
        """
        N = len(train_questions)

        # 1. 编码训练题目
        embeddings = encoder.encode(train_questions)  # (N, 768)
        embeddings = embeddings.astype(np.float64)

        if self.strategy == "random":
            return self._select_random(train_questions, embeddings)

        if self.strategy == "centroid":
            return self._select_centroid(train_questions, embeddings)

        # 2. K-Means 聚类
        labels, centers = self._kmeans_cosine(embeddings)  # labels: (N,), centers: (K, D)

        # 3. 每簇选锚点
        anchor_indices, anchor_embeddings = self._select_anchors(
            embeddings, centers, labels
        )

        anchor_questions = [train_questions[i] for i in anchor_indices]

        # 4. 计算覆盖率指标
        coverage_metrics = self._compute_coverage_metrics(
            embeddings, anchor_embeddings, centers, labels
        )
        # 标记策略, 便于产物自证是用哪种策略生成的 (random 分支里也给这个键)
        coverage_metrics["strategy"] = "cluster"
        # 锚点自身两两距离: 与 random 分支同名同义, 可直接对照
        anc_u = self._l2_normalize_rows(anchor_embeddings)
        _aa = anc_u @ anc_u.T
        _triu = np.triu_indices(len(anchor_embeddings), k=1)
        coverage_metrics["anchor_mean_pairwise_distance"] = (
            float((1.0 - _aa[_triu]).mean()) if len(anchor_embeddings) >= 2
            else float("nan")
        )

        return {
            "anchor_questions": anchor_questions,
            "anchor_indices": anchor_indices,
            "anchor_embeddings": anchor_embeddings.astype(np.float32),
            "cluster_labels": labels,
            "coverage_metrics": coverage_metrics,
        }

    def _select_random(
        self,
        train_questions: List[Question],
        embeddings: np.ndarray,
    ) -> Dict:
        """
        消融 E-A1: 均匀随机抽 K 个训练题作为锚点 (不做聚类)。

        与 cluster 策略的**唯一**差别是"选哪 K 个":
            候选池、K、编码器、下游 M5/M6/M7 全部不变。
        返回的键与 cluster 策略完全一致, 以便 run_phase1 无差别消费。

        `cluster_labels` 全部置 -1 —— 标准约定, 表示"没有簇归属"。
        (已核对: 除 config 里的路径外, 全项目没有别的消费者读这个文件。)

        `coverage_metrics` 里 mean_nearest_distance / outlier_rate 仍是**同一套定义**,
        所以可以直接与 cluster 策略对照 —— 随机锚点这两个数一定会变差,
        那正是"消融确实生效"的证据。两个簇相关指标在无簇时为 NaN。
        """
        N = len(train_questions)
        K = min(self.K, N)
        rng = np.random.RandomState(self.seed)
        anchor_indices = np.sort(rng.choice(N, size=K, replace=False))
        anchor_embeddings = embeddings[anchor_indices]
        labels = np.full(N, -1, dtype=np.int32)

        # 覆盖率: 只算与策略无关的那两项 (最近距离 / 离群率)
        emb_u = self._l2_normalize_rows(embeddings)
        anc_u = self._l2_normalize_rows(anchor_embeddings)
        nearest_dist = 1.0 - (emb_u @ anc_u.T).max(axis=1)
        # 锚点自身两两距离: 随机抽样的"多样性"指标 (cluster 策略里对应"簇间距离")
        aa = anc_u @ anc_u.T
        triu = np.triu_indices(K, k=1)
        anchor_pairwise = float((1.0 - aa[triu]).mean()) if K >= 2 else float("nan")

        return {
            "anchor_questions": [train_questions[i] for i in anchor_indices],
            "anchor_indices": anchor_indices,
            "anchor_embeddings": anchor_embeddings.astype(np.float32),
            "cluster_labels": labels,
            "coverage_metrics": {
                "mean_nearest_distance": float(nearest_dist.mean()),
                "outlier_rate": float((nearest_dist > 0.5).mean()),
                # 无簇 → 这两个指标未定义, 明确给 NaN 而不是编一个数
                "intra_cluster_distance": float("nan"),
                "inter_cluster_distance": float("nan"),
                "anchor_mean_pairwise_distance": anchor_pairwise,
                "strategy": "random",
            },
        }

    def _select_centroid(
        self,
        train_questions: List[Question],
        embeddings: np.ndarray,
    ) -> Dict:
        """
        消融 E-A1 的**强操纵版**: 取全局质心最近的 K 个训练题作为锚点。

        与 random 版的目的相同 (去掉"覆盖面"), 但操纵强度大得多:
        所有锚点挤在语义空间最密的区域, 边缘区域完全没有代表。

        为什么需要它: 实测 K=200/800 时 `random` 只让 mean_nearest_distance 变差
        **11.2%** (中位簇只有 3 道题, 聚类本来就没做多少事), 这么小的操纵
        几乎不可能在 6.5pp 的可检测线下看到准确率变化;
        而本策略把同一个指标变差 **66.6%**，K、候选池、下游全部不变。
        两者一起跑就得到一条**剂量-反应曲线**(覆盖变差 11% vs 67%), 比单个 null 有用得多。
        """
        N = len(train_questions)
        K = min(self.K, N)
        emb_u = self._l2_normalize_rows(embeddings)
        g = emb_u.mean(axis=0)
        g = g / (np.linalg.norm(g) + 1e-12)
        anchor_indices = np.sort(np.argsort(-(emb_u @ g))[:K])
        anchor_embeddings = embeddings[anchor_indices]
        labels = np.full(N, -1, dtype=np.int32)

        anc_u = self._l2_normalize_rows(anchor_embeddings)
        nearest_dist = 1.0 - (emb_u @ anc_u.T).max(axis=1)
        aa = anc_u @ anc_u.T
        triu = np.triu_indices(K, k=1)
        anchor_pairwise = float((1.0 - aa[triu]).mean()) if K >= 2 else float("nan")

        return {
            "anchor_questions": [train_questions[i] for i in anchor_indices],
            "anchor_indices": anchor_indices,
            "anchor_embeddings": anchor_embeddings.astype(np.float32),
            "cluster_labels": labels,
            "coverage_metrics": {
                "mean_nearest_distance": float(nearest_dist.mean()),
                "outlier_rate": float((nearest_dist > 0.5).mean()),
                "intra_cluster_distance": float("nan"),
                "inter_cluster_distance": float("nan"),
                "anchor_mean_pairwise_distance": anchor_pairwise,
                "strategy": "centroid",
            },
        }

    def _kmeans_cosine(
        self, embeddings: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        纯 numpy 实现的 K-Means 聚类（基于余弦相似度）。

        使用余弦相似度进行样本分配，簇中心更新为簇内样本均值
        并做 L2 归一化。

        Parameters
        ----------
        embeddings : np.ndarray
            shape=(N, D)，L2 归一化后的嵌入向量。

        Returns
        -------
        labels : np.ndarray
            shape=(N,)，簇标签。
        centers : np.ndarray
            shape=(K, D)，簇中心向量（L2 归一化）。
        """
        N, D = embeddings.shape
        K = min(self.K, N)

        rng = np.random.RandomState(self.seed)

        # L2 归一化输入
        embeddings_norm = self._l2_normalize_rows(embeddings)

        # 随机选 K 个样本作为初始中心
        init_indices = rng.choice(N, size=K, replace=False)
        centers = embeddings_norm[init_indices].copy()  # (K, D)

        labels = np.zeros(N, dtype=np.int32)

        for iteration in range(self.max_iter):
            # 分配：每个样本归入余弦相似度最大的中心
            # 余弦相似度 = embeddings_norm @ centers.T
            similarities = embeddings_norm @ centers.T  # (N, K)
            new_labels = np.argmax(similarities, axis=1)  # (N,)

            # 更新：簇中心 = 簇内样本均值
            new_centers = np.zeros((K, D), dtype=np.float64)
            for k in range(K):
                mask = new_labels == k
                if mask.sum() > 0:
                    new_centers[k] = embeddings[mask].mean(axis=0)
                else:
                    # 空簇：随机重选中心
                    new_centers[k] = embeddings[rng.choice(N)]

            # L2 归一化新中心
            new_centers = self._l2_normalize_rows(new_centers)

            # 检查收敛
            center_shift = np.max(
                1.0 - np.sum(centers * new_centers, axis=1)
            )
            centers = new_centers
            labels = new_labels

            if center_shift < self.tol:
                break

        return labels, centers

    def _select_anchors(
        self,
        embeddings: np.ndarray,
        centers: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从每个簇中选取距离中心最近的样本作为锚点。

        Parameters
        ----------
        embeddings : np.ndarray
            shape=(N, D)，嵌入向量。
        centers : np.ndarray
            shape=(K, D)，簇中心向量（L2 归一化）。
        labels : np.ndarray
            shape=(N,)，簇标签。

        Returns
        -------
        anchor_indices : np.ndarray
            shape=(K,)，锚点在训练集中的索引。
        anchor_embeddings : np.ndarray
            shape=(K, D)，锚点嵌入向量。
        """
        K = centers.shape[0]
        embeddings_norm = self._l2_normalize_rows(embeddings)

        anchor_indices = np.zeros(K, dtype=np.int64)
        anchor_embeddings = np.zeros((K, embeddings.shape[1]), dtype=np.float64)

        for k in range(K):
            mask = labels == k
            if mask.sum() == 0:
                continue

            cluster_embeddings = embeddings_norm[mask]
            cluster_indices = np.where(mask)[0]

            # 计算簇内每个样本到中心的余弦相似度
            similarities = cluster_embeddings @ centers[k]  # (cluster_size,)
            best_local = np.argmax(similarities)

            anchor_indices[k] = cluster_indices[best_local]
            anchor_embeddings[k] = embeddings[cluster_indices[best_local]]

        return anchor_indices, anchor_embeddings

    def _compute_coverage_metrics(
        self,
        embeddings: np.ndarray,
        anchor_embeddings: np.ndarray,
        centers: np.ndarray,
        labels: np.ndarray,
    ) -> Dict[str, float]:
        """
        计算覆盖率指标。

        Parameters
        ----------
        embeddings : np.ndarray
            shape=(N, D)，所有训练题嵌入。
        anchor_embeddings : np.ndarray
            shape=(K, D)，锚点嵌入。
        centers : np.ndarray
            shape=(K, D)，簇中心。
        labels : np.ndarray
            shape=(N,)，簇标签。

        Returns
        -------
        Dict[str, float]
            包含:
            - mean_nearest_distance: 每个训练题到最近锚点的余弦距离均值。
            - outlier_rate: 到最近锚点距离 > 0.5 的比例。
            - intra_cluster_distance: 簇内两两余弦距离均值。
            - inter_cluster_distance: 簇中心两两余弦距离均值。
        """
        N = embeddings.shape[0]
        K = centers.shape[0]

        embeddings_norm = self._l2_normalize_rows(embeddings)
        anchor_norm = self._l2_normalize_rows(anchor_embeddings)

        # 每个训练题到最近锚点的余弦距离 (1 - cos_sim)
        sim_to_anchors = embeddings_norm @ anchor_norm.T  # (N, K)
        nearest_sim = sim_to_anchors.max(axis=1)           # (N,)
        nearest_dist = 1.0 - nearest_sim                   # (N,)

        mean_nearest_distance = float(nearest_dist.mean())
        outlier_rate = float((nearest_dist > 0.5).mean())

        # 簇内两两余弦距离均值
        intra_dists = []
        for k in range(K):
            mask = labels == k
            cluster_size = mask.sum()
            if cluster_size < 2:
                continue
            cluster_vecs = embeddings_norm[mask]
            # 簇内余弦相似度矩阵
            sim_matrix = cluster_vecs @ cluster_vecs.T
            # 取上三角（排除对角线）
            triu_idx = np.triu_indices(cluster_size, k=1)
            cluster_dists = 1.0 - sim_matrix[triu_idx]
            intra_dists.extend(cluster_dists.tolist())

        intra_cluster_distance = float(np.mean(intra_dists)) if intra_dists else 0.0

        # 簇中心两两余弦距离均值
        center_sim = centers @ centers.T  # (K, K)
        triu_idx = np.triu_indices(K, k=1)
        inter_dists = 1.0 - center_sim[triu_idx]
        inter_cluster_distance = float(inter_dists.mean()) if len(inter_dists) > 0 else 0.0

        return {
            "mean_nearest_distance": mean_nearest_distance,
            "outlier_rate": outlier_rate,
            "intra_cluster_distance": intra_cluster_distance,
            "inter_cluster_distance": inter_cluster_distance,
        }

    @staticmethod
    def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
        """
        对矩阵每一行做 L2 归一化。

        Parameters
        ----------
        matrix : np.ndarray
            shape=(N, D)。

        Returns
        -------
        np.ndarray
            L2 归一化后的矩阵。
        """
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return matrix / norms


# ===== 调试入口 =====
if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    from src.config import N_TRAIN_SUBSET
    from src.offline.m1_dataloader import load_dataset
    from src.offline.m2_multimodal_encoder import MultimodalEncoder

    print("===== M4 锚点聚类选择器 =====\n")

    # 加载数据
    N = min(N_TRAIN_SUBSET, 50)
    train_qs, _ = load_dataset("scienceqa", n_train=N)
    print(f"ScienceQA 训练题: {len(train_qs)} 道")
    with_img = sum(1 for q in train_qs if q.image_path)
    print(f"  有图片: {with_img}/{len(train_qs)}")

    # 编码
    encoder = MultimodalEncoder()
    embeddings = encoder.encode(train_qs)
    print(f"  CLIP 编码: {embeddings.shape}, L2 norm={np.linalg.norm(embeddings[0]):.4f}")

    # 聚类选锚点 (K 不能超过样本数)
    K = min(10, len(train_qs))
    print(f"\nK-Means 聚类 (K={K})...")
    selector = AnchorSelector(K=K)
    result = selector.select(train_qs, encoder)

    # 结果
    anchor_qs = result["anchor_questions"]
    anchor_emb = result["anchor_embeddings"]
    labels = result["cluster_labels"]
    cov = result["coverage_metrics"]

    print(f"\n锚点选择结果:")
    print(f"  锚点数: {len(anchor_qs)}")
    print(f"  anchor_embeddings: {anchor_emb.shape}")
    print(f"  簇分布: {np.bincount(labels[labels >= 0])}")

    print(f"\n覆盖率指标:")
    for k, v in cov.items():
        print(f"  {k}: {v:.4f}")

    print(f"\n锚点题目预览:")
    for i, q in enumerate(anchor_qs[:5]):
        text = q.question_text[:60].replace("\n", " ")
        print(f"  [{i}] {q.qid} | {q.task_type} | {text}...")

    # MathVista
    print(f"\n--- MathVista 测试 ---")
    N2 = min(N_TRAIN_SUBSET, 50)
    train_qs2, _ = load_dataset("mathvista", n_train=N2)
    print(f"MathVista 训练题: {len(train_qs2)} 道")
    with_img2 = sum(1 for q in train_qs2 if q.image_path)
    print(f"  有图片: {with_img2}/{len(train_qs2)}")

    embeddings2 = encoder.encode(train_qs2)
    print(f"  CLIP 编码: {embeddings2.shape}")

    K2 = min(10, len(train_qs2))
    selector2 = AnchorSelector(K=K2)
    result2 = selector2.select(train_qs2, encoder)

    anchor_qs2 = result2["anchor_questions"]
    cov2 = result2["coverage_metrics"]
    labels2 = result2["cluster_labels"]

    print(f"\n锚点选择结果:")
    print(f"  锚点数: {len(anchor_qs2)}")
    print(f"  簇分布: {np.bincount(labels2[labels2 >= 0])}")
    print(f"\n覆盖率指标:")
    for k, v in cov2.items():
        print(f"  {k}: {v:.4f}")

    print(f"\n锚点题目预览:")
    for i, q in enumerate(anchor_qs2[:5]):
        text = q.question_text[:60].replace("\n", " ")
        print(f"  [{i}] {q.qid} | {q.task_type} | {text}...")

    print(f"\n✓ M4 调试通过")
