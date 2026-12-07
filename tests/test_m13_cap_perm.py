# -*- coding: utf-8 -*-
"""
test_m13_cap_perm.py

测试消融 E-A4「能力项置换」(2026-09-19 加)。

这一组的**科学价值全在于它是一个干净的对照**, 所以测试也要盯住那几条性质:

1. 置换是**双射** —— 200 份能力画像一份不多一份不少, 只是换了配对;
   这是"能力项边缘分布逐位不变"的充要条件。
2. **无不动点** —— 每道题都真的被换过 (随机置换期望会留 1 个不动点)。
3. **可复现**, 且与题目传入顺序无关 (按 qid 排序构造)。
4. **只动一处** —— demo 集与 expert_prior 必须与 B5 逐题相同,
   否则它就不是单因子, 而是又一个"说不清哪里变了"的消融。
5. 置换来源若不在 profile 缓存里, 必须**响亮失败**而不是偷偷调 probe API。
"""
import hashlib
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.experiments.m13_experiment_runner import (  # noqa: E402
    ALL_EXPERIMENTS, CAPABILITY_SOURCE_BY_EXPERIMENT, EXPERIMENT_DEPENDENCIES,
    M13ExperimentRunner,
)
from src.config import SVD_MAPPER_NEIGHBOR_K  # noqa: E402


class _DeterministicEncoder:
    """按 qid 稳定出向量的假编码器。

    为什么不能直接用 fixture 里的 FakeEncoder: 它是**有状态**的 (每次 encode 都推进
    内部 RNG), 于是"同一道题 encode 两次得到不同向量" —— 而真实 CLIP 编码器对同一道题
    是确定性的。用有状态的假编码器会让 demo 检索在 B5 与 E-A4 之间出现**纯属测试脚手架**
    的差异, 从而把"只有骨干变了"这条性质测错。
    """

    def __init__(self, dim: int = 768):
        self.dim = dim

    def encode(self, questions):
        out = []
        for q in questions:
            h = int(hashlib.md5(q.qid.encode("utf-8")).hexdigest()[:8], 16)
            v = np.random.default_rng(h).normal(0, 1, self.dim)
            out.append(v / (np.linalg.norm(v) + 1e-12))
        return np.asarray(out, dtype=np.float32)
from tests.test_m13_experiment_runner import (  # noqa: E402
    CountingProfileBuilder, M13RunnerFixture, make_questions,
)


class TestCapabilityPermutationMapping(M13RunnerFixture):
    """置换本身的四条性质 (纯本地, 不调任何 API)。"""

    def test_bijection(self):
        runner = self.make_runner()
        m = runner._capability_perm_mapping()
        qids = sorted(q.qid for q in self.questions)
        self.assertEqual(sorted(m.keys()), qids)
        # 值域必须也是全体题目 (无重复) → 多集完全保留
        self.assertEqual(sorted(m.values()), qids)
        self.assertEqual(len(set(m.values())), len(qids))

    def test_no_fixed_points(self):
        runner = self.make_runner()
        m = runner._capability_perm_mapping()
        fixed = [q for q, s in m.items() if q == s]
        self.assertEqual(fixed, [], f"存在不动点: {fixed}")

    def test_reproducible_and_seed_sensitive(self):
        m1 = self.make_runner()._capability_perm_mapping()
        m2 = self.make_runner()._capability_perm_mapping()
        self.assertEqual(m1, m2)
        r = self.make_runner()
        r.capability_perm_seed = 7
        r._cap_perm_map = None
        self.assertNotEqual(m1, r._capability_perm_mapping())

    def test_independent_of_question_order(self):
        """按 qid 排序构造 → 打乱传入顺序也得到同一个映射。"""
        m_sorted = self.make_runner()._capability_perm_mapping()
        shuffled = list(reversed(make_questions(n=4)))
        r = M13ExperimentRunner(
            phase1_products=self.phase1_products,
            test_questions=shuffled,
            module_instances=self.module_instances,
        )
        self.assertEqual(r._capability_perm_mapping(), m_sorted)

    def test_single_question_rejected(self):
        r = M13ExperimentRunner(
            phase1_products=self.phase1_products,
            test_questions=make_questions(n=1),
            module_instances=self.module_instances,
        )
        with self.assertRaises(RuntimeError):
            r._capability_perm_mapping()


class TestEA4Registration(unittest.TestCase):
    def test_registered(self):
        self.assertIn("E-A4", ALL_EXPERIMENTS)
        self.assertEqual(CAPABILITY_SOURCE_BY_EXPERIMENT.get("E-A4"), "permute")
        self.assertIn("E-A4", EXPERIMENT_DEPENDENCIES)
        self.assertIn("E-A7", CAPABILITY_SOURCE_BY_EXPERIMENT)
        self.assertEqual(CAPABILITY_SOURCE_BY_EXPERIMENT.get("E-A7"), "raw")
        self.assertEqual(CAPABILITY_SOURCE_BY_EXPERIMENT.get("E-A3"), "zero")


class TestEA4Routing(M13RunnerFixture):
    """路由层面的行为: 能力项来自"另一道题", 其余一律不变。"""

    def make_runner(self, module_instances=None):
        r = super().make_runner(module_instances)
        r._encoder = _DeterministicEncoder()   # 覆盖有状态的 FakeEncoder
        return r

    def _route(self, runner, label, q, i):
        return runner._route_for_experiment(label, q, i)

    def test_capability_comes_from_permuted_source(self):
        runner = self.make_runner()
        q = self.questions[0]
        bb, demos, prior, log = self._route(runner, "E-A4", q, 0)

        self.assertEqual(log["capability_mode"], "permuted_from_other_question")
        src = log["capability_perm_source_qid"]
        self.assertNotEqual(src, q.qid)                      # 无不动点
        self.assertEqual(log["capability_perm_seed"], runner.capability_perm_seed)

        # 记的能力分必须等于 P @ (来源题的能力坐标)
        z_src = runner.module_instances["M9"](
            runner._get_profile(
                next(x for x in self.questions if x.qid == src)),
            runner.anchor_profiles, runner.anchor_svd_coords,
            neighbor_k=SVD_MAPPER_NEIGHBOR_K,
        )
        expect = [float(self.P[l] @ z_src) for l in range(len(self.P))]
        np.testing.assert_allclose(log["capability_scores"], expect, rtol=1e-12)

    def test_only_the_backbone_can_change_vs_b5(self):
        """与 B5 相比: demo 集与 expert_prior 必须**逐题相同**。"""
        runner = self.make_runner()
        for i, q in enumerate(self.questions):
            _, d5, p5, l5 = self._route(runner, "B5", q, i)
            _, d4, p4, l4 = self._route(runner, "E-A4", q, i)
            self.assertEqual([d.drid for d in d5], [d.drid for d in d4],
                             f"{q.qid}: demo 集被牵连了")
            self.assertEqual(p5, p4, f"{q.qid}: expert_prior 被牵连了")
            self.assertEqual(l5["z_route"], l4["z_route"], f"{q.qid}: z_route 变了")

    def test_capability_multiset_preserved(self):
        """整体上: E-A4 用过的那批能力分向量, 与 B5 的那批是同一个多集。"""
        runner = self.make_runner()
        a, b = [], []
        for i, q in enumerate(self.questions):
            _, _, _, l5 = self._route(runner, "B5", q, i)
            z5 = np.asarray(l5["z_route"], dtype=float)
            a.append([float(self.P[l] @ z5) for l in range(len(self.P))])
            _, _, _, l4 = self._route(runner, "E-A4", q, i)
            b.append(l4["capability_scores"])
        self.assertTrue(np.array_equal(np.sort(np.array(a), axis=0),
                                       np.sort(np.array(b), axis=0)))

    def test_missing_source_in_cache_fails_loudly(self):
        """当前题在缓存里、来源题不在 → 必须报错, 不能回退到 probe API。"""
        runner = self.make_runner()
        q = self.questions[0]
        src_qid = runner._capability_perm_mapping()[q.qid]
        fake = {
            "confidences": [0.8, 0.6, 0.9], "answers": ["A", "B", "A"],
            "agreement": 0.67, "entropy": 0.9, "format_stable": True,
            "visual_ground": 0.7, "cost_per_model": [0.5, 0.8, 1.0],
            "slot_ok": [True, True, True], "n_valid": 3,
        }
        runner._disk_profile_cache = {q.qid: fake}   # 只有当前题
        self.assertNotIn(src_qid, runner._disk_profile_cache)
        with self.assertRaises(RuntimeError) as cm:
            self._route(runner, "E-A4", q, 0)
        self.assertIn("不在磁盘缓存", str(cm.exception))

    def test_uncached_regime_falls_back(self):
        """当前题也不在缓存里 (mock 场景) → 走普通路径, 不报错。"""
        runner = self.make_runner()
        runner._disk_profile_cache = {}              # 空缓存
        bb, demos, prior, log = self._route(runner, "E-A4", self.questions[0], 0)
        self.assertEqual(log["capability_mode"], "permuted_from_other_question")


if __name__ == "__main__":
    unittest.main()
