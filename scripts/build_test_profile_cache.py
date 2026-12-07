# -*- coding: utf-8 -*-
"""
预建测试集 profile 共享缓存 (供 B3/B4/B5 并行跑时读取)。

为什么需要
----------
M8 的 probe 输出在 temperature=0 下**也不确定** (实测同题两次调用答案会变,
一致率约 0.95)。profile 是模型路由和 demo 检索的共同输入, 所以:
  * 三个实验各起一个进程、各自构建 profile  -> 三组查询坐标不一致
    -> R1 实测 backbone 有 37/200 (18.5%) 不同, 该差异会被误读成组间效应
       (v2 方案 §3.1 的 P4)
  * 预建一份落盘缓存, 所有进程读同一份 -> 跨进程可比, 且 probe 调用只花一遍

产物
----
    {PHASE1_DIR}/test_profiles.json
        {"panel": [...probe 名...], "n": N, "profiles": {qid: profile}, ...}

M13 加载时会校验 panel 是否与当前 config 一致; 不一致就忽略缓存并回退到 API,
避免"换了 probe 却还在读旧缓存"这种脏情况。

用法
----
    python scripts/build_test_profile_cache.py --dry-run          # 只体检
    python scripts/build_test_profile_cache.py --limit 5           # 只建前 5 题 (冒烟)
    python scripts/build_test_profile_cache.py --workers 6         # 全量, 6 并发
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import (  # noqa: E402
    TEST_PROFILE_CACHE, PROBE_MODELS, VLM_CLIENT_CONFIG, N_TEST_SUBSET,
)
from src.utils.vlm_client import VLMClient  # noqa: E402

_print_lock = threading.Lock()


def out(s=""):
    with _print_lock:
        print(s, flush=True)


def panel_names():
    return [m["name"] for m in PROBE_MODELS]


def load_cache(cache_path):
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    return {"panel": panel_names(), "profiles": {}}


def save_cache(cache_path, d):
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    tmp = cache_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, cache_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--questions-file", default=None,
                    help="explicit frozen question JSON for this dataset/split")
    ap.add_argument("--cache-file", default=None,
                    help="output cache path under the selected Phase-1 snapshot")
    ap.add_argument("--limit", type=int, default=None,
                    help="只建前 N 道测试题 (冒烟用); 默认全部")
    ap.add_argument("--workers", type=int, default=6,
                    help="并发线程数; 默认 6")
    ap.add_argument("--force", action="store_true",
                    help="忽略已有缓存, 全部重建")
    ap.add_argument("--repair", action="store_true",
                    help="删掉带坏槽(slot_ok=False)的条目, 让本次只补采它们")
    a = ap.parse_args()

    from src.common.data_structures import Question
    cache_path = a.cache_file or TEST_PROFILE_CACHE
    if a.questions_file:
        with open(a.questions_file, encoding="utf-8") as stream:
            test_q = [Question.from_dict(q) for q in json.load(stream)]
    else:
        from src.offline.m1_dataloader import load_dataset
        _, test_q = load_dataset("mathvista")
        if N_TEST_SUBSET is not None:
            test_q = test_q[:N_TEST_SUBSET]
    if len({q.qid for q in test_q}) != len(test_q):
        raise ValueError("duplicate qids in profile-cache question file")
    if a.limit is not None:
        test_q = test_q[:a.limit]

    out("=" * 78)
    out("预建测试集 profile 共享缓存")
    out("=" * 78)
    out(f"probe 面板 : {panel_names()}")
    out(f"测试题数   : {len(test_q)}"
        + (f"  (--limit {a.limit})" if a.limit else ""))
    out(f"并发       : {a.workers} 线程")
    out(f"输出       : {cache_path}")

    d = load_cache(cache_path)
    extra = set(d.get("profiles", {})) - {q.qid for q in test_q}
    if extra and not a.force:
        raise ValueError(f"cache has {len(extra)} qids outside selected question file")
    if d.get("panel") != panel_names() and d.get("profiles"):
        out(f"\n⚠ 已有缓存的 panel = {d.get('panel')}")
        out(f"  与当前 config 不一致 -> 将丢弃重建")
        if not a.force:
            raise ValueError("profile cache probe panel mismatch; choose a fresh cache path")
        d = {"panel": panel_names(), "profiles": {}}
    if a.force:
        d = {"panel": panel_names(), "profiles": {}}

    if a.repair:
        # 为什么需要: build_profile 会把单个 probe 的异常降级成一个坏槽
        # (answer='ERROR', slot_ok=False) 然后正常返回, 所以脚本末尾那行
        # "失败 0" 抓不到这种污染。这里主动把带坏槽的条目删掉, 交给本次重采。
        broken = [q for q, p in d["profiles"].items()
                  if not all(p.get("slot_ok") or [True] * len(PROBE_MODELS))]
        for q in broken:
            d["profiles"].pop(q, None)
        out(f"[repair] 删除带坏槽的条目 {len(broken)} 个: {broken}")

    done = d["profiles"]
    qids = [q.qid for q in test_q]
    broken_existing = [qid for qid in qids if qid in done and
                       (not all(done[qid].get("slot_ok") or []) or
                        any(done[qid].get("probe_error_by_model") or []))]
    if broken_existing and not a.repair and not a.force:
        raise ValueError(f"cache has {len(broken_existing)} failed probe profiles; use --repair")
    todo = [q for q in test_q if q.qid not in done]
    out(f"已缓存     : {len(done)} 条;  本次待建 {len(todo)} 条")
    out(f"预计调用   : {len(todo) * len(PROBE_MODELS)} 次")
    if a.dry_run:
        if todo:
            q = todo[0]
            out(f"\n样例: {q.qid}  图片存在={os.path.exists(q.image_path) if q.image_path else False}")
        out("\n[dry-run] 未做任何 API 调用")
        out("=" * 78)
        return 0
    if not todo:
        out("\n无需构建, 缓存已完整。")
        out("=" * 78)
        return 0

    # Cache construction must be bounded even though InternVL's formal-run
    # registry allows a 900s generation timeout.  A stalled probe should be
    # recorded as a failed slot and retried on a later pass, rather than block
    # the whole 152-question queue indefinitely.
    cache_config = dict(VLM_CLIENT_CONFIG)
    cache_config["timeout_override"] = min(
        int(cache_config.get("timeout_override", cache_config.get("timeout", 300))),
        300,
    )
    cache_config["image_data_uri_max_bytes"] = min(
        int(cache_config.get("image_data_uri_max_bytes", 8 * 1024 * 1024)),
        8 * 1024 * 1024,
    )
    d["transport_image_limit_bytes"] = cache_config["image_data_uri_max_bytes"]
    vc = VLMClient(config=cache_config)
    # 预热 OpenAI client: 消除 _get_client 的延迟创建竞态
    for m in PROBE_MODELS:
        vc._get_client(m["name"])
    out("已预热 OpenAI client, 开始并发构建...\n")

    from src.online.m8_profile_builder import build_profile

    t0 = time.time()
    n_ok = n_err = 0
    fail_qids = []

    def work(q):
        try:
            return q.qid, build_profile(q, probe_models=PROBE_MODELS,
                                        vlm_client=vc), None
        except Exception as e:  # noqa: BLE001
            return q.qid, None, f"{type(e).__name__}: {str(e)[:120]}"

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(work, q): q for q in todo}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            qid, prof, err = fut.result()
            if prof is None:
                n_err += 1
                fail_qids.append(qid)
                out(f"  [{i}/{len(todo)}] ❌ {qid}: {err}")
            else:
                if all(prof.get("slot_ok") or []) and not any(prof.get("probe_error_by_model") or []):
                    done[qid] = prof
                    n_ok += 1
                else:
                    n_err += 1
                    fail_qids.append(qid)
                    out(f"  [{i}/{len(todo)}] bad probe slot: {qid}")
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                eta = el / i * (len(todo) - i)
                out(f"  进度 {i}/{len(todo)}  已用 {el:.0f}s  ETA {eta:.0f}s")
                save_cache(cache_path, d)          # 增量落盘, 中断可续

    d["n"] = len(done)
    d["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    d["failures"] = fail_qids
    save_cache(cache_path, d)

    out("")
    out("=" * 78)
    out(f"完成: 成功 {n_ok}, 失败 {n_err}, 缓存共 {len(done)}/{len(qids)} 条")
    if fail_qids:
        out(f"失败题目: {fail_qids[:10]}")
    out(f"耗时 {(time.time()-t0)/60:.1f} min")
    out(f"输出: {cache_path}")
    out("=" * 78)
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
