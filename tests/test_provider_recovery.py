"""Offline fault-injection tests: never call real providers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from src.utils import provider_stop as guard
from src.common.data_structures import Question
from src.experiments.m13_experiment_runner import M13ExperimentRunner
from src.evaluation.m14_metrics_calculator import M14MetricsCalculator
from src.online.cantor_engine import CantorEngine
from src.utils.vlm_client import VLMClient


def question(i):
    return Question(qid="q" + str(i), image_path=None, question_text="question " + str(i),
                    choices=["a", "b"], answer="A", question_type="multi_choice")


def result(q, answer="B"):
    return {"prediction": answer, "ground_truth": q.answer,
            "routing_log": {"qid": q.qid, "backbone": "model", "demo_ids": []},
            "cantor_trace": {"qid": q.qid, "final_answer": answer,
                              "total_tokens": 10, "total_cost": 0.01, "total_latency": 0.0}}


class ProviderRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(guard.configure)
        self.directory = Path(self.tmp.name)
        self.marker = self.directory / "STOP_PROVIDER.json"
        guard.configure(str(self.marker), str(self.directory / "calls.jsonl"))

    def runner(self, workers=1, resume=False, call=None, name="run"):
        r = object.__new__(M13ExperimentRunner)
        r.output_dir = str(self.directory / name)
        os.makedirs(r.output_dir, exist_ok=True)
        r.test_questions = [question(i) for i in range(4)]
        r.host_id = "DirectQA"
        r.run_id = name
        r.resume = resume
        r.question_workers = workers
        r.profile_cache_path = None
        r.model_configs = [{"name": "model"}]
        r.calibration_params = {"demo_k": 3}
        r._trace_sidecar = None
        r.enable_trace_sidecar = False
        r.skipped_experiments = []
        r._check_dependencies = lambda label: True
        r._run_single_question = call or (lambda label, q, qi: result(q))
        return r

    def test_billing_vs_rate_limit_classification_and_other_process_stop(self):
        for message in ["Arrearage", "overdue-payment", "余额不足", "Error code: 429 {'code': '1113'}"]:
            self.assertEqual(guard.fatal_reason(message), "billing")
        self.assertIsNone(guard.fatal_reason("Error code: 429 insufficient_quota tokens per minute"))
        with self.assertRaises(guard.ProviderStopped):
            guard.raise_if_stopped(RuntimeError("Arrearage"), model="m", provider="https://example.com/v1")
        code = ("from src.utils import provider_stop as g; "
                "g.configure(" + repr(str(self.marker)) + "); g.check()")
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ProviderStopped", proc.stderr)
        self.assertEqual(json.loads(self.marker.read_text())["provider"], "example.com")

    def test_serial_flush_then_resume_keeps_wrong_completed_answers(self):
        called = []
        def fail(label, q, qi):
            called.append(q.qid)
            if qi == 1:
                guard.raise_if_stopped(RuntimeError("余额不足"))
            return result(q, "B")
        r = self.runner(call=fail)
        with self.assertRaises(guard.ProviderStopped):
            r._run_experiment("Base")
        self.assertEqual(called, ["q0", "q1"])
        saved = list(Path(r.output_dir).glob("checkpoints/run/Base/*.json"))
        self.assertEqual(sum(json.loads(p.read_text())["status"] == "complete" for p in saved), 1)
        self.marker.unlink()
        resumed_calls = []
        r2 = self.runner(resume=True, call=lambda l, q, i: (resumed_calls.append(q.qid) or result(q, "A")))
        actual = r2._run_experiment("Base")
        self.assertEqual(resumed_calls, ["q1", "q2", "q3"])
        self.assertEqual(actual["predictions"], ["B", "A", "A", "A"])
        self.assertEqual([x["qid"] for x in actual["routing_logs"]], ["q0", "q1", "q2", "q3"])
        path = Path(r.output_dir) / "stream/run/Base/predictions.jsonl"
        self.assertEqual(len(path.read_text().splitlines()), 4)

    def test_parallel_bounds_and_preserves_inflight_success(self):
        started = []
        event = threading.Event()
        def fail(label, q, qi):
            started.append(qi)
            if qi == 0:
                event.wait(3)
                guard.raise_if_stopped(RuntimeError("Arrearage"))
            event.set()
            time.sleep(0.04)
            return result(q)
        r = self.runner(workers=2, call=fail)
        with self.assertRaises(guard.ProviderStopped):
            r._run_experiment("Base")
        self.assertEqual(sorted(started), [0, 1])
        path = r._checkpoint_path("Base", question(1))
        self.assertEqual(json.loads(Path(path).read_text())["status"], "complete")

    def test_parallel_completion_does_not_change_result_order_or_content(self):
        guard.configure()
        serial = self.runner(name="serial")._run_experiment("Base")
        def delayed(label, q, qi):
            time.sleep((3 - qi) * 0.01)
            return result(q)
        parallel = self.runner(workers=2, call=delayed, name="parallel")._run_experiment("Base")
        self.assertEqual(serial, parallel)

    def test_new_run_does_not_silently_overwrite_existing_checkpoint(self):
        r = self.runner()
        r._run_experiment("Base")
        with self.assertRaises(FileExistsError):
            self.runner()._run_experiment("Base")
        r2 = self.runner(resume=True)
        r2.calibration_params["demo_k"] = 1
        with self.assertRaises(ValueError):
            r2._run_experiment("Base")

    def test_previous_completed_group_survives_next_group_failure(self):
        def f(label, q, qi):
            if label == "second":
                guard.raise_if_stopped(RuntimeError("Arrearage"))
            return result(q)
        r = self.runner(call=f)
        with self.assertRaises(guard.ProviderStopped):
            r.run_experiments(["first", "second"])
        data = json.loads((Path(r.output_dir) / "experiment_results.json").read_text())
        self.assertEqual(len(data["first"]["predictions"]), 4)
        self.assertNotIn("second", data)

    def test_cantor_does_not_swallow_billing_at_decision(self):
        class Client:
            def call_with_image(self, **kwargs):
                raise RuntimeError("Arrearage overdue-payment")
        engine = CantorEngine(vlm_client=Client())
        with self.assertRaises(guard.ProviderStopped):
            engine.run(question(0), "model", selected_demos=[])
        self.assertTrue(self.marker.exists())

    def calculator(self, client):
        calc = M14MetricsCalculator(judge_api_config={"api_key": "dummy", "base_url": "https://example.com/v1", "model": "judge"},
                                    judge_cache_path=str(self.directory / "judge.json"), retry_failed_judgments=True)
        calc._judge_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=client)))
        return calc

    def test_judge_billing_preserves_false_verdict_and_resume_only_missing(self):
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            if len(calls) == 2:
                raise RuntimeError("Arrearage")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="NO"))],
                                   usage=SimpleNamespace(total_tokens=3))
        calc = self.calculator(create)
        with self.assertRaises(guard.ProviderStopped):
            calc.compute_all(["B"] * 4, ["A"] * 4, [question(i) for i in range(4)], include_audit=True)
        self.assertEqual(len(json.loads((self.directory / "judge.json").read_text())["records"]), 1)
        self.marker.unlink()
        resumed = []
        def next_create(**kwargs):
            resumed.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="YES"))], usage=None)
        final = self.calculator(next_create).compute_all(["B"] * 4, ["A"] * 4,
                                                        [question(i) for i in range(4)], include_audit=True)
        self.assertEqual(len(resumed), 3)
        self.assertEqual(final["NCorrect"], 3)  # Cached NO remains NO.
        self.assertEqual(final["NJudgeCovered"], 4)

    def test_transport_preserves_normal_request_arguments(self):
        captured = []
        def create(**kwargs):
            captured.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="A"), finish_reason="stop")],
                                   usage=SimpleNamespace(total_tokens=7))
        client = VLMClient(config={"max_retries": 1, "temperature": 0.25, "max_tokens": 101},
                           model_list=[{"name": "model", "model_id": "id", "cost": 1, "base_url": "https://example.com/v1"}])
        client._get_client = lambda name: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        client._call_api("model", "system", "user", max_tokens=17)
        guard.configure()
        client._call_api("model", "system", "user", max_tokens=17)
        self.assertEqual(captured[0], captured[1])


    def test_billing_propagates_from_expert_and_synthesis_without_fallback(self):
        for failing_call in [2, 3]:
            if self.marker.exists():
                self.marker.unlink()
            class Client:
                def __init__(self):
                    self.calls = 0
                def call_with_image(self, **kwargs):
                    self.calls += 1
                    if self.calls == failing_call:
                        raise RuntimeError("Arrearage")
                    answer = ('{"decision":"read","sub-tasks":["VisionIQ Analyst: read"]}'
                              if "JSON" in kwargs["system_prompt"] else "Final Answer: A")
                    return {"answer": answer, "tokens_used": 1, "cost": 0.0,
                            "latency": 0.01, "finish_reason": "stop"}
            client = Client()
            with self.assertRaises(guard.ProviderStopped):
                CantorEngine(vlm_client=client).run(question(0), "model", selected_demos=[])
            self.assertEqual(client.calls, failing_call)

    def test_normal_cantor_requests_and_decisions_identical_with_guard(self):
        class Client:
            def __init__(self):
                self.requests = []
            def call_with_image(self, **kwargs):
                self.requests.append(kwargs)
                answer = ('{"decision":"read","sub-tasks":["VisionIQ Analyst: read"]}'
                          if "JSON" in kwargs["system_prompt"] else "Final Answer: A")
                return {"answer": answer, "tokens_used": 1, "cost": 0.0,
                        "latency": 0.01, "finish_reason": "stop"}
        a = Client()
        guarded = CantorEngine(vlm_client=a).run(question(0), "model", selected_demos=[])
        guard.configure()
        b = Client()
        plain = CantorEngine(vlm_client=b).run(question(0), "model", selected_demos=[])
        self.assertEqual(a.requests, b.requests)
        self.assertEqual(guarded.final_answer, plain.final_answer)
        self.assertEqual(guarded.sub_tasks, plain.sub_tasks)
        self.assertEqual(guarded.expert_answers, plain.expert_answers)
        self.assertEqual(guarded.total_tokens, plain.total_tokens)

    def test_resume_manifest_keeps_original_and_allows_lower_workers(self):
        from scripts.run_phase2 import _write_run_manifest
        directory = str(self.directory / "manifest")
        args = dict(out_dir=directory, run_id="run", groups=["Base"],
                    test_questions=[question(0)], protocol="calibration_v3",
                    dataset="mathvista", phase1_products={}, host="Cantor",
                    model_pool_size=6, calibration_params={"demo_k": 3})
        _write_run_manifest(**args, question_workers=2)
        path = Path(directory) / "run_manifest.json"
        original = path.read_bytes()
        _write_run_manifest(**args, question_workers=1, resume=True)
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaises(ValueError):
            _write_run_manifest(**{**args, "calibration_params": {"demo_k": 1}}, resume=True)
        self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
