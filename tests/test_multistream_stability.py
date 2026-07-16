from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def load_multistream_stability_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_multistream_stability_test.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("run_multistream_stability_test", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STREAM_IDS = ("a", "b", "c")


def signature(sha256: str) -> dict[str, object]:
    return {
        "sha256": sha256,
        "summary": {
            "prediction_rows": 2,
            "track_ids": [1],
            "prediction_status_counts": {"ok": 2},
            "normalized_lifecycle": {
                "normalized_session_id": "source-session",
                "unexpected_session_resets": 0,
                "unexpected_order_resets": 0,
                "unexpected_manual_resets": 0,
                "unexpected_frames_rejected": 0,
            },
            "last_history_point": [4.0, 5.0],
            "last_future_point": [6.0, 7.0],
        },
    }


def passing_metrics() -> dict[str, object]:
    per_stream_signatures = {
        stream_id: signature(f"sha-{stream_id}") for stream_id in STREAM_IDS
    }
    return {
        "expected_frames": 300,
        "frames_processed": 300,
        "cycles": 2,
        "failed_updates": 1,
        "fault_injections": 1,
        "isolated_faults": 1,
        "fault_recoveries": 1,
        "unexpected_errors": 0,
        "fault_events": [
            {
                "cycle": 0,
                "frame_number": 15,
                "stream_id": "b",
                "mode": "frame_order",
                "expected_exception": "FrameOrderError",
                "observed_exception": "FrameOrderError",
                "error_code": "frame_order",
                "history_established": True,
                "target_retry_succeeded": True,
                "peer_streams_succeeded": True,
                "peer_reset_counts_unchanged": True,
                "isolated": True,
            }
        ],
        "capacity_rejections": 0,
        "active_streams": 3,
        "max_active_streams": 3,
        "model_load_count": 1,
        "inference_failures": 0,
        "missing_stream_id_predictions": 0,
        "worker_threads": 3,
        "processing_fps": 30.0,
        "rss_peak_growth_mb": 2.0,
        "gpu_peak_growth_mb": 1.0,
        "max_active_tracks_total": 25,
        "per_stream_expected_frames": {"a": 100, "b": 100, "c": 100},
        "per_stream_processed_frames": {"a": 100, "b": 100, "c": 100},
        "cycle_signatures": [
            {"inference_calls": 50, "prediction_status_counts": {"ok": 40}},
            {"inference_calls": 50, "prediction_status_counts": {"ok": 40}},
        ],
        "per_stream_cycle_signatures": [
            {"cycle": 0, "streams": copy.deepcopy(per_stream_signatures)},
            {"cycle": 1, "streams": copy.deepcopy(per_stream_signatures)},
        ],
        "runtime_instance_ids": ["runtime-1"],
        "service_runtime_instance_id": "runtime-1",
        "per_stream_runtime_instance_ids": {
            "a": "runtime-1",
            "b": "runtime-1",
            "c": "runtime-1",
        },
        "runtime_identity_consistent": True,
        "missing_runtime_instance_id_streams": [],
        "mismatched_runtime_instance_id_streams": [],
        "snapshot_mode": "quiescent",
        "snapshot_started_at": 100.0,
        "snapshot_finished_at": 101.0,
    }


def gates() -> dict[str, object]:
    return {
        "expected_streams": 3,
        "min_processing_fps": 10.0,
        "max_rss_growth_mb": 64.0,
        "max_gpu_growth_mb": 64.0,
        "max_active_tracks_total": 300,
        "max_model_load_count": 1,
        "require_cycle_reproducibility": True,
        "require_per_stream_reproducibility": True,
        "require_fault_isolation": True,
        "min_isolated_faults": 1,
        "require_shared_runtime_identity": True,
        "require_quiescent_snapshot": True,
    }


def passing_report() -> dict[str, object]:
    return {
        "status": "pass",
        "failures": [],
        "checkpoint_resolution": {
            "profile_id": "test-profile",
            "checkpoint_id": "test-checkpoint",
        },
        "device": "cpu",
        "metrics": passing_metrics(),
    }


class MultiStreamStabilityEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_multistream_stability_module()
        if cls.module is None:
            raise AssertionError("multi-stream stability runner is missing")
        evaluate = getattr(cls.module, "evaluate_multistream_stability", None)
        if evaluate is None:
            raise AssertionError("evaluate_multistream_stability is missing")
        cls.evaluate = staticmethod(evaluate)

    def assert_gate_fails(
        self,
        metrics: dict[str, object],
        signal: str,
    ) -> None:
        result = self.evaluate(metrics, gates())
        self.assertEqual(result["status"], "fail")
        self.assertTrue(
            any(signal in item for item in result["failures"]),
            f"{signal}: {result['failures']}",
        )

    def test_accepts_complete_isolated_shared_model_run(self) -> None:
        result = self.evaluate(passing_metrics(), gates())

        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["failures"], [])

    def test_rejects_frame_loss_duplicate_models_and_resource_growth(self) -> None:
        metrics = passing_metrics()
        metrics.update(
            {
                "frames_processed": 299,
                "capacity_rejections": 1,
                "active_streams": 2,
                "max_active_streams": 2,
                "model_load_count": 2,
                "inference_failures": 1,
                "missing_stream_id_predictions": 1,
                "processing_fps": 5.0,
                "rss_peak_growth_mb": 80.0,
                "gpu_peak_growth_mb": 70.0,
                "max_active_tracks_total": 400,
                "per_stream_processed_frames": {"a": 100, "b": 99, "c": 100},
            }
        )
        metrics["cycle_signatures"] = [
            {"inference_calls": 50, "prediction_status_counts": {"ok": 40}},
            {"inference_calls": 49, "prediction_status_counts": {"ok": 39}},
        ]

        result = self.evaluate(metrics, gates())

        self.assertEqual(result["status"], "fail")
        for signal in (
            "frames_processed",
            "capacity_rejections",
            "active_streams",
            "model_load_count",
            "inference_failures",
            "missing_stream_id_predictions",
            "processing_fps",
            "rss_peak_growth_mb",
            "gpu_peak_growth_mb",
            "max_active_tracks_total",
            "per_stream frame",
            "cycle_reproducibility",
        ):
            self.assertTrue(any(signal in item for item in result["failures"]), signal)

    def test_rejects_non_finite_throughput_and_resource_metrics(self) -> None:
        for key in (
            "processing_fps",
            "rss_peak_growth_mb",
            "gpu_peak_growth_mb",
        ):
            for value in (float("nan"), float("inf"), float("-inf")):
                metrics = passing_metrics()
                metrics[key] = value
                with self.subTest(key=key, value=value):
                    self.assert_gate_fails(metrics, key)

    def test_rejects_non_finite_or_negative_numeric_gates(self) -> None:
        for key in (
            "min_processing_fps",
            "max_rss_growth_mb",
            "max_gpu_growth_mb",
        ):
            for value in (
                float("nan"),
                float("inf"),
                float("-inf"),
                -1.0,
            ):
                invalid_gates = gates()
                invalid_gates[key] = value

                result = self.evaluate(passing_metrics(), invalid_gates)

                with self.subTest(key=key, value=value):
                    self.assertEqual(result["status"], "fail")
                    self.assertTrue(
                        any(f"{key} gate" in item for item in result["failures"]),
                        result["failures"],
                    )

    def test_rejects_worker_pool_smaller_than_expected_stream_count(self) -> None:
        metrics = passing_metrics()
        metrics["worker_threads"] = 1

        self.assert_gate_fails(metrics, "worker_threads")

    def test_per_stream_gate_fails_closed_for_missing_or_changed_evidence(self) -> None:
        mutations = []

        missing_cycle = passing_metrics()
        missing_cycle["per_stream_cycle_signatures"] = list(
            missing_cycle["per_stream_cycle_signatures"]
        )[:1]
        mutations.append(missing_cycle)

        missing_stream = passing_metrics()
        del missing_stream["per_stream_cycle_signatures"][1]["streams"]["c"]
        mutations.append(missing_stream)

        missing_sha = passing_metrics()
        del missing_sha["per_stream_cycle_signatures"][0]["streams"]["a"]["sha256"]
        mutations.append(missing_sha)

        missing_summary = passing_metrics()
        del missing_summary["per_stream_cycle_signatures"][0]["streams"]["a"]["summary"]
        mutations.append(missing_summary)

        changed_sha = passing_metrics()
        changed_sha["per_stream_cycle_signatures"][1]["streams"]["b"][
            "sha256"
        ] = "changed"
        mutations.append(changed_sha)

        missing_cycle_number = passing_metrics()
        del missing_cycle_number["per_stream_cycle_signatures"][1]["cycle"]
        mutations.append(missing_cycle_number)

        for metrics in mutations:
            with self.subTest(metrics=metrics):
                self.assert_gate_fails(metrics, "per_stream_reproducibility")

    def test_fault_accounting_rejects_mismatches_and_unexpected_errors(self) -> None:
        for key, value in (
            ("failed_updates", 2),
            ("fault_injections", 2),
            ("isolated_faults", 0),
            ("fault_recoveries", 0),
            ("unexpected_errors", 1),
        ):
            metrics = passing_metrics()
            metrics[key] = value
            with self.subTest(key=key):
                self.assert_gate_fails(metrics, "fault_isolation")

        metrics = passing_metrics()
        metrics["fault_events"].append(copy.deepcopy(metrics["fault_events"][0]))
        self.assert_gate_fails(metrics, "fault_isolation")

    def test_fault_event_requires_expected_exception_code_and_true_checks(self) -> None:
        required_true = (
            "history_established",
            "target_retry_succeeded",
            "peer_streams_succeeded",
            "peer_reset_counts_unchanged",
            "isolated",
        )
        for key in required_true:
            metrics = passing_metrics()
            metrics["fault_events"][0][key] = False
            with self.subTest(key=key):
                self.assert_gate_fails(metrics, "fault_isolation")

        for key, value in (
            ("mode", "other"),
            ("expected_exception", "OtherError"),
            ("observed_exception", "OtherError"),
            ("error_code", "other"),
            ("stream_id", "missing"),
            ("cycle", -1),
            ("frame_number", 0),
        ):
            metrics = passing_metrics()
            metrics["fault_events"][0][key] = value
            with self.subTest(key=key):
                self.assert_gate_fails(metrics, "fault_isolation")

    def test_shared_runtime_identity_requires_one_exact_runtime_for_all_streams(self) -> None:
        mutations = []

        missing_service = passing_metrics()
        missing_service["service_runtime_instance_id"] = ""
        mutations.append(missing_service)

        missing_stream = passing_metrics()
        del missing_stream["per_stream_runtime_instance_ids"]["c"]
        mutations.append(missing_stream)

        wrong_stream = passing_metrics()
        wrong_stream["per_stream_runtime_instance_ids"]["b"] = "runtime-2"
        mutations.append(wrong_stream)

        two_ids = passing_metrics()
        two_ids["runtime_instance_ids"] = ["runtime-1", "runtime-2"]
        mutations.append(two_ids)

        inconsistent = passing_metrics()
        inconsistent["runtime_identity_consistent"] = False
        mutations.append(inconsistent)

        reported_missing = passing_metrics()
        reported_missing["missing_runtime_instance_id_streams"] = ["c"]
        mutations.append(reported_missing)

        reported_mismatch = passing_metrics()
        reported_mismatch["mismatched_runtime_instance_id_streams"] = ["b"]
        mutations.append(reported_mismatch)

        for metrics in mutations:
            with self.subTest(metrics=metrics):
                self.assert_gate_fails(metrics, "shared_runtime_identity")

    def test_quiescent_snapshot_requires_mode_and_timestamps(self) -> None:
        for key, value in (
            ("snapshot_mode", "live"),
            ("snapshot_started_at", None),
            ("snapshot_finished_at", None),
            ("snapshot_finished_at", 99.0),
        ):
            metrics = passing_metrics()
            metrics[key] = value
            with self.subTest(key=key, value=value):
                self.assert_gate_fails(metrics, "quiescent_snapshot")

    def test_new_gates_fail_closed_when_evidence_is_missing(self) -> None:
        metrics = passing_metrics()
        for key in (
            "fault_injections",
            "isolated_faults",
            "fault_recoveries",
            "unexpected_errors",
            "fault_events",
            "per_stream_cycle_signatures",
            "runtime_instance_ids",
            "service_runtime_instance_id",
            "per_stream_runtime_instance_ids",
            "runtime_identity_consistent",
            "missing_runtime_instance_id_streams",
            "mismatched_runtime_instance_id_streams",
            "snapshot_mode",
            "snapshot_started_at",
            "snapshot_finished_at",
        ):
            metrics.pop(key)

        result = self.evaluate(metrics, gates())

        self.assertEqual(result["status"], "fail")
        for signal in (
            "fault_isolation",
            "per_stream_reproducibility",
            "shared_runtime_identity",
            "quiescent_snapshot",
        ):
            self.assertTrue(any(signal in item for item in result["failures"]), signal)


class StreamCycleSignatureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_multistream_stability_module()
        if cls.module is None:
            raise AssertionError("multi-stream stability runner is missing")

    def build_signature(
        self,
        rows: list[dict[str, object]],
        lifecycle: dict[str, object],
    ) -> dict[str, object]:
        helper = getattr(self.module, "build_stream_cycle_signature", None)
        self.assertIsNotNone(helper, "build_stream_cycle_signature is missing")
        if helper is None:
            return {}
        return helper(rows, lifecycle)

    @staticmethod
    def rows() -> list[dict[str, object]]:
        return [
            {
                "frame_number": 2,
                "track_id": 20,
                "status": "ok",
                "history_last": [10.123441, 11.987641],
                "future": [[12.000041, 13.000041], [14.0, 15.0]],
            },
            {
                "frame_number": 1,
                "track_id": 10,
                "status": "history_too_short",
                "history_last": [1.0, 2.0],
                "future": [],
            },
        ]

    @staticmethod
    def lifecycle() -> dict[str, object]:
        return {
            "normalized_session_id": "source-session",
            "unexpected_session_resets": 0,
            "unexpected_order_resets": 0,
            "unexpected_manual_resets": 0,
            "unexpected_frames_rejected": 0,
            "runtime_instance_id": "ignored-runtime-id",
            "snapshot_finished_at": 123.0,
            "frames_received": 999,
        }

    def test_signature_is_order_independent_and_quantized_to_four_digits(self) -> None:
        original = self.build_signature(self.rows(), self.lifecycle())
        reordered = self.build_signature(list(reversed(self.rows())), self.lifecycle())
        quantized_same_rows = self.rows()
        quantized_same_rows[0]["history_last"][0] = 10.123442
        quantized_same_rows[0]["future"][0][0] = 12.000042
        quantized_same = self.build_signature(quantized_same_rows, self.lifecycle())

        self.assertEqual(original, reordered)
        self.assertEqual(original, quantized_same)
        self.assertEqual(len(original["sha256"]), 64)
        self.assertEqual(original["summary"]["prediction_rows"], 2)
        self.assertEqual(original["summary"]["track_ids"], [10, 20])

    def test_signature_changes_for_trajectory_identity_status_or_lifecycle_changes(self) -> None:
        baseline = self.build_signature(self.rows(), self.lifecycle())["sha256"]
        mutations = []
        for row_key, value in (
            ("track_id", 21),
            ("status", "high_uncertainty"),
            ("history_last", [10.5, 11.987641]),
            ("future", [[12.5, 13.000041], [14.0, 15.0]]),
        ):
            rows = self.rows()
            rows[0][row_key] = value
            mutations.append((rows, self.lifecycle(), row_key))

        for lifecycle_key in (
            "normalized_session_id",
            "unexpected_session_resets",
            "unexpected_order_resets",
            "unexpected_manual_resets",
            "unexpected_frames_rejected",
        ):
            lifecycle = self.lifecycle()
            lifecycle[lifecycle_key] = (
                "wrong-session" if lifecycle_key == "normalized_session_id" else 1
            )
            mutations.append((self.rows(), lifecycle, lifecycle_key))

        for rows, lifecycle, label in mutations:
            with self.subTest(label=label):
                self.assertNotEqual(
                    baseline,
                    self.build_signature(rows, lifecycle)["sha256"],
                )

    def test_signature_ignores_runtime_clock_and_raw_cumulative_counters(self) -> None:
        baseline = self.build_signature(self.rows(), self.lifecycle())
        lifecycle = self.lifecycle()
        lifecycle.update(
            {
                "runtime_instance_id": "another-runtime",
                "snapshot_finished_at": 9999.0,
                "frames_received": 1,
                "cycle_session_id": "generated-suffix-001",
            }
        )

        self.assertEqual(baseline, self.build_signature(self.rows(), lifecycle))


class FaultConfigurationAndLifecycleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_multistream_stability_module()
        if cls.module is None:
            raise AssertionError("multi-stream stability runner is missing")

    def test_fault_configuration_is_validated_fail_closed(self) -> None:
        validate = getattr(self.module, "_validate_fault_injection", None)
        self.assertIsNotNone(validate, "_validate_fault_injection is missing")
        if validate is None:
            return
        streams = {
            "a": [object(), object(), object()],
            "b": [object(), object(), object()],
        }
        valid = {
            "enabled": True,
            "mode": "frame_order",
            "stream_id": "a",
            "cycle": 0,
            "frame_number": 1,
            "expected_exception": "FrameOrderError",
        }

        self.assertEqual(
            validate(valid, streams=streams, cycles=2, required=True),
            valid,
        )
        with self.assertRaises(ValueError):
            validate({}, streams=streams, cycles=2, required=True)
        with self.assertRaises(ValueError):
            validate(
                {**valid, "enabled": False},
                streams=streams,
                cycles=2,
                required=True,
            )
        for key, value in (
            ("mode", "unknown"),
            ("stream_id", "missing"),
            ("cycle", 2),
            ("frame_number", 0),
            ("frame_number", 3),
            ("expected_exception", "OtherError"),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate(
                    {**valid, key: value},
                    streams=streams,
                    cycles=2,
                    required=True,
                )
        with self.assertRaisesRegex(ValueError, "all configured streams"):
            validate(
                valid,
                streams={"a": streams["a"], "b": [object()]},
                cycles=2,
                required=True,
            )

    def test_worker_configuration_requires_one_worker_per_stream(self) -> None:
        validate = getattr(self.module, "_validate_worker_threads", None)
        self.assertIsNotNone(validate, "_validate_worker_threads is missing")
        if validate is None:
            return

        self.assertEqual(validate(3, stream_count=3), 3)
        with self.assertRaisesRegex(ValueError, "worker_threads"):
            validate(1, stream_count=3)
        for value in (True, 3.5, 0):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError,
                "worker_threads",
            ):
                validate(value, stream_count=0)

    def test_fault_recovery_requires_the_expected_frame_order_observation(self) -> None:
        is_expected = getattr(
            self.module,
            "_is_expected_fault_observation",
            None,
        )
        self.assertIsNotNone(
            is_expected,
            "_is_expected_fault_observation is missing",
        )
        if is_expected is None:
            return

        self.assertTrue(
            is_expected(
                "FrameOrderError",
                "frame_order",
                "FrameOrderError",
            )
        )
        for observed_exception, error_code, expected_exception in (
            ("NoException", "", "FrameOrderError"),
            ("OtherError", "frame_order", "FrameOrderError"),
            ("FrameOrderError", "other", "FrameOrderError"),
            ("FrameOrderError", "frame_order", "OtherError"),
            ("", "", ""),
        ):
            with self.subTest(
                observed_exception=observed_exception,
                error_code=error_code,
                expected_exception=expected_exception,
            ):
                self.assertFalse(
                    is_expected(
                        observed_exception,
                        error_code,
                        expected_exception,
                    )
                )

    def test_cycle_lifecycle_only_subtracts_expected_transitions(self) -> None:
        normalize = getattr(self.module, "_normalize_cycle_lifecycle", None)
        self.assertIsNotNone(normalize, "_normalize_cycle_lifecycle is missing")
        if normalize is None:
            return
        baseline = {
            "session_resets": 0,
            "order_resets": 0,
            "manual_resets": 0,
            "frames_rejected": 0,
        }
        current = {
            "current_session_id": "source__multistream_000",
            "session_resets": 0,
            "order_resets": 0,
            "manual_resets": 0,
            "frames_rejected": 1,
        }

        normalized = normalize(
            baseline=baseline,
            current=current,
            source_session_id="source",
            expected_cycle_session_id="source__multistream_000",
            cycle=0,
            expected_fault_rejections=1,
        )

        self.assertEqual(
            normalized,
            {
                "normalized_session_id": "source",
                "unexpected_session_resets": 0,
                "unexpected_order_resets": 0,
                "unexpected_manual_resets": 0,
                "unexpected_frames_rejected": 0,
            },
        )
        polluted = dict(current)
        polluted["current_session_id"] = "wrong-session"
        polluted["order_resets"] = 1
        polluted_result = normalize(
            baseline=baseline,
            current=polluted,
            source_session_id="source",
            expected_cycle_session_id="source__multistream_000",
            cycle=0,
            expected_fault_rejections=1,
        )
        self.assertEqual(polluted_result["normalized_session_id"], "wrong-session")
        self.assertEqual(polluted_result["unexpected_order_resets"], 1)

        second_cycle = normalize(
            baseline=current,
            current={
                **current,
                "current_session_id": "source__multistream_001",
                "session_resets": 1,
            },
            source_session_id="source",
            expected_cycle_session_id="source__multistream_001",
            cycle=1,
            expected_fault_rejections=0,
        )
        self.assertTrue(all(value == 0 for key, value in second_cycle.items() if key != "normalized_session_id"))


class RunnerLifecycleAndOutputTest(unittest.TestCase):
    def test_formal_outputs_are_scoped_to_one_run(self) -> None:
        resolver = getattr(self.module, "resolve_output_paths", None)
        self.assertIsNotNone(resolver)
        root = Path("formal-root")
        output_json, output_md = resolver(
            run_id="release-001",
            output_root=root,
            output_json=None,
            output_md=None,
            default_dir=Path("legacy"),
        )
        expected = (root / "release-001" / "multistream_stability").resolve()
        self.assertEqual(output_json, expected / "multistream_stability_report.json")
        self.assertEqual(output_md, expected / "multistream_stability_report.md")

    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_multistream_stability_module()
        if cls.module is None:
            raise AssertionError("multi-stream stability runner is missing")

    def test_service_is_closed_on_success_and_close_failure_is_propagated(self) -> None:
        unmanaged = getattr(
            self.module,
            "_run_multistream_stability_unmanaged",
            None,
        )
        self.assertIsNotNone(
            unmanaged,
            "_run_multistream_stability_unmanaged is missing",
        )
        if unmanaged is None:
            return

        class FakeService:
            def __init__(self, close_error: Exception | None = None) -> None:
                self.close_calls = 0
                self.close_error = close_error

            def close(self) -> None:
                self.close_calls += 1
                if self.close_error is not None:
                    raise self.close_error

        service = FakeService()

        def succeeds(*args, _service_holder, **kwargs):
            _service_holder["service"] = service
            return {"status": "pass"}

        with mock.patch.object(
            self.module,
            "_run_multistream_stability_unmanaged",
            side_effect=succeeds,
        ):
            result = self.module.run_multistream_stability(Path("unused.yaml"))

        self.assertEqual(result, {"status": "pass"})
        self.assertEqual(service.close_calls, 1)

        close_error = RuntimeError("close failed")
        failing_service = FakeService(close_error)

        def succeeds_but_close_fails(*args, _service_holder, **kwargs):
            _service_holder["service"] = failing_service
            return {"status": "pass"}

        with mock.patch.object(
            self.module,
            "_run_multistream_stability_unmanaged",
            side_effect=succeeds_but_close_fails,
        ), self.assertRaisesRegex(RuntimeError, "close failed"):
            self.module.run_multistream_stability(Path("unused.yaml"))
        self.assertEqual(failing_service.close_calls, 1)

    def test_service_close_preserves_original_workload_exception(self) -> None:
        unmanaged = getattr(
            self.module,
            "_run_multistream_stability_unmanaged",
            None,
        )
        self.assertIsNotNone(
            unmanaged,
            "_run_multistream_stability_unmanaged is missing",
        )
        if unmanaged is None:
            return

        primary_error = RuntimeError("workload failed")
        close_error = ValueError("cleanup failed")

        class FakeService:
            close_calls = 0

            def close(self) -> None:
                self.close_calls += 1
                raise close_error

        service = FakeService()

        def fails(*args, _service_holder, **kwargs):
            _service_holder["service"] = service
            raise primary_error

        with mock.patch.object(
            self.module,
            "_run_multistream_stability_unmanaged",
            side_effect=fails,
        ), self.assertRaises(RuntimeError) as caught:
            self.module.run_multistream_stability(Path("unused.yaml"))

        self.assertIs(caught.exception, primary_error)
        self.assertEqual(service.close_calls, 1)
        self.assertTrue(
            any("cleanup failed" in note for note in primary_error.__notes__)
        )

    def test_report_writer_creates_both_parents_and_rejects_nan(self) -> None:
        write_outputs = getattr(self.module, "_write_report_outputs", None)
        self.assertIsNotNone(write_outputs, "_write_report_outputs is missing")
        if write_outputs is None:
            return

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_json = root / "json" / "nested" / "report.json"
            output_md = root / "markdown" / "nested" / "report.md"

            write_outputs(passing_report(), output_json, output_md)

            self.assertEqual(
                json.loads(output_json.read_text(encoding="utf-8"))["status"],
                "pass",
            )
            self.assertIn(
                "# 多流并发稳定性门禁",
                output_md.read_text(encoding="utf-8"),
            )

            invalid_report = passing_report()
            invalid_report["metrics"]["processing_fps"] = float("nan")
            with self.assertRaises(ValueError):
                write_outputs(
                    invalid_report,
                    root / "invalid" / "report.json",
                    root / "invalid-md" / "report.md",
                )


if __name__ == "__main__":
    unittest.main()
