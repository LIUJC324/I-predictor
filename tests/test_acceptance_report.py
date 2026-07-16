from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any
import unittest


def load_acceptance_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "generate_acceptance_report.py"
    spec = importlib.util.spec_from_file_location("generate_acceptance_report", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load acceptance report script from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def complete_multistream_payload() -> dict[str, Any]:
    stream_ids = ("a", "b", "c")
    runtime_id = "runtime-1"
    signatures = [
        {
            "cycle": cycle,
            "streams": {
                stream_id: {
                    "sha256": hashlib.sha256(stream_id.encode("utf-8")).hexdigest(),
                    "summary": {
                        "track_ids": [1],
                        "prediction_rows": 10,
                    },
                }
                for stream_id in stream_ids
            },
        }
        for cycle in range(2)
    ]
    return {
        "status": "pass",
        "checkpoint_resolution": {
            "checkpoint_id": "public_v2_bytetrack_20260710",
            "fallback_used": False,
        },
        "metrics": {
            "cycles": 2,
            "expected_frames": 300,
            "frames_processed": 300,
            "failed_updates": 1,
            "capacity_rejections": 0,
            "active_streams": 3,
            "max_active_streams": 3,
            "max_active_tracks_total": 12,
            "worker_threads": 3,
            "model_load_count": 1,
            "inference_failures": 0,
            "missing_stream_id_predictions": 0,
            "elapsed_seconds": 12.0,
            "processing_fps": 25.0,
            "rss_peak_growth_mb": 2.0,
            "gpu_peak_growth_mb": 1.0,
            "per_stream_expected_frames": {
                stream_id: 100 for stream_id in stream_ids
            },
            "per_stream_processed_frames": {
                stream_id: 100 for stream_id in stream_ids
            },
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
            "cycle_signatures": [
                {
                    "inference_calls": 20,
                    "prediction_status_counts": {"ok": 10},
                }
                for _ in range(2)
            ],
            "per_stream_cycle_signatures": signatures,
            "runtime_instance_ids": [runtime_id],
            "service_runtime_instance_id": runtime_id,
            "per_stream_runtime_instance_ids": {
                stream_id: runtime_id for stream_id in stream_ids
            },
            "runtime_identity_consistent": True,
            "missing_runtime_instance_id_streams": [],
            "mismatched_runtime_instance_id_streams": [],
            "snapshot_mode": "quiescent",
            "snapshot_started_at": 10.0,
            "snapshot_finished_at": 11.0,
            "service_runtime": {
                "active_operations": 0,
                "failed_updates": 1,
                "snapshot_mode": "quiescent",
                "snapshot_started_at": 10.0,
                "snapshot_finished_at": 11.0,
                "runtime_instance_ids": [runtime_id],
                "service_runtime_instance_id": runtime_id,
                "per_stream_runtime_instance_ids": {
                    stream_id: runtime_id for stream_id in stream_ids
                },
                "runtime_identity_consistent": True,
                "missing_runtime_instance_id_streams": [],
                "mismatched_runtime_instance_id_streams": [],
            },
            "errors": [],
        },
        "gates": {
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
        },
    }


def write_multistream_report(root: Path, payload: object) -> Path:
    path = (
        root
        / "outputs"
        / "diagnostics"
        / "multistream_stability_public_v2_bytetrack"
        / "multistream_stability_report.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class AcceptanceReportTest(unittest.TestCase):
    def test_same_run_acceptance_rejects_mixed_or_missing_evidence(self) -> None:
        from scripts import run_release_evidence as release

        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp) / "runs/release-001"
            records = {}
            for name, logical in release.AUTHORITY_ARTIFACT_PATHS.items():
                path = run_root / logical
                path.parent.mkdir(parents=True, exist_ok=True)
                if name == "selection_decision":
                    payload = {"state": "candidate_selected"}
                elif name in {"pack_comparison", "selection_pack_view", "selection_evaluation"}:
                    payload = {"artifact_kind": name}
                else:
                    payload = {"run_id": "release-001", "status": "pass"}
                raw = release.canonical_json_bytes(payload)
                path.write_bytes(raw)
                records[name] = {
                    "logical_path": logical,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "size_bytes": len(raw),
                }
            (run_root / "evidence_manifest.json").write_bytes(
                release.canonical_json_bytes(
                    {
                        "artifact_kind": "idsafe_release_evidence_manifest",
                        "artifacts": records,
                        "run_id": "release-001",
                        "schema_version": 1,
                        "source": {},
                        "status": "pass",
                    }
                )
            )
            module = load_acceptance_module()
            report = module.build_same_run_acceptance_report(
                run_root, run_id="release-001"
            )
            self.assertEqual(report["status"], "pass")

            health = run_root / release.AUTHORITY_ARTIFACT_PATHS["health"]
            health.write_bytes(
                release.canonical_json_bytes({"run_id": "other-run", "status": "ok"})
            )
            report = module.build_same_run_acceptance_report(
                run_root, run_id="release-001"
            )
            self.assertEqual(report["status"], "needs_attention")
            self.assertTrue(any("health" in item for item in report["failures"]))

    def test_formal_outputs_are_scoped_to_one_run(self) -> None:
        module = load_acceptance_module()
        output_root = Path("formal-root")
        output_json, output_md = module.resolve_output_paths(
            run_id="release-001",
            output_root=output_root,
            output_json=None,
            output_md=None,
        )
        expected = (output_root / "release-001" / "acceptance").resolve()
        self.assertEqual(output_json, expected / "acceptance_report.json")
        self.assertEqual(output_md, expected / "acceptance_report.md")

    def test_health_summary_requires_full_profile_and_all_named_gates(self) -> None:
        module = load_acceptance_module()
        required_names = [
            "py_compile",
            "unit_tests",
            "smoke_test_pipeline",
            "checkpoint_registry",
            "artifact_audit",
            "baseline_comparison",
            "serving_regression",
            "stream_stability",
            "multistream_stability",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "outputs" / "diagnostics" / "health_check.json"
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    {
                        "profile": "core",
                        "status": "ok",
                        "checks": [
                            {"name": name, "status": "ok"}
                            for name in required_names[:3]
                        ],
                    }
                ),
                encoding="utf-8",
            )
            core = module.summarize_health_check(root)
            path.write_text(
                json.dumps(
                    {
                        "profile": "full",
                        "status": "ok",
                        "checks": [
                            {"name": name, "status": "ok"}
                            for name in required_names
                        ],
                    }
                ),
                encoding="utf-8",
            )
            full = module.summarize_health_check(root)

        self.assertEqual(core["status"], "fail")
        self.assertIn("multistream_stability", core["missing_checks"])
        self.assertEqual(full["status"], "pass")
        self.assertEqual(full["missing_checks"], [])

    def test_build_report_includes_multistream_stability_gate(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            report = module.build_acceptance_report(Path(tmp))

        self.assertIn("multistream_stability", report["checks"])

    def test_multistream_summary_requires_complete_frames_and_one_model(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_multistream_report(root, complete_multistream_payload())
            shared = module.summarize_multistream_stability(root)
            payload = complete_multistream_payload()
            payload["metrics"]["model_load_count"] = 2
            path.write_text(json.dumps(payload), encoding="utf-8")
            duplicated = module.summarize_multistream_stability(root)
            payload = complete_multistream_payload()
            payload["metrics"]["frames_processed"] = 299
            path.write_text(json.dumps(payload), encoding="utf-8")
            incomplete = module.summarize_multistream_stability(root)

        self.assertEqual(shared["status"], "pass")
        self.assertEqual(shared["model_load_count"], 1)
        self.assertEqual(duplicated["status"], "fail")
        self.assertEqual(incomplete["status"], "fail")

    def test_multistream_summary_requires_new_evidence_classes(self) -> None:
        module = load_acceptance_module()

        def replace_stream_hashes(payload: dict[str, Any], sha256: str) -> None:
            for cycle in payload["metrics"]["per_stream_cycle_signatures"]:
                cycle["streams"]["a"]["sha256"] = sha256

        def invalidate_unused_gpu_gate(payload: dict[str, Any]) -> None:
            payload["metrics"]["gpu_peak_growth_mb"] = None
            payload["gates"]["max_gpu_growth_mb"] = "unbounded"

        def duplicate_accounted_fault(payload: dict[str, Any]) -> None:
            metrics = payload["metrics"]
            metrics["failed_updates"] = 2
            metrics["fault_injections"] = 2
            metrics["isolated_faults"] = 2
            metrics["fault_recoveries"] = 2
            metrics["service_runtime"]["failed_updates"] = 2
            second_event = dict(metrics["fault_events"][0])
            second_event["cycle"] = 1
            metrics["fault_events"].append(second_event)

        mutations = {
            "missing signatures": lambda payload: payload["metrics"].pop(
                "per_stream_cycle_signatures"
            ),
            "changed cycle hash": lambda payload: payload["metrics"][
                "per_stream_cycle_signatures"
            ][1]["streams"]["a"].update({"sha256": "different"}),
            "malformed signature hash": lambda payload: replace_stream_hashes(
                payload, "not-a-sha256"
            ),
            "missing stream cycle signature": lambda payload: payload["metrics"][
                "per_stream_cycle_signatures"
            ][1]["streams"].pop("c"),
            "missing isolation": lambda payload: payload["metrics"].update(
                {"isolated_faults": 0}
            ),
            "wrong fault semantics": lambda payload: payload["metrics"][
                "fault_events"
            ][0].update({"error_code": "processing_error"}),
            "unaccounted failed update": lambda payload: payload["metrics"].update(
                {"failed_updates": 2}
            ),
            "runtime failed update mismatch": lambda payload: payload["metrics"][
                "service_runtime"
            ].update({"failed_updates": 0}),
            "duplicate runtime": lambda payload: payload["metrics"].update(
                {"runtime_instance_ids": ["runtime-1", "runtime-2"]}
            ),
            "service runtime mismatch": lambda payload: payload["metrics"].update(
                {"service_runtime_instance_id": "runtime-2"}
            ),
            "snapshot runtime mismatch": lambda payload: payload["metrics"][
                "service_runtime"
            ].update({"service_runtime_instance_id": "runtime-2"}),
            "snapshot runtime set mismatch": lambda payload: payload["metrics"][
                "service_runtime"
            ].update({"runtime_instance_ids": ["runtime-2"]}),
            "snapshot stream runtime mismatch": lambda payload: payload["metrics"][
                "service_runtime"
            ]["per_stream_runtime_instance_ids"].update({"c": "runtime-2"}),
            "snapshot runtime consistency false": lambda payload: payload["metrics"][
                "service_runtime"
            ].update({"runtime_identity_consistent": False}),
            "missing stream runtime": lambda payload: payload["metrics"][
                "per_stream_runtime_instance_ids"
            ].pop("c"),
            "live snapshot": lambda payload: payload["metrics"].update(
                {"snapshot_mode": "live"}
            ),
            "reversed snapshot timestamps": lambda payload: payload["metrics"].update(
                {"snapshot_started_at": 12.0, "snapshot_finished_at": 11.0}
            ),
            "snapshot timestamp mismatch": lambda payload: payload["metrics"][
                "service_runtime"
            ].update({"snapshot_finished_at": 11.5}),
            "nonfinite snapshot timestamp": lambda payload: payload["metrics"][
                "service_runtime"
            ].update({"snapshot_finished_at": float("inf")}),
            "nonfinite snapshot start": lambda payload: payload["metrics"][
                "service_runtime"
            ].update({"snapshot_started_at": float("nan")}),
            "active operation": lambda payload: payload["metrics"][
                "service_runtime"
            ].update({"active_operations": 1}),
            "insufficient worker threads": lambda payload: payload["metrics"].update(
                {"worker_threads": 1}
            ),
            "max active stream mismatch": lambda payload: payload["metrics"].update(
                {"max_active_streams": 2}
            ),
            "max active tracks exceeded": lambda payload: payload["metrics"].update(
                {"max_active_tracks_total": 301}
            ),
            "aggregate cycle mismatch": lambda payload: payload["metrics"].update(
                {
                    "cycle_signatures": [
                        {
                            "inference_calls": 20,
                            "prediction_status_counts": {"ok": 10},
                        },
                        {
                            "inference_calls": 19,
                            "prediction_status_counts": {"ok": 10},
                        },
                    ]
                }
            ),
            "disabled aggregate cycle gate": lambda payload: payload["gates"].update(
                {"require_cycle_reproducibility": False}
            ),
            "duplicate accounted fault": duplicate_accounted_fault,
            "per-stream frame mismatch": lambda payload: payload["metrics"][
                "per_stream_processed_frames"
            ].update({"c": 99}),
            "resource gate exceeded": lambda payload: payload["metrics"].update(
                {"rss_peak_growth_mb": 65.0}
            ),
            "checkpoint mismatch": lambda payload: payload[
                "checkpoint_resolution"
            ].update({"checkpoint_id": "candidate"}),
            "checkpoint fallback": lambda payload: payload[
                "checkpoint_resolution"
            ].update({"fallback_used": True}),
            "disabled formal gate": lambda payload: payload["gates"].update(
                {"require_fault_isolation": False}
            ),
            "malformed nullable gpu gate": invalidate_unused_gpu_gate,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_multistream_report(root, complete_multistream_payload())
            complete = module.summarize_multistream_stability(root)
            results = {}
            for name, mutate in mutations.items():
                payload = complete_multistream_payload()
                mutate(payload)
                path.write_text(json.dumps(payload), encoding="utf-8")
                results[name] = module.summarize_multistream_stability(root)

        self.assertEqual(complete["status"], "pass")
        self.assertEqual(complete["signature_streams"], ["a", "b", "c"])
        self.assertEqual(complete["runtime_instance_count"], 1)
        self.assertEqual(complete["isolated_faults"], 1)
        self.assertEqual(complete["snapshot_mode"], "quiescent")
        self.assertEqual(complete["worker_threads"], 3)
        for name, result in results.items():
            with self.subTest(name=name):
                self.assertEqual(result["status"], "fail")

    def test_multistream_summary_fails_closed_on_malformed_json_types(self) -> None:
        module = load_acceptance_module()
        malformed_payloads = []
        for key, value in (
            ("expected_frames", "three hundred"),
            ("worker_threads", "three"),
            ("elapsed_seconds", float("nan")),
            ("elapsed_seconds", float("inf")),
            ("fault_events", {"isolated": True}),
            ("runtime_instance_ids", {"runtime-1": True}),
            ("snapshot_started_at", {"seconds": 10}),
            ("per_stream_cycle_signatures", "same"),
            ("processing_fps", float("nan")),
            ("rss_peak_growth_mb", float("inf")),
            ("gpu_peak_growth_mb", float("-inf")),
            ("snapshot_started_at", float("nan")),
            ("snapshot_finished_at", float("inf")),
        ):
            payload = complete_multistream_payload()
            payload["metrics"][key] = value
            malformed_payloads.append(payload)
        payload = complete_multistream_payload()
        payload["gates"] = ["expected_streams"]
        malformed_payloads.append(payload)
        malformed_payloads.extend((["not", "an", "object"], {"metrics": "bad"}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = []
            for payload in malformed_payloads:
                write_multistream_report(root, payload)
                results.append(module.summarize_multistream_stability(root))

        self.assertTrue(results)
        self.assertTrue(all(result["status"] == "fail" for result in results))

    def test_build_report_includes_checkpoint_registry_gate(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            report = module.build_acceptance_report(Path(tmp))

        self.assertIn("checkpoint_registry", report["checks"])

    def test_checkpoint_registry_summary_requires_expected_primary_profiles(self) -> None:
        module = load_acceptance_module()
        summarize = getattr(module, "summarize_checkpoint_registry", None)
        self.assertIsNotNone(summarize)
        if summarize is None:
            return
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "outputs" / "diagnostics" / "checkpoint_registry_audit.json"
            output.parent.mkdir(parents=True)
            payload = {
                "status": "pass",
                "profiles": [
                    {
                        "profile_id": "stable_general_pixel",
                        "status": "pass",
                        "checkpoint_id": "target_domain_v1_20260624",
                        "fallback_used": False,
                    },
                    {
                        "profile_id": "bytetrack_public_v2",
                        "status": "pass",
                        "checkpoint_id": "public_v2_bytetrack_20260710",
                        "fallback_used": False,
                    },
                    {
                        "profile_id": "kitti_offline",
                        "status": "pass",
                        "checkpoint_id": "kitti_v2_20260420",
                        "fallback_used": False,
                    },
                ],
            }
            output.write_text(json.dumps(payload), encoding="utf-8")
            primary = summarize(root)
            payload["profiles"][1]["checkpoint_id"] = "target_domain_v1_20260624"
            payload["profiles"][1]["fallback_used"] = True
            output.write_text(json.dumps(payload), encoding="utf-8")
            fallback = summarize(root)

        self.assertEqual(primary["status"], "pass")
        self.assertFalse(primary["fallback_used"])
        self.assertEqual(fallback["status"], "fail")
        self.assertTrue(fallback["fallback_used"])

    def test_bytetrack_data_version_requires_integrity_and_multiclass_split(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack_root = root / "datasets" / "motion_samples" / "public_video_v2_bytetrack"
            (pack_root / "splits").mkdir(parents=True)
            source_config = root / "configs" / "public_video_v2.yaml"
            source_frames = root / "datasets" / "motion_samples" / "public_video_v2" / "clips" / "clip" / "frames.jsonl"
            target_frames = pack_root / "clips" / "clip" / "frames.jsonl"
            source_config.parent.mkdir(parents=True)
            source_frames.parent.mkdir(parents=True)
            target_frames.parent.mkdir(parents=True)
            source_config.write_text("pack: {name: public_video_v2}\n", encoding="utf-8")
            source_frames.write_text('{"frame_index": 0}\n', encoding="utf-8")
            target_frames.write_bytes(source_frames.read_bytes())
            config_hash = hashlib.sha256(source_config.read_bytes()).hexdigest()
            frames_hash = hashlib.sha256(source_frames.read_bytes()).hexdigest()
            (pack_root / "manifest.json").write_text(
                json.dumps(
                    {
                        "pack": {
                            "tracker_type": "byte_track",
                            "source_root": str(root / "datasets" / "motion_samples" / "public_video_v2"),
                            "output_root": str(pack_root),
                        },
                        "source_pack": {
                            "config": str(source_config),
                            "config_sha256": config_hash,
                        },
                        "merged_sample_count": 150,
                        "clips": [
                            {
                                "status": "derived_from_frames",
                                "source_frames": str(source_frames),
                                "frames": str(target_frames),
                                "frames_sha256": frames_hash,
                                "num_samples": 150,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (pack_root / "splits" / "motion_samples_split_manifest.json").write_text(
                json.dumps(
                    {
                        "counts": {"train": 100, "val": 20, "test": 30},
                        "summary": {
                            "val": {"class_counts": {"car": 10, "person": 10}},
                            "test": {"class_counts": {"car": 15, "person": 15}},
                        },
                    }
                ),
                encoding="utf-8",
            )

            summary = module.summarize_bytetrack_data_version(root)

        self.assertEqual(summary["status"], "pass")
        self.assertEqual(summary["merged_sample_count"], 150)
        self.assertTrue(summary["integrity_ok"])

    def test_bytetrack_data_version_fails_when_derived_frames_are_tampered(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack_root = root / "datasets" / "motion_samples" / "public_video_v2_bytetrack"
            source_root = root / "datasets" / "motion_samples" / "public_video_v2"
            source_config = root / "configs" / "public_video_v2.yaml"
            source_frames = source_root / "clips" / "clip" / "frames.jsonl"
            target_frames = pack_root / "clips" / "clip" / "frames.jsonl"
            (pack_root / "splits").mkdir(parents=True)
            source_config.parent.mkdir(parents=True)
            source_frames.parent.mkdir(parents=True)
            target_frames.parent.mkdir(parents=True)
            source_config.write_text("pack: {name: public_video_v2}\n", encoding="utf-8")
            source_frames.write_text('{"frame_index": 0}\n', encoding="utf-8")
            target_frames.write_text('{"frame_index": 999}\n', encoding="utf-8")
            frames_hash = hashlib.sha256(source_frames.read_bytes()).hexdigest()
            (pack_root / "manifest.json").write_text(
                json.dumps(
                    {
                        "pack": {
                            "tracker_type": "byte_track",
                            "source_root": str(source_root),
                            "output_root": str(pack_root),
                        },
                        "source_pack": {
                            "config": str(source_config),
                            "config_sha256": hashlib.sha256(source_config.read_bytes()).hexdigest(),
                        },
                        "merged_sample_count": 3,
                        "clips": [
                            {
                                "status": "derived_from_frames",
                                "source_frames": str(source_frames),
                                "frames": str(target_frames),
                                "frames_sha256": frames_hash,
                                "num_samples": 3,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (pack_root / "splits" / "motion_samples_split_manifest.json").write_text(
                json.dumps(
                    {
                        "counts": {"train": 1, "val": 1, "test": 1},
                        "summary": {
                            "val": {"class_counts": {"car": 1, "person": 1}},
                            "test": {"class_counts": {"car": 1, "person": 1}},
                        },
                    }
                ),
                encoding="utf-8",
            )

            summary = module.summarize_bytetrack_data_version(root)

        self.assertEqual(summary["status"], "fail")
        self.assertFalse(summary["integrity_ok"])

    def test_bytetrack_checkpoint_requires_test_improvement_and_cv_gain(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            diagnostics = root / "outputs" / "diagnostics"
            checkpoint = root / "outputs" / "train_runs" / "run_20260710_201437" / "best.pt"
            diagnostics.mkdir(parents=True)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text("stub")
            (diagnostics / "public_video_v2_bytetrack_baseline_comparison.json").write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "label": "public_v2_bytetrack_finetune",
                                "status": "ok",
                                "metrics": {"fde": 20.0, "cv_fde": 60.0},
                                "delta_vs_cv": {"fde_improvement_pct": 66.67},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for name, fde in [
                ("public_video_v2_bytetrack_pretrain_test.json", 14.0),
                ("public_video_v2_bytetrack_posttrain_test.json", 12.0),
            ]:
                (diagnostics / name).write_text(
                    json.dumps({"groups": {"all": {"fde": fde}}}),
                    encoding="utf-8",
                )

            summary = module.summarize_bytetrack_checkpoint(root)

        self.assertEqual(summary["status"], "pass")
        self.assertEqual(summary["test_fde_improvement"], 2.0)

    def test_serving_regression_summary_requires_all_scenarios_to_pass(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = (
                root
                / "outputs"
                / "diagnostics"
                / "serving_regression_public_v2_bytetrack"
                / "serving_regression_report.json"
            )
            report.parent.mkdir(parents=True)
            report.write_text(
                json.dumps(
                    {
                        "status": "pass",
                        "scenarios": [
                            {"id": "crowded", "status": "pass", "processing_fps": 30.0},
                            {"id": "low_light", "status": "pass", "processing_fps": 25.0},
                            {"id": "day", "status": "pass", "processing_fps": 20.0},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            summary = module.summarize_serving_regression(root)

        self.assertEqual(summary["status"], "pass")
        self.assertEqual(summary["num_scenarios"], 3)
        self.assertEqual(summary["min_processing_fps"], 20.0)

    def test_stream_stability_summary_requires_bounded_growth_and_complete_processing(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = (
                root
                / "outputs"
                / "diagnostics"
                / "stream_stability_public_v2_bytetrack"
                / "stream_stability_report.json"
            )
            report.parent.mkdir(parents=True)
            report.write_text(
                json.dumps(
                    {
                        "status": "pass",
                        "metrics": {
                            "expected_frames": 2250,
                            "frames_processed": 2250,
                            "frames_rejected": 0,
                            "processing_failures": 0,
                            "session_resets": 4,
                            "expected_session_resets": 4,
                            "processing_fps": 100.0,
                            "rss_peak_growth_mb": 1.0,
                            "gpu_peak_growth_mb": 0.5,
                            "max_active_tracks": 10,
                        },
                        "gates": {
                            "min_processing_fps": 10.0,
                            "max_rss_growth_mb": 64.0,
                            "max_gpu_growth_mb": 64.0,
                            "max_active_tracks": 100,
                        },
                    }
                ),
                encoding="utf-8",
            )

            summary = module.summarize_stream_stability(root)

        self.assertEqual(summary["status"], "pass")
        self.assertEqual(summary["frames_processed"], 2250)
        self.assertEqual(summary["rss_peak_growth_mb"], 1.0)

    def test_tracker_tuning_accepts_a_nonbaseline_candidate_that_passed_fixed_rule(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_dir = root / "outputs" / "diagnostics" / "tracker_lifecycle_tuning"
            report_dir.mkdir(parents=True)
            (report_dir / "tracker_lifecycle_tuning.json").write_text(
                json.dumps(
                    {
                        "recommendation": {
                            "selected_label": "byte_track_default",
                            "should_update_config": True,
                            "evaluations": [
                                {"label": "simple_iou_baseline", "passed": False},
                                {"label": "byte_track_default", "passed": True},
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )

            summary = module.summarize_tracker_tuning(root)

        self.assertEqual(summary["status"], "pass")
        self.assertTrue(summary["selected_candidate_passed"])

    def test_build_report_summarizes_core_evidence_and_warnings(self) -> None:
        module = load_acceptance_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outputs" / "diagnostics").mkdir(parents=True)
            (root / "outputs" / "diagnostics" / "tracker_lifecycle_tuning").mkdir(parents=True)
            (root / "datasets" / "motion_samples" / "public_video_v2" / "splits").mkdir(parents=True)
            bytetrack_pack = root / "datasets" / "motion_samples" / "public_video_v2_bytetrack"
            (bytetrack_pack / "splits").mkdir(parents=True)
            (root / "outputs" / "train_runs" / "run_20260624_010107").mkdir(parents=True)
            (root / "outputs" / "train_runs" / "run_20260710_201437").mkdir(parents=True)
            (root / "docs").mkdir(parents=True)
            (root / "outputs" / "train_runs" / "run_20260624_010107" / "best.pt").write_text("stub")
            (root / "outputs" / "train_runs" / "run_20260710_201437" / "best.pt").write_text("stub")
            for rel in ["README.md", "AGENTS.md", "docs/STATUS.md", "docs/TESTING.md", "docs/PLANNING.md"]:
                (root / rel).write_text("stub", encoding="utf-8")

            (root / "outputs" / "diagnostics" / "health_check.json").write_text(
                json.dumps(
                    {
                        "profile": "full",
                        "status": "ok",
                        "checks": [
                            {"name": name, "status": "ok"}
                            for name in (
                                "py_compile",
                                "unit_tests",
                                "smoke_test_pipeline",
                                "checkpoint_registry",
                                "artifact_audit",
                                "baseline_comparison",
                                "serving_regression",
                                "stream_stability",
                                "multistream_stability",
                            )
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "checkpoint_registry_audit.json").write_text(
                json.dumps(
                    {
                        "status": "pass",
                        "profiles": [
                            {
                                "profile_id": "stable_general_pixel",
                                "status": "pass",
                                "checkpoint_id": "target_domain_v1_20260624",
                                "fallback_used": False,
                            },
                            {
                                "profile_id": "bytetrack_public_v2",
                                "status": "pass",
                                "checkpoint_id": "public_v2_bytetrack_20260710",
                                "fallback_used": False,
                            },
                            {
                                "profile_id": "kitti_offline",
                                "status": "pass",
                                "checkpoint_id": "kitti_v2_20260420",
                                "fallback_used": False,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "baseline_comparison.json").write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "label": "target_domain_finetune",
                                "status": "ok",
                                "metrics": {"fde": 12.0, "cv_fde": 30.0},
                                "delta_vs_cv": {"fde_improvement_pct": 60.0},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "datasets" / "motion_samples" / "public_video_v2" / "splits" / "motion_samples_split_manifest.json").write_text(
                json.dumps(
                    {
                        "counts": {"train": 100, "val": 20, "test": 30},
                        "summary": {
                            "val": {"class_counts": {"car": 10, "person": 10}, "num_sessions": 2},
                            "test": {"class_counts": {"car": 15, "person": 15}, "num_sessions": 2},
                        },
                    }
                ),
                encoding="utf-8",
            )
            source_config = root / "configs" / "public_video_v2.yaml"
            source_frames = (
                root
                / "datasets"
                / "motion_samples"
                / "public_video_v2"
                / "clips"
                / "clip"
                / "frames.jsonl"
            )
            target_frames = bytetrack_pack / "clips" / "clip" / "frames.jsonl"
            source_config.parent.mkdir(parents=True)
            source_frames.parent.mkdir(parents=True)
            target_frames.parent.mkdir(parents=True)
            source_config.write_text("pack: {name: public_video_v2}\n", encoding="utf-8")
            source_frames.write_text('{"frame_index": 0}\n', encoding="utf-8")
            target_frames.write_bytes(source_frames.read_bytes())
            config_hash = hashlib.sha256(source_config.read_bytes()).hexdigest()
            frames_hash = hashlib.sha256(source_frames.read_bytes()).hexdigest()
            (bytetrack_pack / "manifest.json").write_text(
                json.dumps(
                    {
                        "pack": {
                            "tracker_type": "byte_track",
                            "source_root": str(root / "datasets" / "motion_samples" / "public_video_v2"),
                            "output_root": str(bytetrack_pack),
                        },
                        "source_pack": {
                            "config": str(source_config),
                            "config_sha256": config_hash,
                        },
                        "merged_sample_count": 150,
                        "clips": [
                            {
                                "status": "derived_from_frames",
                                "source_frames": str(source_frames),
                                "frames": str(target_frames),
                                "frames_sha256": frames_hash,
                                "num_samples": 150,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (bytetrack_pack / "splits" / "motion_samples_split_manifest.json").write_text(
                json.dumps(
                    {
                        "counts": {"train": 100, "val": 20, "test": 30},
                        "summary": {
                            "val": {"class_counts": {"car": 10, "person": 10}},
                            "test": {"class_counts": {"car": 15, "person": 15}},
                        },
                    }
                ),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "public_video_v2_bytetrack_baseline_comparison.json").write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "label": "public_v2_bytetrack_finetune",
                                "status": "ok",
                                "metrics": {"fde": 20.0, "cv_fde": 60.0},
                                "delta_vs_cv": {"fde_improvement_pct": 66.67},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for name, fde in [
                ("public_video_v2_bytetrack_pretrain_test.json", 14.0),
                ("public_video_v2_bytetrack_posttrain_test.json", 12.0),
            ]:
                (root / "outputs" / "diagnostics" / name).write_text(
                    json.dumps({"groups": {"all": {"fde": fde}}}),
                    encoding="utf-8",
                )
            serving_report = (
                root
                / "outputs"
                / "diagnostics"
                / "serving_regression_public_v2_bytetrack"
                / "serving_regression_report.json"
            )
            serving_report.parent.mkdir(parents=True)
            serving_report.write_text(
                json.dumps(
                    {
                        "status": "pass",
                        "scenarios": [
                            {"id": "crowded", "status": "pass", "processing_fps": 30.0},
                            {"id": "low_light", "status": "pass", "processing_fps": 25.0},
                            {"id": "day", "status": "pass", "processing_fps": 20.0},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            stability_report = (
                root
                / "outputs"
                / "diagnostics"
                / "stream_stability_public_v2_bytetrack"
                / "stream_stability_report.json"
            )
            stability_report.parent.mkdir(parents=True)
            stability_report.write_text(
                json.dumps(
                    {
                        "status": "pass",
                        "metrics": {
                            "expected_frames": 2250,
                            "frames_processed": 2250,
                            "frames_rejected": 0,
                            "processing_failures": 0,
                            "session_resets": 4,
                            "expected_session_resets": 4,
                            "processing_fps": 100.0,
                            "rss_peak_growth_mb": 1.0,
                            "gpu_peak_growth_mb": 0.5,
                            "max_active_tracks": 10,
                        },
                        "gates": {
                            "min_processing_fps": 10.0,
                            "max_rss_growth_mb": 64.0,
                            "max_gpu_growth_mb": 64.0,
                            "max_active_tracks": 100,
                        },
                    }
                ),
                encoding="utf-8",
            )
            multistream_report = (
                root
                / "outputs"
                / "diagnostics"
                / "multistream_stability_public_v2_bytetrack"
                / "multistream_stability_report.json"
            )
            multistream_report.parent.mkdir(parents=True)
            multistream_report.write_text(
                json.dumps(complete_multistream_payload()),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "tracker_lifecycle_tuning" / "tracker_lifecycle_tuning.json").write_text(
                json.dumps(
                    {
                        "recommendation": {
                            "selected_label": "simple_iou_baseline",
                            "should_update_config": False,
                        }
                    }
                ),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "manual_review_cases.json").write_text(
                json.dumps({"summary": {"num_cases": 12, "status_counts": {"ok": 8, "history_too_short": 4}}}),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "manual_review_summary.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "num_cases": 12,
                        "reviewed_cases": 10,
                        "reviewed_ratio": 0.8333,
                        "critical_error_count": 2,
                        "invalid_label_count": 0,
                    }
                ),
                encoding="utf-8",
            )
            (root / "outputs" / "diagnostics" / "manual_review_sheet.html").write_text(
                "<!doctype html><title>人工核验可视化清单</title>",
                encoding="utf-8",
            )

            report = module.build_acceptance_report(root)

        self.assertEqual(report["status"], "ready_with_warnings")
        self.assertEqual(report["checks"]["health_check"]["status"], "pass")
        self.assertGreater(report["checks"]["baseline_comparison"]["fde_improvement_pct"], 0)
        self.assertEqual(report["checks"]["public_video_v2_split"]["status"], "pass")
        self.assertEqual(report["checks"]["tracker_tuning"]["selected_label"], "simple_iou_baseline")
        self.assertEqual(report["checks"]["bytetrack_data_version"]["status"], "pass")
        self.assertEqual(report["checks"]["bytetrack_checkpoint"]["status"], "pass")
        self.assertEqual(report["checks"]["serving_regression"]["status"], "pass")
        self.assertEqual(report["checks"]["stream_stability"]["status"], "pass")
        self.assertEqual(report["checks"]["multistream_stability"]["status"], "pass")
        self.assertEqual(report["checks"]["manual_review_packet"]["status"], "pass")
        self.assertEqual(report["checks"]["manual_review_packet"]["num_cases"], 12)
        self.assertEqual(report["checks"]["manual_review_results"]["status"], "pass")
        self.assertEqual(report["checks"]["manual_review_results"]["reviewed_cases"], 10)
        self.assertEqual(report["checks"]["manual_review_results"]["invalid_label_count"], 0)
        self.assertEqual(report["checks"]["manual_review_sheet"]["status"], "pass")
        self.assertTrue(any("公开视频伪标签" in item for item in report["risks"]))

    def test_markdown_contains_acceptance_sections(self) -> None:
        module = load_acceptance_module()
        markdown = module.render_markdown(
            {
                "status": "ready_with_warnings",
                "checks": {
                    "health_check": {"status": "pass", "source": "health_check.json"},
                    "baseline_comparison": {"status": "pass", "fde_improvement_pct": 60.0},
                },
                "risks": ["公开视频伪标签不是人工真值。"],
                "next_actions": ["补充人工标注测试集。"],
            }
        )

        self.assertIn("# 项目验收就绪报告", markdown)
        self.assertIn("## 检查项", markdown)
        self.assertIn("## 风险", markdown)
        self.assertIn("## 下一步", markdown)


if __name__ == "__main__":
    unittest.main()
