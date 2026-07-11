from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest


def load_acceptance_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "generate_acceptance_report.py"
    spec = importlib.util.spec_from_file_location("generate_acceptance_report", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load acceptance report script from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AcceptanceReportTest(unittest.TestCase):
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
                json.dumps({"status": "ok", "checks": [{"name": "unit_tests", "status": "ok"}]}),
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
