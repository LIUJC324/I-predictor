from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    PROJECT_ROOT
    / "outputs/idsafe_pretraining/runs/idsafe_pretrain_20260716T145510Z/pack_comparison"
)


def _canonical(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _metric(count: int, fde: float) -> dict[str, object]:
    return {
        "sample_count": count,
        "ade": fde / 2,
        "fde": fde,
        "velocity_l1": 1.0,
        "point_rmse": 1.0,
    }


def _model(fde: float, slice_fde: float, retained_fde: float) -> dict[str, object]:
    return {
        "class_slices": {"car": _metric(40, slice_fde), "person": _metric(40, slice_fde)},
        "matched_retention": {
            "kept_metrics": _metric(80, retained_fde),
            "kept_sample_count": 80,
            "retention_rate": 0.8,
            "self_calibrated_threshold": 1.0,
            "target": 0.8,
            "tolerance": 0.01,
            "within_tolerance": True,
        },
        "overall": _metric(100, fde),
        "scene_slices": {
            name: _metric(40, slice_fde)
            for name in ("night", "low_light", "crowded", "mixed_traffic")
        },
        "status": "ok",
    }


def _evaluation(view_sha: str) -> dict[str, object]:
    source_comparison_sha = json.loads(
        (SOURCE / "selection_pack_view.json").read_bytes()
    )["full_comparison"]["sha256"]
    return {
        "artifact_kind": "idsafe_selection_evaluation",
        "candidate_lineage": {
            "candidate_bundle_sha256": "a" * 64,
            "checkpoint_sha256": "b" * 64,
            "input_provenance_sha256": "c" * 64,
        },
        "config_sha256": "d" * 64,
        "data_manifest_sha256": "e" * 64,
        "effective_config_sha256": "f" * 64,
        "models": {
            "public_v2_bytetrack_20260710": _model(10.0, 10.0, 10.0),
            "candidate_id": _model(10.1, 10.5, 10.1),
            "constant_velocity": _model(20.0, 20.0, 20.0),
        },
        "schema_version": 1,
        "selection_pack_view_sha256": view_sha,
        "slice_membership": {
            "slice_membership_sha256": "1" * 64,
            "overlap_matrix": {},
            "duplicate_groups": [],
            "overlap_disclosure": [],
        },
        "source_pack_comparison_sha256": source_comparison_sha,
        "split_manifest_sha256": "3" * 64,
        "test_policy": {"phase": "selection", "rows_decoded": False, "usage": "val"},
    }


class SelectIdsafeCheckpointTests(unittest.TestCase):
    def test_formal_selector_requires_frozen_config_and_same_run_inputs(self) -> None:
        from scripts.select_idsafe_checkpoint import execute_selection

        config_path = PROJECT_ROOT / "configs/idsafe_checkpoint_selection.yaml"
        lock_path = PROJECT_ROOT / "configs/idsafe_candidate_config_lock.yaml"
        config = __import__("yaml").safe_load(config_path.read_text(encoding="utf-8"))
        candidate_id = config["candidate_binding"]["checkpoint_id"]
        view_raw = (SOURCE / "selection_pack_view.json").read_bytes()
        evidence = _evaluation(hashlib.sha256(view_raw).hexdigest())
        evidence["candidate_lineage"] = {
            "candidate_bundle_sha256": config["candidate_binding"]["candidate_bundle_sha256"],
            "checkpoint_sha256": config["candidate_binding"]["checkpoint_sha256"],
            "input_provenance_sha256": config["candidate_binding"]["input_provenance_sha256"],
        }
        evidence["models"][candidate_id] = evidence["models"].pop("candidate_id")
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            run_root = output_root / "run_a"
            pack = run_root / "pack_comparison"
            evaluation_dir = run_root / "idsafe_evaluation"
            pack.mkdir(parents=True)
            evaluation_dir.mkdir()
            view = pack / "selection_pack_view.json"
            control = pack / "control_record.json"
            evaluation_path = evaluation_dir / "selection_evaluation_manifest.json"
            view.write_bytes(view_raw)
            control.write_bytes((SOURCE / "control_record.json").read_bytes())
            evaluation_path.write_bytes(_canonical(evidence))
            output = execute_selection(
                config_path=config_path,
                config_lock_path=lock_path,
                evaluation_path=evaluation_path,
                selection_pack_view=view,
                comparison_control_record=control,
                output_root=output_root,
                run_id="run_a",
            )
            decision = json.loads(output.read_bytes())
            envelope = json.loads((output.parent / "run_envelope.json").read_bytes())
            self.assertEqual(decision["state"], "candidate_selected")
            self.assertEqual(envelope["run_id"], "run_a")
            self.assertEqual(envelope["decision_sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                execute_selection(
                    config_path=config_path,
                    config_lock_path=lock_path,
                    evaluation_path=evaluation_path,
                    selection_pack_view=view,
                    comparison_control_record=control,
                    output_root=output_root,
                    run_id="run_a",
                )

            tampered = output_root / "tampered.yaml"
            tampered.write_bytes(config_path.read_bytes() + b"# tampered\n")
            with self.assertRaisesRegex(ValueError, "config lock|frozen"):
                execute_selection(
                    config_path=tampered,
                    config_lock_path=lock_path,
                    evaluation_path=evaluation_path,
                    selection_pack_view=view,
                    comparison_control_record=control,
                    output_root=output_root,
                    run_id="run_b",
                )

    def _inputs(self) -> tuple[dict[str, object], dict[str, object], bytes, dict[str, object]]:
        from scripts.select_idsafe_checkpoint import load_config

        config = load_config(PROJECT_ROOT / "configs/idsafe_checkpoint_selection.yaml")
        config["candidate_binding"] = {
            "candidate_bundle_sha256": "a" * 64,
            "checkpoint_id": "candidate_id",
            "checkpoint_sha256": "b" * 64,
            "input_provenance_sha256": "c" * 64,
        }
        view_raw = (SOURCE / "selection_pack_view.json").read_bytes()
        view = json.loads(view_raw)
        control = json.loads((SOURCE / "control_record.json").read_bytes())
        return config, view, view_raw, control

    def _select(self, evaluation: dict[str, object]) -> dict[str, object]:
        from scripts.select_idsafe_checkpoint import select_candidate

        config, view, view_raw, control = self._inputs()
        return select_candidate(
            config=config,
            evaluation=evaluation,
            view=view,
            view_raw=view_raw,
            comparison_control=control,
            evaluation_manifest_sha256="4" * 64,
            raw_config_sha256="5" * 64,
            effective_config_sha256="6" * 64,
            selector_source_sha256="7" * 64,
        )

    def test_valid_val_only_evidence_selects_unique_candidate(self) -> None:
        view_raw = (SOURCE / "selection_pack_view.json").read_bytes()
        decision = self._select(_evaluation(hashlib.sha256(view_raw).hexdigest()))
        self.assertEqual(decision["state"], "candidate_selected")
        self.assertEqual(
            decision["lineage_transition"],
            {
                "from_state": "candidate_configs_frozen_selection_required",
                "to_state": "candidate_selected",
            },
        )
        self.assertTrue(all(item["passed"] for item in decision["rules"]))
        self.assertNotIn("test", json.dumps(decision).lower())

    def test_each_predeclared_gate_can_block_selection(self) -> None:
        view_raw = (SOURCE / "selection_pack_view.json").read_bytes()
        base = _evaluation(hashlib.sha256(view_raw).hexdigest())
        mutations = {
            "cv": lambda value: value["models"]["candidate_id"]["overall"].__setitem__("fde", 21.0),
            "overall": lambda value: value["models"]["candidate_id"]["overall"].__setitem__("fde", 10.3),
            "class_count": lambda value: value["models"]["candidate_id"]["class_slices"]["car"].__setitem__("sample_count", 19),
            "scene_count": lambda value: value["models"]["candidate_id"]["scene_slices"]["night"].__setitem__("sample_count", 19),
            "scene_fde": lambda value: value["models"]["candidate_id"]["scene_slices"]["night"].__setitem__("fde", 11.1),
            "retention": lambda value: value["models"]["candidate_id"]["matched_retention"].__setitem__("within_tolerance", False),
            "retained_fde": lambda value: value["models"]["candidate_id"]["matched_retention"]["kept_metrics"].__setitem__("fde", 10.3),
            "nonfinite": lambda value: value["models"]["candidate_id"]["overall"].__setitem__("fde", math.nan),
            "status": lambda value: value["models"]["candidate_id"].__setitem__("status", "skipped"),
        }
        for name, mutate in mutations.items():
            evidence = deepcopy(base)
            mutate(evidence)
            with self.subTest(name=name):
                decision = self._select(evidence)
                self.assertEqual(decision["state"], "candidate_rejected_m2_blocked")
                self.assertTrue(any(not item["passed"] for item in decision["rules"]))

    def test_view_digest_and_candidate_lineage_must_match(self) -> None:
        view_raw = (SOURCE / "selection_pack_view.json").read_bytes()
        wrong_view = _evaluation("8" * 64)
        with self.assertRaisesRegex(ValueError, "view.*SHA|digest"):
            self._select(wrong_view)
        wrong_candidate = _evaluation(hashlib.sha256(view_raw).hexdigest())
        wrong_candidate["candidate_lineage"]["checkpoint_sha256"] = "9" * 64
        with self.assertRaisesRegex(ValueError, "candidate.*lineage|binding"):
            self._select(wrong_candidate)

    def test_test_or_full_report_injection_is_rejected_before_rules(self) -> None:
        view_raw = (SOURCE / "selection_pack_view.json").read_bytes()
        for key in ("overall_test", "test_metric", "test_path", "full_pack_comparison"):
            evidence = _evaluation(hashlib.sha256(view_raw).hexdigest())
            evidence[key] = {}
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "forbidden|test|full"):
                    self._select(evidence)

    def test_fallback_or_unresolved_candidate_is_rejected(self) -> None:
        from scripts.select_idsafe_checkpoint import validate_selection_config

        config, _, _, _ = self._inputs()
        config["allow_checkpoint_fallback"] = True
        with self.assertRaisesRegex(ValueError, "fallback"):
            validate_selection_config(config, allow_unresolved=False)
        config["allow_checkpoint_fallback"] = False
        config["candidate_binding"] = "unresolved"
        with self.assertRaisesRegex(ValueError, "unresolved"):
            validate_selection_config(config, allow_unresolved=False)


if __name__ == "__main__":
    unittest.main()
