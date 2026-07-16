from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _canonical_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _write_canonical(path: Path, value: object) -> bytes:
    raw = _canonical_bytes(value)
    path.write_bytes(raw)
    return raw


def _artifact_record(logical_path: str, raw: bytes, schema: str) -> dict[str, object]:
    return {
        "logical_path": logical_path,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "row_count": 1,
        "schema": schema,
    }


def _materialize_comparison(root: Path, run_id: str = "publisher_fixture") -> tuple[object, Path]:
    from scripts import compare_motion_packs as comparison
    from tests.test_compare_motion_packs import _fake_git_state, _make_fixture

    fixture = _make_fixture(root)
    fixture.output_root = root / "outputs" / "idsafe_pretraining" / "runs"
    fixture.output_root.mkdir(parents=True, exist_ok=True)
    with (
        patch.object(comparison, "PROJECT_ROOT", root),
        patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
    ):
        comparison.main(fixture.cli(run_id=run_id, owner="standalone_pretraining"))
    source = fixture.output_root / run_id / "pack_comparison" / "control_record.json"
    return fixture, source


def _materialize_candidate(
    root: Path, run_id: str = "candidate_fixture"
) -> tuple[Path, str]:
    import torch

    from scripts import train_motion_predictor as training
    from tests.test_compare_motion_packs import _fake_git_state

    component = root / "outputs/idsafe_candidate_runs" / run_id / "candidate"
    component.mkdir(parents=True)
    transition = {
        "from_state": "data_changed_retrain_required",
        "to_state": "candidate_trained_selection_required",
    }
    provenance = {
        "artifact_kind": "idsafe_training_input_provenance",
        "command": ["scripts/train_motion_predictor.py", "--run-id", run_id],
        "config": {},
        "contracts": {},
        "data": {"test_policy": {"rows_decoded": False}},
        "lineage": {
            "decision": {},
            "decision_record": {},
            "transition": transition,
        },
        "resume": {},
        "runtime": {},
        "schema_version": 1,
        "source": _fake_git_state(),
    }
    provenance_raw = _canonical_bytes(provenance)
    provenance_sha256 = hashlib.sha256(provenance_raw).hexdigest()
    (component / "input_provenance.json").write_bytes(provenance_raw)
    checkpoint = {
        "input_provenance_sha256": provenance_sha256,
        "model_state_dict": {"weight": torch.tensor([1.0])},
        "training_provenance": provenance,
    }
    torch.save(checkpoint, component / "best.pt")
    torch.save(checkpoint, component / "last.pt")
    manifest = training.write_candidate_bundle(
        component,
        input_provenance_sha256=provenance_sha256,
        transition=transition,
        best_metrics={"best_fde": 1.0},
    )
    envelope = training.verify_candidate_bundle(component)
    (component / "run_envelope.json").write_bytes(
        _canonical_bytes(
            {
                "artifact_kind": "idsafe_candidate_training_run_envelope",
                "candidate_bundle_sha256": envelope["candidate_bundle_sha256"],
                "command": ["scripts/train_motion_predictor.py", "--run-id", run_id],
                "component": "candidate",
                "git_dirty": False,
                "git_revision": _fake_git_state()["git_revision"],
                "input_provenance_sha256": provenance_sha256,
                "run_id": run_id,
                "schema_version": 1,
                "status": "pass",
            }
        )
    )
    self_check = json.loads((component / "candidate_bundle_manifest.json").read_bytes())
    if self_check != manifest:
        raise AssertionError("candidate fixture manifest drifted")
    return component / "control_record.json", str(envelope["candidate_bundle_sha256"])


class IdsafeControlPlaneInterfaceTests(unittest.TestCase):
    def test_test_access_ledger_resolver_is_fixed_and_digest_keyed(self) -> None:
        from src.prediction.idsafe_control_plane import IdsafeControlPlane

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plane = IdsafeControlPlane(project_root=root)
            digest = "a" * 64
            self.assertEqual(
                plane.resolve_test_access_ledger(digest),
                root / "outputs" / "idsafe_test_evaluation_access" / f"{digest}.json",
            )
            for invalid in ("A" * 64, "a" * 63, "../" + "a" * 64, True):
                with self.subTest(invalid=invalid):
                    with self.assertRaises((TypeError, ValueError)):
                        plane.resolve_test_access_ledger(invalid)  # type: ignore[arg-type]

    def test_test_access_is_non_idempotent_and_terminal_state_is_permanent(self) -> None:
        from src.prediction.idsafe_control_plane import IdsafeControlPlane

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plane = IdsafeControlPlane(project_root=root)
            split_sha = "a" * 64
            decision_sha = "b" * 64
            reservation = plane.reserve_test_access(split_sha, "release-001", decision_sha)
            ledger = plane.resolve_test_access_ledger(split_sha)
            reserved = json.loads(ledger.read_text(encoding="utf-8"))
            self.assertEqual(reserved["status"], "reserved")
            self.assertEqual(reserved["reservation_nonce"], reservation.reservation_nonce)
            terminal = {
                **reserved,
                "status": "consumed_pass",
                "final_test_data_audit_sha256": "c" * 64,
                "final_test_regression_report_sha256": "d" * 64,
            }
            plane.finalize_test_access(reservation, terminal)
            self.assertEqual(
                json.loads(ledger.read_text(encoding="utf-8"))["status"],
                "consumed_pass",
            )
            with self.assertRaisesRegex(FileExistsError, "test_already_accessed"):
                plane.reserve_test_access(split_sha, "release-001", decision_sha)
            with self.assertRaisesRegex(ValueError, "live|finalized"):
                plane.finalize_test_access(reservation, terminal)

    def test_test_access_tampering_fails_closed_and_leaves_reserved_ledger(self) -> None:
        from src.prediction.idsafe_control_plane import IdsafeControlPlane

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plane = IdsafeControlPlane(project_root=root)
            split_sha = "a" * 64
            decision_sha = "b" * 64
            reservation = plane.reserve_test_access(split_sha, "release-002", decision_sha)
            ledger = plane.resolve_test_access_ledger(split_sha)
            reserved = json.loads(ledger.read_text(encoding="utf-8"))
            ledger.write_bytes(_canonical_bytes({**reserved, "run_id": "forged"}))
            terminal = {
                **reserved,
                "status": "consumed_failed",
                "final_test_data_audit_sha256": None,
                "final_test_regression_report_sha256": None,
            }
            with self.assertRaisesRegex(RuntimeError, "reserved bytes|drift"):
                plane.finalize_test_access(reservation, terminal)
            with self.assertRaisesRegex(FileExistsError, "test_already_accessed"):
                plane.reserve_test_access(split_sha, "release-002", decision_sha)

    def test_relaxed_legacy_rows_still_reject_duplicate_and_nonfinite_json(self) -> None:
        import src.prediction.idsafe_control_plane as control_plane

        for raw in (
            b'{"value":1,"value":2}\n',
            b'{"value":NaN}\n',
            b'{"value":1e999}\n',
        ):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, "duplicate|non-finite|invalid"):
                    control_plane._parse_strict_json(raw, label="legacy row fixture")

    def test_yaml_reader_rejects_duplicate_mapping_keys(self) -> None:
        import src.prediction.idsafe_control_plane as control_plane

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.yaml"
            path.write_bytes(b"artifact_kind: first\nartifact_kind: second\n")
            with self.assertRaisesRegex(ValueError, "duplicate YAML key"):
                control_plane._read_yaml(
                    control_plane._SnapshotCollector(),
                    path,
                    label="duplicate fixture",
                )

    def test_fixed_resolvers_reject_digest_and_target_injection(self) -> None:
        from src.prediction.idsafe_control_plane import (
            IdsafeControlPlane,
            candidate_bundle_target,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plane = IdsafeControlPlane(project_root=root)
            self.assertEqual(
                plane.resolve_pack_comparison_index(),
                root / "outputs" / "idsafe_pretraining" / "pack_comparison_index.json",
            )
            digest = "a" * 64
            self.assertEqual(
                candidate_bundle_target(digest, project_root=root),
                root / "outputs" / "idsafe_candidates" / "sha256" / digest,
            )
            self.assertFalse((root / "outputs").exists())
            for invalid in ("A" * 64, "a" * 63, "../" + "a" * 64, "nul", True):
                with self.subTest(invalid=invalid):
                    with self.assertRaises((TypeError, ValueError)):
                        candidate_bundle_target(invalid, project_root=root)  # type: ignore[arg-type]

    def test_publisher_cli_exposes_only_kind_and_source(self) -> None:
        script = PROJECT_ROOT / "scripts" / "publish_idsafe_control_record.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--kind", result.stdout)
        self.assertIn("--source", result.stdout)
        self.assertIn("candidate-publication", result.stdout)
        self.assertNotIn("--target", result.stdout)
        self.assertNotIn("--target-root", result.stdout)
        injected = subprocess.run(
            [
                sys.executable,
                str(script),
                "--kind",
                "pack-comparison-index",
                "--source",
                "ignored.json",
                "--target",
                "elsewhere.json",
            ],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(injected.returncode, 2)
        self.assertIn("unrecognized arguments", injected.stderr)

    def test_candidate_source_copy_outside_fixed_shape_is_rejected(self) -> None:
        from src.prediction.idsafe_control_plane import IdsafeControlPlane

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _ = _materialize_candidate(root)
            external = root / "external/control_record.json"
            external.parent.mkdir()
            external.write_bytes(source.read_bytes())
            with self.assertRaisesRegex(ValueError, "source|fixed|shape"):
                IdsafeControlPlane(project_root=root).publish_candidate(external)

    def test_external_same_byte_source_is_rejected_before_decoding(self) -> None:
        from src.prediction.idsafe_control_plane import IdsafeControlPlane

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            external = root / "external" / "control_record.json"
            external.parent.mkdir(parents=True)
            external.write_bytes(
                json.dumps(
                    {"artifact_kind": "idsafe_pack_comparison_control_record"},
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                + b"\n"
            )
            with self.assertRaisesRegex(ValueError, "source|fixed|shape"):
                IdsafeControlPlane(project_root=root).publish_pack_comparison_index(external)


class IdsafeControlPlanePublicationTests(unittest.TestCase):
    def _publish(self, root: Path, source: Path) -> Path:
        import src.prediction.idsafe_control_plane as control_plane
        from tests.test_compare_motion_packs import _fake_git_state

        with patch.object(control_plane, "_git_state", return_value=_fake_git_state()):
            return control_plane.IdsafeControlPlane(project_root=root).publish_pack_comparison_index(source)

    def test_valid_publication_is_canonical_fixed_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source = _materialize_comparison(root)
            target = self._publish(root, source)
            expected = root / "outputs/idsafe_pretraining/pack_comparison_index.json"
            self.assertEqual(target, expected)
            raw = target.read_bytes()
            payload = json.loads(raw)
            self.assertEqual(
                raw,
                json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
                + b"\n",
            )
            self.assertEqual(payload["artifact_kind"], "idsafe_pack_comparison_index")
            for key in (
                "control_record",
                "pack_comparison",
                "selection_pack_view",
                "initial_lineage_state",
            ):
                self.assertTrue(payload[key]["logical_path"].startswith("runs/publisher_fixture/pack_comparison/"))
            before = target.stat().st_mtime_ns
            self.assertEqual(self._publish(root, source), target)
            self.assertEqual(target.stat().st_mtime_ns, before)

    def test_valid_control_bytes_copied_outside_fixed_run_shape_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source = _materialize_comparison(root)
            external = root / "external/control_record.json"
            external.parent.mkdir()
            external.write_bytes(source.read_bytes())
            with self.assertRaisesRegex(ValueError, "source|fixed|shape"):
                self._publish(root, external)
            self.assertFalse((root / "outputs/idsafe_pretraining/pack_comparison_index.json").exists())


    def test_conflicting_second_run_fails_closed_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture, first = _materialize_comparison(root, "first_run")
            from scripts import compare_motion_packs as comparison
            from tests.test_compare_motion_packs import _fake_git_state

            with (
                patch.object(comparison, "PROJECT_ROOT", root),
                patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
            ):
                comparison.main(fixture.cli(run_id="second_run", owner="standalone_pretraining"))
            second = fixture.output_root / "second_run/pack_comparison/control_record.json"
            target = self._publish(root, first)
            before = target.read_bytes()
            with self.assertRaisesRegex(FileExistsError, "conflict"):
                self._publish(root, second)
            self.assertEqual(target.read_bytes(), before)

    def test_non_standalone_owner_mode_is_not_index_eligible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture, _ = _materialize_comparison(root)
            from scripts import compare_motion_packs as comparison
            from tests.test_compare_motion_packs import _fake_git_state

            run_id = "selection_owner"
            with (
                patch.object(comparison, "PROJECT_ROOT", root),
                patch.object(comparison, "_capture_git_state", return_value=_fake_git_state()),
            ):
                comparison.main(fixture.cli(run_id=run_id, owner="selection_staging"))
            source = fixture.output_root / run_id / "pack_comparison/control_record.json"
            with self.assertRaisesRegex(ValueError, "owner_mode|standalone"):
                self._publish(root, source)

    def test_source_drift_while_waiting_for_target_lock_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture, source = _materialize_comparison(root)
            import src.prediction.idsafe_control_plane as control_plane
            from tests.test_compare_motion_packs import _fake_git_state

            original_lock = control_plane._per_key_lock

            @contextmanager
            def mutate_then_lock(path: Path):
                fixture.legacy_test.write_bytes(fixture.legacy_test.read_bytes() + b"DRIFT")
                with original_lock(path):
                    yield

            with (
                patch.object(control_plane, "_git_state", return_value=_fake_git_state()),
                patch.object(control_plane, "_per_key_lock", side_effect=mutate_then_lock),
            ):
                with self.assertRaisesRegex((ValueError, RuntimeError), "drift|SHA-256|size"):
                    control_plane.IdsafeControlPlane(project_root=root).publish_pack_comparison_index(source)
            self.assertFalse((root / "outputs/idsafe_pretraining/pack_comparison_index.json").exists())

    def test_git_state_is_rechecked_after_each_complete_source_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source = _materialize_comparison(root)
            import src.prediction.idsafe_control_plane as control_plane
            from tests.test_compare_motion_packs import _fake_git_state

            clean = _fake_git_state()
            dirty = {
                **clean,
                "git_dirty": True,
                "git_dirty_paths": ["src/drift.py"],
                "git_dirty_content_sha256": "d" * 64,
            }
            calls = 0

            def changing_git_state(project_root: Path) -> dict[str, object]:
                nonlocal calls
                self.assertEqual(project_root, root)
                calls += 1
                return dirty if calls == 4 else clean

            with patch.object(control_plane, "_git_state", side_effect=changing_git_state):
                with self.assertRaisesRegex(RuntimeError, "git state.*drift"):
                    control_plane.IdsafeControlPlane(
                        project_root=root
                    ).publish_pack_comparison_index(source)
            self.assertGreaterEqual(calls, 4)
            self.assertFalse(
                (root / "outputs/idsafe_pretraining/pack_comparison_index.json").exists()
            )

    def test_complete_chain_rehashes_opaque_test_and_legacy_manifest_without_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture, source = _materialize_comparison(root)
            import src.prediction.idsafe_control_plane as control_plane
            from tests.test_compare_motion_packs import _fake_git_state

            forbidden = {
                fixture.legacy_test.resolve(),
                fixture.idsafe_test.resolve(),
                (root / "datasets/motion_samples/public_video_v2_bytetrack/manifest.json").resolve(),
                (root / "datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_split_manifest.json").resolve(),
            }
            parsed_paths: list[Path] = []
            original_read_json = control_plane._read_json

            def guarded_read_json(collector: object, path: Path, *, label: str):
                parsed_paths.append(path.resolve())
                self.assertNotIn(path.resolve(), forbidden)
                return original_read_json(collector, path, label=label)

            with (
                patch.object(control_plane, "_git_state", return_value=_fake_git_state()),
                patch.object(control_plane, "_read_json", side_effect=guarded_read_json),
            ):
                control_plane.IdsafeControlPlane(project_root=root).publish_pack_comparison_index(source)
            self.assertTrue(forbidden.isdisjoint(parsed_paths))

    def test_physical_input_tampering_blocks_publication_even_when_generated_chain_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture, source = _materialize_comparison(root)
            fixture.idsafe_test.write_bytes(fixture.idsafe_test.read_bytes() + b"tamper")
            with self.assertRaisesRegex(ValueError, "SHA-256|size"):
                self._publish(root, source)
            self.assertFalse((root / "outputs/idsafe_pretraining/pack_comparison_index.json").exists())

    def test_synchronized_generated_chain_tamper_still_fails_against_direct_authority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source = _materialize_comparison(root)
            component = source.parent
            comparison_path = component / "pack_comparison.json"
            view_path = component / "selection_pack_view.json"
            initial_path = component / "initial_lineage_state.json"
            envelope_path = component / "run_envelope.json"

            comparison = json.loads(comparison_path.read_bytes())
            class_counts = comparison["train_val_statistics"]["idsafe"]["train"]["class_counts"]
            self.assertEqual(set(class_counts), {"car", "person"})
            class_counts["car"], class_counts["person"] = (
                class_counts["person"],
                class_counts["car"],
            )
            comparison_raw = _write_canonical(comparison_path, comparison)
            comparison_record = _artifact_record(
                "pack_comparison/pack_comparison.json",
                comparison_raw,
                "idsafe_pack_comparison_v1",
            )

            view = json.loads(view_path.read_bytes())
            view["full_comparison"] = comparison_record
            view_raw = _write_canonical(view_path, view)
            view_record = _artifact_record(
                "pack_comparison/selection_pack_view.json",
                view_raw,
                "val_only_selection_view_v1",
            )

            initial = json.loads(initial_path.read_bytes())
            initial["pack_comparison"] = comparison_record
            initial["selection_pack_view"] = view_record
            initial_raw = _write_canonical(initial_path, initial)
            initial_record = _artifact_record(
                "pack_comparison/initial_lineage_state.json",
                initial_raw,
                "idsafe_initial_lineage_state_v1",
            )

            control = json.loads(source.read_bytes())
            control["pack_comparison"] = comparison_record
            control["selection_pack_view"] = view_record
            control["initial_lineage_state"] = initial_record
            control_raw = _write_canonical(source, control)
            envelope = json.loads(envelope_path.read_bytes())
            envelope["control_record"] = _artifact_record(
                "pack_comparison/control_record.json",
                control_raw,
                "idsafe_pack_comparison_control_record_v1",
            )
            _write_canonical(envelope_path, envelope)

            with self.assertRaisesRegex(ValueError, "statistics|summary|authority"):
                self._publish(root, source)
            self.assertFalse((root / "outputs/idsafe_pretraining/pack_comparison_index.json").exists())

    def test_same_bytes_different_inode_source_replacement_while_locked_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source = _materialize_comparison(root)
            import src.prediction.idsafe_control_plane as control_plane
            from tests.test_compare_motion_packs import _fake_git_state

            original_lock = control_plane._per_key_lock

            @contextmanager
            def replace_then_lock(path: Path):
                raw = source.read_bytes()
                replacement = source.with_suffix(".replacement")
                replacement.write_bytes(raw)
                source.unlink()
                replacement.rename(source)
                with original_lock(path):
                    yield

            with (
                patch.object(control_plane, "_git_state", return_value=_fake_git_state()),
                patch.object(control_plane, "_per_key_lock", side_effect=replace_then_lock),
            ):
                with self.assertRaisesRegex(RuntimeError, "drift|identity"):
                    control_plane.IdsafeControlPlane(project_root=root).publish_pack_comparison_index(source)
            self.assertFalse((root / "outputs/idsafe_pretraining/pack_comparison_index.json").exists())

    def test_extra_component_entry_fails_without_deleting_foreign_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source = _materialize_comparison(root)
            foreign = source.parent / "foreign.txt"
            foreign.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inventory"):
                self._publish(root, source)
            self.assertEqual(foreign.read_text(encoding="utf-8"), "keep")

    def test_two_processes_serialize_on_the_same_fixed_index_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source = _materialize_comparison(root)
            fake_state = {
                "git_revision": "1" * 40,
                "git_dirty": False,
                "git_dirty_paths": [],
                "git_dirty_content_sha256": hashlib.sha256(b"[]\n").hexdigest(),
            }
            code = (
                "import json,sys; "
                "from pathlib import Path; "
                "import src.prediction.idsafe_control_plane as c; "
                "state=json.loads(sys.argv[3]); "
                "c._git_state=lambda root: state; "
                "print(c.IdsafeControlPlane(Path(sys.argv[1])).publish_pack_comparison_index(Path(sys.argv[2])))"
            )
            command = [
                sys.executable,
                "-c",
                code,
                str(root),
                str(source),
                json.dumps(fake_state),
            ]
            processes = [
                subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for _ in range(2)
            ]
            results = [process.communicate(timeout=30) for process in processes]
            for process, (stdout, stderr) in zip(processes, results):
                self.assertEqual(process.returncode, 0, stderr)
                self.assertIn("pack_comparison_index.json", stdout)
            target = root / "outputs/idsafe_pretraining/pack_comparison_index.json"
            payload = json.loads(target.read_bytes())
            self.assertEqual(payload["artifact_kind"], "idsafe_pack_comparison_index")

    def test_source_frames_use_raw_source_domain_not_idsafe_canonical_decoys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture, source = _materialize_comparison(root)
            import src.prediction.idsafe_control_plane as control_plane
            from tests.test_compare_motion_packs import SESSIONS, _fake_git_state

            opened: set[Path] = set()
            original_read = control_plane._SnapshotCollector.read

            def observing_read(collector: object, path: Path, **kwargs: object) -> bytes:
                opened.add(path.resolve())
                return original_read(collector, path, **kwargs)

            with (
                patch.object(control_plane, "_git_state", return_value=_fake_git_state()),
                patch.object(control_plane._SnapshotCollector, "read", observing_read),
            ):
                control_plane.IdsafeControlPlane(project_root=root).publish_pack_comparison_index(source)

            raw_sources = {
                (fixture.raw_source_root / f"clips/{sid}/frames.jsonl").resolve()
                for sid in SESSIONS
            }
            canonical_decoys = {
                (fixture.pack_root / f"clips/{sid}/frames.jsonl").resolve()
                for sid in SESSIONS
            }
            self.assertTrue(raw_sources.issubset(opened))
            self.assertTrue(canonical_decoys.isdisjoint(opened))

    def test_reparse_source_component_is_rejected_before_any_index_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source = _materialize_comparison(root)
            import src.prediction.idsafe_control_plane as control_plane
            from tests.test_compare_motion_packs import _fake_git_state

            real_stat = control_plane.os.stat
            component_key = str(source.parent.resolve()).lower()

            class ReparseStat:
                def __init__(self, base: object) -> None:
                    self._base = base
                    self.st_reparse_tag = 1

                def __getattr__(self, name: str) -> object:
                    return getattr(self._base, name)

            def synthesize_reparse(path: object, *args: object, **kwargs: object) -> object:
                result = real_stat(path, *args, **kwargs)
                if str(Path(path).absolute()).lower() == component_key:
                    return ReparseStat(result)
                return result

            with (
                patch.object(control_plane, "_git_state", return_value=_fake_git_state()),
                patch.object(control_plane.os, "stat", side_effect=synthesize_reparse),
            ):
                with self.assertRaisesRegex(ValueError, "plain|reparse|directory"):
                    control_plane.IdsafeControlPlane(project_root=root).publish_pack_comparison_index(source)
            self.assertFalse((root / "outputs/idsafe_pretraining/pack_comparison_index.json").exists())


class IdsafeCandidatePublicationTests(unittest.TestCase):
    def _publish(self, root: Path, source: Path) -> Path:
        import src.prediction.idsafe_control_plane as control_plane
        from tests.test_compare_motion_packs import _fake_git_state

        with patch.object(control_plane, "_git_state", return_value=_fake_git_state()):
            return control_plane.IdsafeControlPlane(project_root=root).publish_candidate(source)

    def test_candidate_publication_is_fixed_content_addressed_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, digest = _materialize_candidate(root)
            target = self._publish(root, source)
            self.assertEqual(
                target, root / "outputs/idsafe_candidates/candidate_index.json"
            )
            payload = json.loads(target.read_bytes())
            self.assertEqual(payload["artifact_kind"], "idsafe_candidate_index")
            self.assertEqual(payload["candidate_bundle_sha256"], digest)
            bundle = root / "outputs/idsafe_candidates/sha256" / digest
            self.assertEqual(
                {item.name for item in bundle.iterdir()},
                {
                    "best.pt",
                    "candidate_bundle_manifest.json",
                    "control_record.json",
                    "input_provenance.json",
                    "last.pt",
                    "sealed_bundle_envelope.json",
                },
            )
            before = {
                item.name: item.stat().st_mtime_ns for item in bundle.iterdir()
            }
            index_before = target.stat().st_mtime_ns
            self.assertEqual(self._publish(root, source), target)
            self.assertEqual(
                before, {item.name: item.stat().st_mtime_ns for item in bundle.iterdir()}
            )
            self.assertEqual(index_before, target.stat().st_mtime_ns)

    def test_candidate_object_tampering_fails_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, digest = _materialize_candidate(root)
            (source.parent / "best.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "best|binding|preimage|checkpoint"):
                self._publish(root, source)
            self.assertFalse(
                (root / "outputs/idsafe_candidates/sha256" / digest).exists()
            )
            self.assertFalse(
                (root / "outputs/idsafe_candidates/candidate_index.json").exists()
            )

    def test_existing_same_digest_directory_with_conflicting_bytes_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, digest = _materialize_candidate(root)
            bundle = root / "outputs/idsafe_candidates/sha256" / digest
            bundle.mkdir(parents=True)
            (bundle / "best.pt").write_bytes(b"conflict")
            with self.assertRaisesRegex(FileExistsError, "inventory|conflict"):
                self._publish(root, source)
            self.assertEqual((bundle / "best.pt").read_bytes(), b"conflict")
            self.assertFalse(
                (root / "outputs/idsafe_candidates/candidate_index.json").exists()
            )

    def test_candidate_source_drift_while_waiting_for_lock_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, digest = _materialize_candidate(root)
            import src.prediction.idsafe_control_plane as control_plane
            from tests.test_compare_motion_packs import _fake_git_state

            original_lock = control_plane._per_key_lock
            mutated = False

            @contextmanager
            def mutate_then_lock(path: Path):
                nonlocal mutated
                if not mutated:
                    mutated = True
                    best = source.parent / "best.pt"
                    best.write_bytes(best.read_bytes() + b"drift")
                with original_lock(path):
                    yield

            with (
                patch.object(control_plane, "_git_state", return_value=_fake_git_state()),
                patch.object(
                    control_plane, "_per_key_lock", side_effect=mutate_then_lock
                ),
            ):
                with self.assertRaisesRegex(ValueError, "best|binding|preimage"):
                    control_plane.IdsafeControlPlane(
                        project_root=root
                    ).publish_candidate(source)
            self.assertFalse(
                (root / "outputs/idsafe_candidates/sha256" / digest).exists()
            )
            self.assertFalse(
                (root / "outputs/idsafe_candidates/candidate_index.json").exists()
            )


if __name__ == "__main__":
    unittest.main()
