from __future__ import annotations

import builtins
import hashlib
import json
import mmap
import os
import subprocess
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO
from unittest.mock import patch

import yaml

from scripts import split_motion_samples as split_module


def _canonical_json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def _write_canonical_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical_json_bytes(payload))


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _object_record(
    logical_path: str,
    raw: bytes,
    row_count: int,
    schema: str = "motion_prediction_samples_jsonl_v1",
) -> dict[str, object]:
    return {
        "logical_path": logical_path,
        "row_count": row_count,
        "schema": schema,
        "sha256": _sha256_bytes(raw),
        "size_bytes": len(raw),
    }


@dataclass(slots=True)
class _FormalFixture:
    root: Path
    pack_root: Path
    data_manifest: Path
    build_envelope: Path
    merged: Path
    output_dir: Path
    pack_config: Path
    manifest: dict[str, Any]
    test_sources: tuple[Path, ...]
    qualitative_source: Path
    expected_counts: dict[str, int]

    def cli(self, *extra: str) -> list[str]:
        return [
            "--input",
            str(self.merged),
            "--output-dir",
            str(self.output_dir),
            "--pack-config",
            str(self.pack_config),
            "--data-manifest",
            str(self.data_manifest),
            "--require-versioned-manifest",
            *extra,
        ]


def _write_formal_fixture(
    root: Path,
    *,
    include_qualitative: bool = False,
) -> _FormalFixture:
    pack_root = root / "datasets" / "motion_samples" / "idsafe_pack"
    pack_root.mkdir(parents=True)
    pack_config = root / "configs" / "public_video_v2.yaml"
    pack_config.parent.mkdir()
    output_dir = pack_root / "splits"
    clip_specs = sorted(
        [
            ("train_a", "train", b'{"opaque":"train"}\n', 2, True),
            ("val_a", "val", b"opaque-val-without-json", 3, True),
            ("test_b", "test", b"TEST-B\nWITH\nTWO-LF", 4, True),
            ("test_a", "test", b"TEST-A-WITHOUT-LF", 7, True),
            (
                "qual_a",
                "qualitative_only",
                b"QUALITATIVE-MUST-STAY-UNOPENED",
                5,
                include_qualitative,
            ),
        ],
        key=lambda item: item[0],
    )
    config_payload = {
        "pack": {"name": "public_video_v2"},
        "clips": [
            {"id": session, "usage": usage, "scene_tags": [usage]}
            for session, usage, _raw, _rows, _materialize in clip_specs
        ],
    }
    pack_config.write_text(
        yaml.safe_dump(config_payload, sort_keys=False),
        encoding="utf-8",
        newline="\n",
    )
    config_raw = pack_config.read_bytes()

    clips: list[dict[str, Any]] = []
    test_sources: list[Path] = []
    counts = {"train": 0, "val": 0, "test": 0, "excluded": 0}
    qualitative_source = pack_root / "clips" / "qual_a" / "motion_samples.jsonl"
    for session, usage, raw, row_count, materialize in clip_specs:
        logical = f"clips/{session}/motion_samples.jsonl"
        source = pack_root / Path(*logical.split("/"))
        if materialize:
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(raw)
        if usage == "test":
            test_sources.append(source)
        if usage in counts:
            counts[usage] += row_count
        elif include_qualitative:
            counts["excluded"] += row_count
        dummy = b"{}\n"
        clips.append(
            {
                "id": session,
                "session_id": session,
                "usage": usage,
                "scene_tags": [usage],
                "source_frames": _object_record(
                    f"clips/{session}/frames.jsonl",
                    dummy,
                    1,
                    "frame_detections_jsonl_v1",
                ),
                "tracker_contract": {"tracker_type": "byte_track"},
                "parameters": {"history_size": 8},
                "frames": _object_record(
                    f"clips/{session}/frames.jsonl",
                    dummy,
                    1,
                    "frame_detections_jsonl_v1",
                ),
                "motion_samples": _object_record(logical, raw, row_count),
                "track_diagnostics": _object_record(
                    f"clips/{session}/track_diagnostics.json",
                    dummy,
                    1,
                    "track_diagnostics_json_v1",
                ),
                "status": "derived_from_frozen_frames",
            }
        )

    merged_raw = b"OPAQUE-MERGED-INPUT-WITHOUT-JSON-OR-LF"
    merged = pack_root / "merged_motion_samples.jsonl"
    merged.write_bytes(merged_raw)
    merged_row_count = counts["train"] + counts["val"] + counts["test"]
    if include_qualitative:
        merged_row_count += counts["excluded"]
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "logical_root": pack_root.name,
        "name": pack_root.name,
        "recipe": _object_record(
            "configs/idsafe_recipe.yaml",
            b"derived_pack: {}\n",
            1,
            "derived_pack_recipe_yaml_v1",
        ),
        "tracker_type": "byte_track",
        "tracker_contract": {"tracker_type": "byte_track"},
        "source_pack": {
            "name": "public_video_v2",
            "config": _object_record(
                "configs/public_video_v2.yaml",
                config_raw,
                1,
                "source_pack_config_yaml_v1",
            ),
        },
        "include_qualitative": include_qualitative,
        "usage_counts": {
            "qualitative_only": 1,
            "test": 2,
            "train": 1,
            "val": 1,
        },
        "clips": clips,
        "merged_samples": _object_record(
            "merged_motion_samples.jsonl",
            merged_raw,
            merged_row_count,
        ),
    }
    data_manifest = pack_root / "manifest.json"
    _write_canonical_json(data_manifest, manifest)
    manifest_raw = data_manifest.read_bytes()
    envelope = {
        "schema_version": 1,
        "logical_root": pack_root.name,
        "staging_ownership": {"nonce": "a" * 32},
        "manifest": _object_record(
            "manifest.json",
            manifest_raw,
            1,
            "idsafe_motion_pack_manifest_v2",
        ),
    }
    build_envelope = pack_root / "build_envelope.json"
    _write_canonical_json(build_envelope, envelope)
    return _FormalFixture(
        root=root,
        pack_root=pack_root,
        data_manifest=data_manifest,
        build_envelope=build_envelope,
        merged=merged,
        output_dir=output_dir,
        pack_config=pack_config,
        manifest=manifest,
        test_sources=tuple(test_sources),
        qualitative_source=qualitative_source,
        expected_counts=counts,
    )


def _refresh_manifest_envelope(fixture: _FormalFixture) -> None:
    _write_canonical_json(fixture.data_manifest, fixture.manifest)
    manifest_raw = fixture.data_manifest.read_bytes()
    envelope = json.loads(fixture.build_envelope.read_bytes())
    envelope["logical_root"] = fixture.manifest["logical_root"]
    envelope["manifest"] = _object_record(
        "manifest.json",
        manifest_raw,
        1,
        "idsafe_motion_pack_manifest_v2",
    )
    _write_canonical_json(fixture.build_envelope, envelope)


def _tree_mtimes(root: Path) -> dict[str, int]:
    return {
        path.relative_to(root).as_posix(): path.stat().st_mtime_ns
        for path in [root, *sorted(root.rglob("*"))]
    }


class _GuardedBytes(bytes):
    def decode(self, *args: object, **kwargs: object) -> str:
        raise AssertionError("opaque bytes must not be decoded")

    def splitlines(self, *args: object, **kwargs: object) -> list[bytes]:
        raise AssertionError("opaque bytes must not use splitlines")

    def count(self, *args: object, **kwargs: object) -> int:
        raise AssertionError("opaque bytes must not be counted")


class _BoundedOpaqueReader:
    def __init__(self, raw: BinaryIO) -> None:
        self._raw = raw

    def __enter__(self) -> _BoundedOpaqueReader:
        return self

    def __exit__(self, *args: object) -> None:
        self._raw.close()

    def read(self, size: int = -1) -> _GuardedBytes:
        if type(size) is not int or size <= 0:
            raise AssertionError("opaque reads require a fixed positive bound")
        return _GuardedBytes(self._raw.read(size))

    def fileno(self) -> int:
        return self._raw.fileno()

    def __iter__(self) -> object:
        raise AssertionError("opaque files must not be iterated")

    def readline(self, *args: object, **kwargs: object) -> bytes:
        raise AssertionError("opaque files must not use readline")

    def readlines(self, *args: object, **kwargs: object) -> list[bytes]:
        raise AssertionError("opaque files must not use readlines")

    def readinto(self, *args: object, **kwargs: object) -> int:
        raise AssertionError("opaque files must not use readinto")


class _OpaqueAccessGuard:
    def __init__(self, fixture: _FormalFixture) -> None:
        self.fixture = fixture
        self._stack = ExitStack()
        self._real_open = builtins.open
        self._real_path_open = Path.open
        self._real_read_bytes = Path.read_bytes
        self.read_paths: list[Path] = []
        self.write_paths: list[Path] = []

    def _is_opaque_read_path(self, path: Path) -> bool:
        resolved = path.resolve(strict=False)
        published_test = self.fixture.output_dir / "motion_samples_test.jsonl"
        return resolved in {
            self.fixture.merged.resolve(),
            *(item.resolve() for item in self.fixture.test_sources),
            published_test.resolve(strict=False),
        }

    def _is_opaque_test_destination(self, path: Path) -> bool:
        return (
            path.name == "motion_samples_test.jsonl"
            and path.parent.name.startswith(".splits.staging-")
        )

    def _guarded_open(
        self,
        file: object,
        mode: str = "r",
        *args: object,
        **kwargs: object,
    ) -> object:
        path = Path(file)  # type: ignore[arg-type]
        if self._is_opaque_test_destination(path):
            if mode == "xb":
                self.write_paths.append(path.resolve(strict=False))
                return self._real_open(file, mode, *args, **kwargs)
            if mode == "rb":
                self.read_paths.append(path.resolve(strict=False))
                return _BoundedOpaqueReader(
                    self._real_open(path, mode, *args, **kwargs)
                )
            raise AssertionError(
                "opaque test destination requires exclusive binary create or "
                f"bounded binary verification: {path} mode={mode!r}"
            )
        if self._is_opaque_read_path(path):
            if mode != "rb":
                raise AssertionError(f"opaque path requires open('rb'): {path} mode={mode!r}")
            self.read_paths.append(path.resolve(strict=False))
            return _BoundedOpaqueReader(self._real_open(path, mode, *args, **kwargs))
        return self._real_open(file, mode, *args, **kwargs)

    def _forbid_path_open(self, path: Path, *args: object, **kwargs: object) -> object:
        if self._is_opaque_read_path(path) or self._is_opaque_test_destination(path):
            raise AssertionError(f"opaque paths must use the dedicated bounded helper: {path}")
        return self._real_path_open(path, *args, **kwargs)

    def _forbid_read_bytes(self, path: Path) -> bytes:
        if self._is_opaque_read_path(path) or self._is_opaque_test_destination(path):
            raise AssertionError(f"Path.read_bytes is forbidden for opaque paths: {path}")
        return self._real_read_bytes(path)

    def __enter__(self) -> _OpaqueAccessGuard:
        self._stack.enter_context(patch("builtins.open", side_effect=self._guarded_open))
        self._stack.enter_context(patch.object(Path, "open", new=self._forbid_path_open))
        self._stack.enter_context(patch.object(Path, "read_bytes", new=self._forbid_read_bytes))
        self._stack.enter_context(patch.object(mmap, "mmap", side_effect=AssertionError("mmap forbidden")))
        self._stack.enter_context(patch.object(os, "read", side_effect=AssertionError("os.read forbidden")))
        self._stack.enter_context(
            patch.object(subprocess, "Popen", side_effect=AssertionError("subprocess forbidden"))
        )
        return self

    def __exit__(self, *args: object) -> None:
        self._stack.close()


class _SyntheticReparseStat:
    def __init__(self, wrapped: os.stat_result) -> None:
        self._wrapped = wrapped
        self.st_reparse_tag = 1

    def __getattr__(self, name: str) -> object:
        return getattr(self._wrapped, name)


class SplitMotionSamplesTest(unittest.TestCase):
    def test_formal_build_uses_manifest_authority_before_all_legacy_row_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            legacy_helpers = (
                "read_rows",
                "summarize",
                "allocate_sessions",
                "load_pack_roles",
                "session_id",
            )
            with ExitStack() as stack:
                stack.enter_context(patch.object(split_module, "PROJECT_ROOT", fixture.root))
                probes = [
                    stack.enter_context(
                        patch.object(
                            split_module,
                            name,
                            side_effect=AssertionError(f"legacy helper called: {name}"),
                        )
                    )
                    for name in legacy_helpers
                ]
                result = split_module.main(fixture.cli())

            for probe in probes:
                probe.assert_not_called()
            self.assertEqual(result["counts"], {"train": 2, "val": 3, "test": 11})
            split_manifest = json.loads(
                (fixture.output_dir / "motion_samples_split_manifest.json").read_bytes()
            )
            self.assertEqual(split_manifest["artifact_kind"], "idsafe_motion_samples_split_manifest")
            self.assertEqual(
                [item["session_id"] for item in split_manifest["sessions"]],
                [item["session_id"] for item in fixture.manifest["clips"]],
            )
            qualitative = next(
                item for item in split_manifest["sessions"] if item["usage"] == "qualitative_only"
            )
            self.assertEqual(
                (qualitative["input_row_count"], qualitative["excluded_row_count"]),
                (0, 0),
            )
            self.assertFalse(fixture.qualitative_source.exists())
            self.assertEqual(
                split_manifest["outputs"]["test"]["row_count"],
                11,
            )
            test_bytes = (fixture.output_dir / "motion_samples_test.jsonl").read_bytes()
            self.assertNotEqual(test_bytes.count(b"\n"), 11)
            self.assertNotIn("summary", split_manifest)

    def test_formal_build_and_verify_use_only_bounded_binary_for_opaque_objects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                _OpaqueAccessGuard(fixture) as build_guard,
            ):
                split_module.main(fixture.cli())
            self.assertIn(fixture.merged.resolve(), build_guard.read_paths)
            self.assertTrue(
                set(path.resolve() for path in fixture.test_sources).issubset(
                    set(build_guard.read_paths)
                )
            )
            self.assertEqual(len(build_guard.write_paths), 1)

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                _OpaqueAccessGuard(fixture) as verify_guard,
            ):
                result = split_module.main(fixture.cli("--verify-existing"))
            self.assertTrue(result["verified_existing"])
            self.assertIn(
                (fixture.output_dir / "motion_samples_test.jsonl").resolve(),
                verify_guard.read_paths,
            )
            self.assertEqual(result["counts"]["test"], 11)

    def test_formal_rejects_bad_envelope_before_motion_object_open_or_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            envelope = json.loads(fixture.build_envelope.read_bytes())
            envelope["manifest"]["sha256"] = "0" * 64
            _write_canonical_json(fixture.build_envelope, envelope)
            opaque_paths = {
                fixture.merged.resolve(),
                *(path.resolve() for path in fixture.test_sources),
            }
            real_open = builtins.open

            def fail_on_opaque(file: object, *args: object, **kwargs: object) -> object:
                path = Path(file).resolve(strict=False)  # type: ignore[arg-type]
                if path in opaque_paths:
                    raise AssertionError(f"motion object opened before envelope auth: {path}")
                return real_open(file, *args, **kwargs)

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch("builtins.open", side_effect=fail_on_opaque),
            ):
                with self.assertRaisesRegex(ValueError, "envelope|manifest|SHA-256|sha256"):
                    split_module.main(fixture.cli())

            self.assertFalse(fixture.output_dir.exists())
            self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_require_versioned_manifest_requires_both_authority_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = [
                "--input",
                str(root / "merged.jsonl"),
                "--output-dir",
                str(root / "splits"),
                "--require-versioned-manifest",
            ]
            for missing in ("both", "manifest", "pack_config"):
                args = list(common)
                if missing == "pack_config":
                    args.extend(("--data-manifest", str(root / "manifest.json")))
                if missing == "manifest":
                    args.extend(("--pack-config", str(root / "pack.yaml")))
                with self.subTest(missing=missing), self.assertRaises(SystemExit):
                    split_module.main(args)

    def test_legacy_rejects_formal_only_flags_before_reading_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = [
                "--input",
                str(root / "merged.jsonl"),
                "--output-dir",
                str(root / "splits"),
            ]
            cases = (
                ("--data-manifest", str(root / "manifest.json")),
                ("--verify-existing",),
                ("--run-id", "run_a"),
                ("--output-root", str(root / "runs")),
            )
            for extra in cases:
                with self.subTest(extra=extra), patch.object(
                    split_module,
                    "read_rows",
                    side_effect=AssertionError("legacy row read reached"),
                ) as reader:
                    with self.assertRaises(SystemExit):
                        split_module.main([*common, *extra])
                    reader.assert_not_called()

    def test_formal_envelope_requires_exact_canonical_schema_before_motion_access(self) -> None:
        mutations = {
            "top_extra": lambda payload: payload.__setitem__("extra", 1),
            "version_bool": lambda payload: payload.__setitem__("schema_version", True),
            "version_string": lambda payload: payload.__setitem__("schema_version", "1"),
            "root_mismatch": lambda payload: payload.__setitem__("logical_root", "other_pack"),
            "ownership_extra": lambda payload: payload["staging_ownership"].__setitem__(
                "extra", 1
            ),
            "nonce_upper": lambda payload: payload["staging_ownership"].__setitem__(
                "nonce", "A" * 32
            ),
            "manifest_extra": lambda payload: payload["manifest"].__setitem__("extra", 1),
            "manifest_row_bool": lambda payload: payload["manifest"].__setitem__(
                "row_count", True
            ),
            "manifest_size_bool": lambda payload: payload["manifest"].__setitem__(
                "size_bytes", True
            ),
            "manifest_schema": lambda payload: payload["manifest"].__setitem__(
                "schema", "wrong"
            ),
            "manifest_logical": lambda payload: payload["manifest"].__setitem__(
                "logical_path", "other.json"
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                fixture = _write_formal_fixture(Path(tmp))
                envelope = json.loads(fixture.build_envelope.read_bytes())
                mutate(envelope)
                _write_canonical_json(fixture.build_envelope, envelope)
                with patch.object(split_module, "PROJECT_ROOT", fixture.root), patch.object(
                    split_module,
                    "_validate_merged_input",
                    side_effect=AssertionError("motion input reached before envelope rejection"),
                ) as motion_probe:
                    with self.assertRaisesRegex(ValueError, "envelope|manifest|schema|nonce|root"):
                        split_module.main(fixture.cli())
                motion_probe.assert_not_called()
                self.assertFalse(fixture.output_dir.exists())
                self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_rejects_noncanonical_envelope_or_manifest_before_staging(self) -> None:
        for victim in ("envelope", "manifest"):
            for encoding_case in ("pretty", "bom", "crlf"):
                with (
                    self.subTest(victim=victim, encoding_case=encoding_case),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    fixture = _write_formal_fixture(Path(tmp))
                    path = fixture.build_envelope if victim == "envelope" else fixture.data_manifest
                    payload = json.loads(path.read_bytes())
                    if encoding_case == "pretty":
                        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                    elif encoding_case == "bom":
                        raw = b"\xef\xbb\xbf" + _canonical_json_bytes(payload)
                    else:
                        raw = _canonical_json_bytes(payload).replace(b"\n", b"\r\n")
                    path.write_bytes(raw)
                    with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                        with self.assertRaisesRegex(ValueError, "canonical|manifest|envelope"):
                            split_module.main(fixture.cli())
                    self.assertFalse(fixture.output_dir.exists())
                    self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_manifest_rejects_exact_type_key_usage_and_count_coercions(self) -> None:
        mutations = {
            "top_extra": lambda manifest: manifest.__setitem__("extra", 1),
            "version_bool": lambda manifest: manifest.__setitem__("schema_version", True),
            "include_qualitative_int": lambda manifest: manifest.__setitem__(
                "include_qualitative", 0
            ),
            "usage_count_bool": lambda manifest: manifest["usage_counts"].__setitem__(
                "test", True
            ),
            "clip_extra": lambda manifest: manifest["clips"][0].__setitem__("extra", 1),
            "session_int": lambda manifest: manifest["clips"][0].__setitem__(
                "session_id", 1
            ),
            "usage_unknown": lambda manifest: manifest["clips"][0].__setitem__(
                "usage", "ignore"
            ),
            "motion_extra": lambda manifest: manifest["clips"][0]["motion_samples"].__setitem__(
                "extra", 1
            ),
            "motion_row_bool": lambda manifest: manifest["clips"][0][
                "motion_samples"
            ].__setitem__("row_count", True),
            "motion_size_bool": lambda manifest: manifest["clips"][0][
                "motion_samples"
            ].__setitem__("size_bytes", True),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                fixture = _write_formal_fixture(Path(tmp))
                mutate(fixture.manifest)
                _refresh_manifest_envelope(fixture)
                with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                    with self.assertRaisesRegex(ValueError, "manifest|clip|usage|integer|schema"):
                        split_module.main(fixture.cli())
                self.assertFalse(fixture.output_dir.exists())

    def test_formal_rejects_pack_object_path_escapes_before_staging(self) -> None:
        bad_paths = (
            "/absolute/motion_samples.jsonl",
            "C:/host/motion_samples.jsonl",
            "//server/share/motion_samples.jsonl",
            r"clips\train_a\motion_samples.jsonl",
            "clips/./motion_samples.jsonl",
            "clips/../motion_samples.jsonl",
        )
        for bad_path in bad_paths:
            with self.subTest(bad_path=bad_path), tempfile.TemporaryDirectory() as tmp:
                fixture = _write_formal_fixture(Path(tmp))
                fixture.manifest["clips"][0]["motion_samples"]["logical_path"] = bad_path
                _refresh_manifest_envelope(fixture)
                with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                    with self.assertRaisesRegex(ValueError, "logical|path|relative|portable"):
                        split_module.main(fixture.cli())
                self.assertFalse(fixture.output_dir.exists())

    def test_formal_pack_config_uses_only_authenticated_project_namespace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            decoy = fixture.pack_root / "configs" / "public_video_v2.yaml"
            decoy.parent.mkdir()
            decoy.write_bytes(fixture.pack_config.read_bytes())
            outside_copy = fixture.root / "outside" / "public_video_v2.yaml"
            outside_copy.parent.mkdir()
            outside_copy.write_bytes(fixture.pack_config.read_bytes())
            with patch.object(split_module, "PROJECT_ROOT", fixture.root), patch.object(
                Path,
                "read_bytes",
                wraps=Path.read_bytes,
            ) as read_probe:
                with self.assertRaisesRegex(ValueError, "pack-config|project input|authenticated"):
                    split_module.main(
                        [
                            *fixture.cli(),
                        ][:-5]
                        + [
                            "--pack-config",
                            str(outside_copy),
                            "--data-manifest",
                            str(fixture.data_manifest),
                            "--require-versioned-manifest",
                        ]
                    )
            self.assertFalse(fixture.output_dir.exists())
            self.assertFalse(any(str(call.args[0]) == str(decoy) for call in read_probe.mock_calls))

    def test_formal_requires_the_exact_project_relative_pack_config_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            record = fixture.manifest["source_pack"]["config"]
            other_config = fixture.root / "configs" / "other.yaml"
            other_config.write_bytes(fixture.pack_config.read_bytes())
            record["logical_path"] = "configs/other.yaml"
            _refresh_manifest_envelope(fixture)
            args = fixture.cli()
            args[args.index(str(fixture.pack_config))] = str(other_config)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                with self.assertRaisesRegex(ValueError, "public_video_v2|pack_config|logical"):
                    split_module.main(args)
            self.assertFalse(fixture.output_dir.exists())

    def test_formal_rejects_changed_config_role_instead_of_reallocating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            config = yaml.safe_load(fixture.pack_config.read_text(encoding="utf-8"))
            config["clips"][0]["usage"] = "val"
            fixture.pack_config.write_text(
                yaml.safe_dump(config, sort_keys=False),
                encoding="utf-8",
                newline="\n",
            )
            raw = fixture.pack_config.read_bytes()
            fixture.manifest["source_pack"]["config"].update(
                {"sha256": _sha256_bytes(raw), "size_bytes": len(raw)}
            )
            _refresh_manifest_envelope(fixture)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                with self.assertRaisesRegex(ValueError, "session/usage|mapping"):
                    split_module.main(fixture.cli())
            self.assertFalse(fixture.output_dir.exists())

    def test_formal_include_qualitative_counts_only_excluded_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp), include_qualitative=True)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())
            manifest_path = fixture.output_dir / "motion_samples_split_manifest.json"
            split_manifest = json.loads(manifest_path.read_bytes())
            self.assertEqual(
                split_manifest["count_closure"],
                {
                    "merged_row_count": 21,
                    "train_row_count": 2,
                    "val_row_count": 3,
                    "test_row_count": 11,
                    "excluded_row_count": 5,
                },
            )
            qualitative = next(
                item for item in split_manifest["sessions"] if item["usage"] == "qualitative_only"
            )
            self.assertEqual(
                (qualitative["input_row_count"], qualitative["excluded_row_count"]),
                (5, 5),
            )
            aggregate = b"".join(
                (fixture.output_dir / f"motion_samples_{role}.jsonl").read_bytes()
                for role in ("train", "val", "test")
            )
            self.assertNotIn(b"QUALITATIVE", aggregate)

    def test_formal_split_manifest_has_the_frozen_safe_schema_and_canonical_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())
            path = fixture.output_dir / "motion_samples_split_manifest.json"
            raw = path.read_bytes()
            payload = json.loads(raw)
            self.assertEqual(raw, _canonical_json_bytes(payload))
            self.assertEqual(
                set(payload),
                {
                    "artifact_kind",
                    "count_closure",
                    "data_manifest",
                    "include_qualitative",
                    "logical_root",
                    "outputs",
                    "pack_config",
                    "schema_version",
                    "sessions",
                    "source_merged",
                },
            )
            self.assertEqual(payload["data_manifest"], json.loads(fixture.build_envelope.read_bytes())["manifest"])
            self.assertEqual(set(payload["outputs"]), {"train", "val", "test"})
            for role, record in payload["outputs"].items():
                self.assertEqual(
                    set(record),
                    {"logical_path", "sha256", "size_bytes", "row_count", "schema", "usage"},
                )
                self.assertEqual(record["usage"], role)
            for item in payload["sessions"]:
                self.assertEqual(
                    set(item),
                    {
                        "session_id",
                        "usage",
                        "source_motion_samples",
                        "input_row_count",
                        "excluded_row_count",
                    },
                )
            serialized = json.dumps(payload, ensure_ascii=False)
            for forbidden in (str(fixture.root), ".staging-", "generated_at", '"summary"'):
                self.assertNotIn(forbidden, serialized)

    def test_formal_verify_rejects_synchronized_output_and_split_manifest_tampering(self) -> None:
        for tamper in ("one_byte", "swap_test_clip_order"):
            with self.subTest(tamper=tamper), tempfile.TemporaryDirectory() as tmp:
                fixture = _write_formal_fixture(Path(tmp))
                with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                    split_module.main(fixture.cli())
                test_path = fixture.output_dir / "motion_samples_test.jsonl"
                if tamper == "one_byte":
                    changed = b"X" + test_path.read_bytes()[1:]
                else:
                    changed = fixture.test_sources[1].read_bytes() + fixture.test_sources[0].read_bytes()
                test_path.write_bytes(changed)
                manifest_path = fixture.output_dir / "motion_samples_split_manifest.json"
                split_manifest = json.loads(manifest_path.read_bytes())
                split_manifest["outputs"]["test"].update(
                    {"sha256": _sha256_bytes(changed), "size_bytes": len(changed)}
                )
                _write_canonical_json(manifest_path, split_manifest)

                with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                    with self.assertRaisesRegex(ValueError, "authority|manifest|test|SHA-256"):
                        split_module.main(fixture.cli("--verify-existing"))

    def test_formal_build_and_verify_close_envelope_manifest_and_binary_toctou(self) -> None:
        for mode in ("build", "verify"):
            for victim in ("envelope", "manifest", "merged", "test_source"):
                with (
                    self.subTest(mode=mode, victim=victim),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    fixture = _write_formal_fixture(Path(tmp))
                    with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                        if mode == "verify":
                            split_module.main(fixture.cli())
                    target = {
                        "envelope": fixture.build_envelope,
                        "manifest": fixture.data_manifest,
                        "merged": fixture.merged,
                        "test_source": fixture.test_sources[0],
                    }[victim]
                    original_assert = split_module._assert_formal_context_unchanged

                    def mutate_then_assert(
                        context: dict[str, Any],
                        source_snapshots: list[tuple[Path, str, int]],
                    ) -> None:
                        target.write_bytes(target.read_bytes() + b"X")
                        original_assert(context, source_snapshots)

                    with (
                        patch.object(split_module, "PROJECT_ROOT", fixture.root),
                        patch.object(
                            split_module,
                            "_assert_formal_context_unchanged",
                            side_effect=mutate_then_assert,
                        ),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "changed|snapshot|input"):
                            split_module.main(
                                fixture.cli(*(("--verify-existing",) if mode == "verify" else ()))
                            )
                    if mode == "build":
                        self.assertFalse(fixture.output_dir.exists())
                        self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_default_build_refuses_existing_target_before_any_motion_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())
            before = _tree_mtimes(fixture.output_dir)
            with patch.object(
                split_module,
                "_load_manifest_authority",
                side_effect=AssertionError("authority/motion read reached after existing target"),
            ) as authority_probe, patch.object(split_module, "PROJECT_ROOT", fixture.root):
                with self.assertRaisesRegex(FileExistsError, "already exists"):
                    split_module.main(fixture.cli())
            authority_probe.assert_not_called()
            self.assertEqual(_tree_mtimes(fixture.output_dir), before)

    def test_formal_verify_is_read_only_and_preserves_every_split_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())
            before = _tree_mtimes(fixture.output_dir)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                result = split_module.main(fixture.cli("--verify-existing"))
            self.assertTrue(result["verified_existing"])
            self.assertEqual(_tree_mtimes(fixture.output_dir), before)
            self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_target_race_preserves_foreign_target_and_cleans_owned_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            real_rename = os.rename

            def create_target_then_fail(source: object, destination: object) -> None:
                destination_path = Path(destination)
                destination_path.mkdir()
                (destination_path / "foreign.txt").write_text("foreign", encoding="utf-8")
                real_rename(source, destination)

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(split_module.os, "rename", side_effect=create_target_then_fail),
            ):
                with self.assertRaises((FileExistsError, OSError)):
                    split_module.main(fixture.cli())
            self.assertEqual(
                (fixture.output_dir / "foreign.txt").read_text(encoding="utf-8"),
                "foreign",
            )
            self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_failure_never_removes_foreign_or_replacement_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            foreign = fixture.pack_root / ".splits.staging-foreign"
            foreign.mkdir()
            (foreign / "foreign.txt").write_text("foreign", encoding="utf-8")
            original_assert = split_module._assert_formal_context_unchanged

            def replace_owned_then_fail(
                context: dict[str, Any],
                source_snapshots: list[tuple[Path, str, int]],
            ) -> None:
                owned = next(
                    path
                    for path in fixture.pack_root.glob(".splits.staging-*")
                    if path != foreign
                )
                import shutil

                shutil.rmtree(owned)
                owned.mkdir()
                (owned / "replacement.txt").write_text("replacement", encoding="utf-8")
                original_assert(context, source_snapshots)
                raise RuntimeError("after foreign replacement")

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_assert_formal_context_unchanged",
                    side_effect=replace_owned_then_fail,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "foreign replacement"):
                    split_module.main(fixture.cli())
            self.assertEqual((foreign / "foreign.txt").read_text(encoding="utf-8"), "foreign")
            replacements = [
                path
                for path in fixture.pack_root.glob(".splits.staging-*")
                if path != foreign
            ]
            self.assertEqual(len(replacements), 1)
            self.assertEqual(
                (replacements[0] / "replacement.txt").read_text(encoding="utf-8"),
                "replacement",
            )
            self.assertFalse(fixture.output_dir.exists())

    def test_formal_verify_with_run_pair_writes_only_exact_safe_audit_component(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            run_root = fixture.root / "runs" / "run_a"
            run_root.mkdir(parents=True)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())
            before = _tree_mtimes(fixture.output_dir)
            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                _OpaqueAccessGuard(fixture),
            ):
                split_module.main(
                    fixture.cli(
                        "--verify-existing",
                        "--run-id",
                        "run_a",
                        "--output-root",
                        str(fixture.root / "runs"),
                    )
                )
            self.assertEqual(_tree_mtimes(fixture.output_dir), before)
            component = run_root / "formal_split_audit"
            self.assertEqual(
                {path.name for path in component.iterdir()},
                {"split_audit.json", "run_envelope.json"},
            )
            audit_raw = (component / "split_audit.json").read_bytes()
            audit = json.loads(audit_raw)
            split_manifest_raw = (
                fixture.output_dir / "motion_samples_split_manifest.json"
            ).read_bytes()
            split_manifest = json.loads(split_manifest_raw)
            self.assertEqual(audit_raw, _canonical_json_bytes(audit))
            self.assertEqual(
                set(audit),
                {
                    "artifact_kind",
                    "count_closure",
                    "data_manifest",
                    "schema_version",
                    "split_manifest",
                    "status",
                    "test_policy",
                    "verified_outputs",
                },
            )
            self.assertEqual(
                audit["test_policy"],
                {
                    "mode": "bounded_binary_structural_only",
                    "row_count_authority": "data_manifest.clips[].motion_samples.row_count",
                    "rows_decoded": False,
                },
            )
            self.assertEqual(audit["verified_outputs"]["test"]["row_count"], 11)
            self.assertEqual(audit["artifact_kind"], "formal_split_audit")
            self.assertIs(type(audit["schema_version"]), int)
            self.assertEqual(audit["schema_version"], 1)
            self.assertEqual(audit["status"], "pass")
            self.assertEqual(audit["data_manifest"], split_manifest["data_manifest"])
            self.assertEqual(audit["count_closure"], split_manifest["count_closure"])
            self.assertEqual(audit["verified_outputs"], split_manifest["outputs"])
            self.assertEqual(set(audit["verified_outputs"]), {"train", "val", "test"})
            for role, record in audit["verified_outputs"].items():
                self.assertEqual(
                    set(record),
                    {"logical_path", "sha256", "size_bytes", "row_count", "schema", "usage"},
                )
                self.assertEqual(record["usage"], role)
            self.assertEqual(
                audit["split_manifest"],
                {
                    "logical_path": "splits/motion_samples_split_manifest.json",
                    "sha256": _sha256_bytes(split_manifest_raw),
                    "size_bytes": len(split_manifest_raw),
                    "row_count": 1,
                    "schema": "idsafe_motion_samples_split_manifest_v1",
                },
            )
            envelope_raw = (component / "run_envelope.json").read_bytes()
            envelope = json.loads(envelope_raw)
            self.assertEqual(envelope_raw, _canonical_json_bytes(envelope))
            self.assertEqual(
                set(envelope),
                {"artifact_kind", "audit", "component", "run_id", "schema_version", "status"},
            )
            self.assertEqual(envelope["artifact_kind"], "formal_split_audit_run_envelope")
            self.assertEqual(envelope["component"], "formal_split_audit")
            self.assertEqual(envelope["run_id"], "run_a")
            self.assertIs(type(envelope["schema_version"]), int)
            self.assertEqual(envelope["schema_version"], 1)
            self.assertEqual(envelope["status"], "pass")
            self.assertEqual(
                envelope["audit"],
                {
                    "logical_path": "formal_split_audit/split_audit.json",
                    "sha256": _sha256_bytes(audit_raw),
                    "size_bytes": len(audit_raw),
                    "row_count": 1,
                    "schema": "formal_split_audit_v1",
                },
            )
            serialized = json.dumps(audit, ensure_ascii=False)
            for forbidden in (str(fixture.root), "run_a", "generated_at", "summary", "class_counts"):
                self.assertNotIn(forbidden, serialized)

    def test_formal_audit_flags_require_verify_and_an_exclusive_nonoverlapping_component(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            run_root = fixture.root / "runs" / "run_a"
            run_root.mkdir(parents=True)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())
            cases = (
                ("run_only", ["--verify-existing", "--run-id", "run_a"]),
                (
                    "root_only",
                    ["--verify-existing", "--output-root", str(fixture.root / "runs")],
                ),
                (
                    "build_pair",
                    ["--run-id", "run_a", "--output-root", str(fixture.root / "runs")],
                ),
                (
                    "path_run_id",
                    [
                        "--verify-existing",
                        "--run-id",
                        "../escape",
                        "--output-root",
                        str(fixture.root / "runs"),
                    ],
                ),
                (
                    "overlap_pack",
                    [
                        "--verify-existing",
                        "--run-id",
                        "run_a",
                        "--output-root",
                        str(fixture.pack_root),
                    ],
                ),
            )
            for label, extra in cases:
                with self.subTest(label=label), patch.object(
                    split_module, "PROJECT_ROOT", fixture.root
                ):
                    with self.assertRaises((SystemExit, ValueError, FileExistsError)):
                        split_module.main(fixture.cli(*extra))

            component = run_root / "formal_split_audit"
            component.mkdir()
            (component / "foreign.txt").write_text("foreign", encoding="utf-8")
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                with self.assertRaisesRegex(FileExistsError, "component|exists|audit"):
                    split_module.main(
                        fixture.cli(
                            "--verify-existing",
                            "--run-id",
                            "run_a",
                            "--output-root",
                            str(fixture.root / "runs"),
                        )
                    )
            self.assertEqual(
                (component / "foreign.txt").read_text(encoding="utf-8"),
                "foreign",
            )

    def test_formal_audit_rejects_run_root_replacement_after_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            run_root = fixture.root / "runs" / "run_a"
            run_root.mkdir(parents=True)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())
            original_publish = split_module._publish_formal_split_audit

            def replace_run_root_then_publish(*args: object, **kwargs: object) -> Path:
                run_root.rmdir()
                run_root.mkdir()
                (run_root / "foreign.txt").write_text("foreign", encoding="utf-8")
                return original_publish(*args, **kwargs)

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_publish_formal_split_audit",
                    side_effect=replace_run_root_then_publish,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "run root|changed|identity"):
                    split_module.main(
                        fixture.cli(
                            "--verify-existing",
                            "--run-id",
                            "run_a",
                            "--output-root",
                            str(fixture.root / "runs"),
                        )
                    )
            self.assertEqual(
                (run_root / "foreign.txt").read_text(encoding="utf-8"),
                "foreign",
            )
            self.assertFalse((run_root / "formal_split_audit").exists())

    def test_portable_path_components_reject_windows_devices_and_characters(self) -> None:
        bad_components = (
            "CON",
            "nul.txt",
            "a:b",
            "question?",
            "star*",
            "trailing.",
            "control\x01",
        )
        for value in bad_components:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "portable"):
                split_module._portable_component(value, label="portable fixture")
        bad_logical_paths = (
            "clips/CON/motion_samples.jsonl",
            "clips/a:b/motion_samples.jsonl",
            "clips/trailing./motion_samples.jsonl",
        )
        for value in bad_logical_paths:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "portable"):
                split_module._portable_logical_path(value, label="portable fixture")

    def test_formal_rejects_explicit_legacy_ratio_and_seed_flags(self) -> None:
        explicit_allocation_flags = (
            ("--seed", "42"),
            ("--seed=42",),
            ("--val-ratio", "0.15"),
            ("--val-ratio=0.15",),
            ("--test-ratio", "0.15"),
            ("--test-ratio=0.15",),
        )
        for extra in explicit_allocation_flags:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                fixture = _write_formal_fixture(Path(tmp))
                with patch.object(
                    split_module,
                    "_load_manifest_authority",
                    side_effect=AssertionError("formal authority reached after rejected flag"),
                ) as authority_probe:
                    with self.assertRaises(SystemExit):
                        split_module.main(fixture.cli(*extra))
                authority_probe.assert_not_called()
                self.assertFalse(fixture.output_dir.exists())

    def test_formal_audit_path_is_preflighted_before_opaque_motion_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())
            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_validate_merged_input",
                    side_effect=AssertionError("opaque merged input reached before audit preflight"),
                ) as merged_probe,
            ):
                with self.assertRaisesRegex(ValueError, "audit|overlap|pack"):
                    split_module.main(
                        fixture.cli(
                            "--verify-existing",
                            "--run-id",
                            "run_a",
                            "--output-root",
                            str(fixture.pack_root),
                        )
                    )
            merged_probe.assert_not_called()

    def test_formal_manifest_clips_require_canonical_order_and_nested_types(self) -> None:
        mutations = {
            "out_of_order": lambda manifest: manifest["clips"].__setitem__(
                slice(0, 2),
                [manifest["clips"][1], manifest["clips"][0]],
            ),
            "clips_mapping": lambda manifest: manifest.__setitem__("clips", {}),
            "scene_tags_mapping": lambda manifest: manifest["clips"][0].__setitem__(
                "scene_tags", {}
            ),
            "scene_tag_bool": lambda manifest: manifest["clips"][0].__setitem__(
                "scene_tags", [True]
            ),
            "tracker_contract_list": lambda manifest: manifest["clips"][0].__setitem__(
                "tracker_contract", []
            ),
            "parameters_list": lambda manifest: manifest["clips"][0].__setitem__(
                "parameters", []
            ),
            "status_bool": lambda manifest: manifest["clips"][0].__setitem__(
                "status", True
            ),
            "frames_extra": lambda manifest: manifest["clips"][0]["frames"].__setitem__(
                "extra", 1
            ),
            "diagnostics_row_bool": lambda manifest: manifest["clips"][0][
                "track_diagnostics"
            ].__setitem__("row_count", True),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                fixture = _write_formal_fixture(Path(tmp))
                mutate(fixture.manifest)
                _refresh_manifest_envelope(fixture)
                with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                    with self.assertRaisesRegex(
                        ValueError,
                        "clip|order|scene_tags|tracker_contract|parameters|status|frames|diagnostics|list",
                    ):
                        split_module.main(fixture.cli())
                self.assertFalse(fixture.output_dir.exists())

    def test_formal_rejects_reparse_ancestors_and_pack_object_links(self) -> None:
        for mode in (
            "pack_root_ancestor",
            "project_config_parent",
            "pack_object_parent",
            "audit_output_ancestor",
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                fixture = _write_formal_fixture(Path(tmp) / "real_project")
                args = fixture.cli()
                if mode == "pack_root_ancestor":
                    tagged = fixture.root / "datasets"
                elif mode == "project_config_parent":
                    tagged = fixture.root / "configs"
                elif mode == "pack_object_parent":
                    tagged = fixture.test_sources[0].parent
                else:
                    with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                        split_module.main(fixture.cli())
                    output_root = fixture.root / "audit_parent" / "runs"
                    (output_root / "run_a").mkdir(parents=True)
                    tagged = output_root.parent
                    args = fixture.cli(
                        "--verify-existing",
                        "--run-id",
                        "run_a",
                        "--output-root",
                        str(output_root),
                    )
                real_stat = os.stat

                def synthesize_reparse(
                    path: object,
                    *stat_args: object,
                    **stat_kwargs: object,
                ) -> object:
                    result = real_stat(path, *stat_args, **stat_kwargs)
                    if split_module._same_lexical_path(Path(path), tagged):
                        return _SyntheticReparseStat(result)
                    return result

                with (
                    patch.object(split_module, "PROJECT_ROOT", fixture.root),
                    patch.object(split_module.os, "stat", side_effect=synthesize_reparse),
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        "plain|link|reparse|directory|ancestor|project",
                    ):
                        split_module.main(args)
                if mode != "audit_output_ancestor":
                    self.assertFalse(fixture.output_dir.exists())
                self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_audit_rechecks_component_identity_between_exclusive_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            run_root = fixture.root / "runs" / "run_a"
            run_root.mkdir(parents=True)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())
            audit_checks = 0

            def replace_component_during_checkpoint(
                path: Path,
                expected: tuple[int, int],
                *,
                label: str,
            ) -> None:
                nonlocal audit_checks
                if label == "formal split audit component":
                    audit_checks += 1
                    if audit_checks == 3:
                        import shutil

                        shutil.rmtree(path)
                        path.mkdir()
                        (path / "foreign.txt").write_text("foreign", encoding="utf-8")
                if not split_module._same_directory_identity(path, expected):
                    raise RuntimeError(f"{label} identity changed")

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_assert_owned_directory",
                    side_effect=replace_component_during_checkpoint,
                    create=True,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "component|identity|changed"):
                    split_module.main(
                        fixture.cli(
                            "--verify-existing",
                            "--run-id",
                            "run_a",
                            "--output-root",
                            str(fixture.root / "runs"),
                        )
                    )
            component = run_root / "formal_split_audit"
            self.assertEqual(
                (component / "foreign.txt").read_text(encoding="utf-8"),
                "foreign",
            )
            self.assertFalse((component / "run_envelope.json").exists())

    def test_formal_staging_rechecks_identity_after_marker_before_output_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            staging_checks = 0

            def replace_staging_during_checkpoint(
                path: Path,
                expected: tuple[int, int],
                *,
                label: str,
            ) -> None:
                nonlocal staging_checks
                if label == "owned split staging":
                    staging_checks += 1
                    if staging_checks == 3:
                        import shutil

                        shutil.rmtree(path)
                        path.mkdir()
                        (path / "foreign.txt").write_text("foreign", encoding="utf-8")
                if not split_module._same_directory_identity(path, expected):
                    raise RuntimeError(f"{label} identity changed")

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_assert_owned_directory",
                    side_effect=replace_staging_during_checkpoint,
                    create=True,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "staging|identity|changed"):
                    split_module.main(fixture.cli())
            self.assertFalse(fixture.output_dir.exists())
            replacements = list(fixture.pack_root.glob(".splits.staging-*"))
            self.assertEqual(len(replacements), 1)
            self.assertEqual(
                (replacements[0] / "foreign.txt").read_text(encoding="utf-8"),
                "foreign",
            )

    def test_idsafe_training_config_is_exactly_blind_to_test(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        historical_path = (
            project_root
            / "configs"
            / "target_domain_finetune_public_v2_bytetrack_session_split.yaml"
        )
        idsafe_path = (
            project_root
            / "configs"
            / "target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml"
        )
        historical = yaml.safe_load(historical_path.read_text(encoding="utf-8"))
        raw = idsafe_path.read_text(encoding="utf-8")
        payload = yaml.safe_load(raw)
        self.assertEqual(payload["project_name"], "i_predictor_public_video_v2_bytetrack_idsafe_v2")
        self.assertEqual(payload["seed"], historical["seed"])
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["model"], historical["model"])
        self.assertEqual(payload["train"], historical["train"])
        self.assertEqual(payload["train"]["epochs"], 6)
        self.assertEqual(
            set(payload["data"]),
            {
                "train_samples_path",
                "val_samples_path",
                "split_manifest",
                "data_version_manifest",
                "pack_config",
            },
        )
        pack_root = "./datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2"
        self.assertEqual(
            payload["data"],
            {
                "train_samples_path": f"{pack_root}/splits/motion_samples_train.jsonl",
                "val_samples_path": f"{pack_root}/splits/motion_samples_val.jsonl",
                "split_manifest": f"{pack_root}/splits/motion_samples_split_manifest.json",
                "data_version_manifest": f"{pack_root}/manifest.json",
                "pack_config": "./configs/public_video_v2.yaml",
            },
        )
        self.assertIn("--reinit-schedule", raw)
        self.assertIn("resume_from", payload["train"])
        forbidden_key_tokens = ("test", "metric", "threshold")

        def iter_keys(value: object) -> list[str]:
            if type(value) is dict:
                return [
                    str(key)
                    for key, child in value.items()
                    for key in [key]
                ] + [nested for child in value.values() for nested in iter_keys(child)]
            if type(value) is list:
                return [nested for child in value for nested in iter_keys(child)]
            return []

        lowered_keys = [key.lower() for key in iter_keys(payload)]
        for token in forbidden_key_tokens:
            self.assertFalse(
                any(token in key for key in lowered_keys),
                f"idsafe training config must not contain a {token!r} key",
            )

    def test_formal_build_rejects_extra_owned_staging_entries_before_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            original_assert = split_module._assert_formal_context_unchanged

            def add_extra_then_assert(
                context: dict[str, Any],
                source_snapshots: list[tuple[Path, str, int]],
            ) -> None:
                staging = next(fixture.pack_root.glob(".splits.staging-*"))
                (staging / "unexpected.bin").write_bytes(b"unexpected")
                original_assert(context, source_snapshots)

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_assert_formal_context_unchanged",
                    side_effect=add_extra_then_assert,
                ),
            ):
                with self.assertRaisesRegex(ValueError, "inventory|unexpected|staging"):
                    split_module.main(fixture.cli())
            self.assertFalse(fixture.output_dir.exists())
            self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_audit_failure_or_terminal_drift_leaves_no_component(self) -> None:
        for mode in ("run_envelope_write_failure", "terminal_manifest_drift"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                fixture = _write_formal_fixture(Path(tmp))
                run_root = fixture.root / "runs" / "run_a"
                run_root.mkdir(parents=True)
                with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                    split_module.main(fixture.cli())
                before = _tree_mtimes(fixture.output_dir)
                with ExitStack() as stack:
                    stack.enter_context(patch.object(split_module, "PROJECT_ROOT", fixture.root))
                    if mode == "run_envelope_write_failure":
                        real_write = split_module._write_exclusive_bytes

                        def fail_run_envelope(path: Path, raw: bytes) -> None:
                            if path.name == "run_envelope.json":
                                raise OSError("injected run envelope write failure")
                            real_write(path, raw)

                        stack.enter_context(
                            patch.object(
                                split_module,
                                "_write_exclusive_bytes",
                                side_effect=fail_run_envelope,
                            )
                        )
                        expected_exception: type[BaseException] = OSError
                    else:
                        original_assert = split_module._assert_formal_context_unchanged

                        def drift_then_assert(
                            context: dict[str, Any],
                            snapshots: list[tuple[Path, str, int]],
                        ) -> None:
                            fixture.data_manifest.write_bytes(
                                fixture.data_manifest.read_bytes() + b"X"
                            )
                            original_assert(context, snapshots)

                        stack.enter_context(
                            patch.object(
                                split_module,
                                "_assert_formal_context_unchanged",
                                side_effect=drift_then_assert,
                            )
                        )
                        expected_exception = RuntimeError
                    with self.assertRaises(expected_exception):
                        split_module.main(
                            fixture.cli(
                                "--verify-existing",
                                "--run-id",
                                "run_a",
                                "--output-root",
                                str(fixture.root / "runs"),
                            )
                        )
                self.assertFalse((run_root / "formal_split_audit").exists())
                self.assertEqual(_tree_mtimes(fixture.output_dir), before)

    def test_formal_build_rehashes_staged_outputs_before_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            original_assert = split_module._assert_formal_context_unchanged

            def tamper_after_terminal_input_check(
                context: dict[str, Any],
                snapshots: list[tuple[Path, str, int]],
            ) -> None:
                original_assert(context, snapshots)
                staging = next(fixture.pack_root.glob(".splits.staging-*"))
                (staging / "motion_samples_test.jsonl").write_bytes(b"tampered-test")

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_assert_formal_context_unchanged",
                    side_effect=tamper_after_terminal_input_check,
                ),
            ):
                with self.assertRaisesRegex(
                    (ValueError, RuntimeError),
                    "staged|test|SHA-256|size|bytes",
                ):
                    split_module.main(fixture.cli())
            self.assertFalse(fixture.output_dir.exists())
            self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_build_rehash_is_after_final_inventory_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            original_inventory = split_module._assert_owned_staging_inventory
            calls = 0

            def tamper_after_final_inventory(
                staging: Path,
                identity: tuple[int, int],
            ) -> None:
                nonlocal calls
                original_inventory(staging, identity)
                calls += 1
                if calls == 1:
                    (staging / "motion_samples_test.jsonl").write_bytes(
                        b"tampered-after-inventory"
                    )

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_assert_owned_staging_inventory",
                    side_effect=tamper_after_final_inventory,
                ),
            ):
                with self.assertRaisesRegex(
                    (ValueError, RuntimeError),
                    "test|binary|snapshot|changed|size",
                ):
                    split_module.main(fixture.cli())
            self.assertEqual(calls, 1)
            self.assertFalse(fixture.output_dir.exists())
            self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_audit_rehashes_actual_files_after_exclusive_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            run_root = fixture.root / "runs" / "run_a"
            run_root.mkdir(parents=True)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())

            original_assert = split_module._assert_owned_directory
            mutated = False

            def tamper_audit_after_first_write(
                path: Path,
                expected: tuple[int, int],
                *,
                label: str,
            ) -> None:
                nonlocal mutated
                original_assert(path, expected, label=label)
                audit = path / "split_audit.json"
                if (
                    label == "formal split audit component"
                    and audit.exists()
                    and not mutated
                ):
                    audit.write_bytes(b"tampered-audit")
                    mutated = True

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_assert_owned_directory",
                    side_effect=tamper_audit_after_first_write,
                ),
            ):
                with self.assertRaisesRegex(
                    (ValueError, RuntimeError),
                    "audit|snapshot|bytes|SHA-256|size",
                ):
                    split_module.main(
                        fixture.cli(
                            "--verify-existing",
                            "--run-id",
                            "run_a",
                            "--output-root",
                            str(fixture.root / "runs"),
                        )
                    )
            self.assertTrue(mutated)
            self.assertFalse((run_root / "formal_split_audit").exists())

    def test_formal_audit_has_no_mutating_callback_after_terminal_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            run_root = fixture.root / "runs" / "run_a"
            run_root.mkdir(parents=True)
            with patch.object(split_module, "PROJECT_ROOT", fixture.root):
                split_module.main(fixture.cli())

            original_assert = split_module._assert_owned_directory
            both_file_checks = 0
            mutated = False

            def tamper_on_second_post_write_directory_check(
                path: Path,
                expected: tuple[int, int],
                *,
                label: str,
            ) -> None:
                nonlocal both_file_checks, mutated
                original_assert(path, expected, label=label)
                if label != "formal split audit component":
                    return
                audit = path / "split_audit.json"
                envelope = path / "run_envelope.json"
                if audit.exists() and envelope.exists():
                    both_file_checks += 1
                    if both_file_checks == 2:
                        audit.write_bytes(b"tampered-after-terminal-check")
                        mutated = True

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(
                    split_module,
                    "_assert_owned_directory",
                    side_effect=tamper_on_second_post_write_directory_check,
                ),
            ):
                with self.assertRaisesRegex(
                    (ValueError, RuntimeError),
                    "audit|snapshot|changed|identity",
                ):
                    split_module.main(
                        fixture.cli(
                            "--verify-existing",
                            "--run-id",
                            "run_a",
                            "--output-root",
                            str(fixture.root / "runs"),
                        )
                    )
            self.assertTrue(mutated)
            self.assertFalse((run_root / "formal_split_audit").exists())

    def test_formal_terminal_snapshot_binds_open_fd_to_path_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            decoy = fixture.root / "same_bytes_different_inode.json"
            decoy.write_bytes(fixture.data_manifest.read_bytes())
            original_assert = split_module._assert_formal_context_unchanged
            real_open = builtins.open
            terminal = False

            def swap_open_restore(
                file: object,
                mode: str = "r",
                *args: object,
                **kwargs: object,
            ) -> object:
                if (
                    terminal
                    and mode == "rb"
                    and split_module._same_lexical_path(Path(file), fixture.data_manifest)
                ):
                    return real_open(decoy, mode, *args, **kwargs)
                return real_open(file, mode, *args, **kwargs)

            def activate_swap_then_assert(
                context: dict[str, Any],
                snapshots: list[tuple[Path, str, int]],
            ) -> None:
                nonlocal terminal
                terminal = True
                original_assert(context, snapshots)

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch("builtins.open", side_effect=swap_open_restore),
                patch.object(
                    split_module,
                    "_assert_formal_context_unchanged",
                    side_effect=activate_swap_then_assert,
                ),
            ):
                with self.assertRaisesRegex(
                    (ValueError, RuntimeError),
                    "identity|descriptor|opened|snapshot",
                ):
                    split_module.main(fixture.cli())
            self.assertFalse(fixture.output_dir.exists())
            self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_formal_terminal_snapshot_rejects_reparse_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_formal_fixture(Path(tmp))
            original_assert = split_module._assert_formal_context_unchanged
            real_stat = os.stat
            terminal = False

            def synthesize_terminal_reparse(
                path: object,
                *stat_args: object,
                **stat_kwargs: object,
            ) -> object:
                result = real_stat(path, *stat_args, **stat_kwargs)
                if terminal and split_module._same_lexical_path(
                    Path(path), fixture.data_manifest
                ):
                    return _SyntheticReparseStat(result)
                return result

            def activate_reparse_then_assert(
                context: dict[str, Any],
                snapshots: list[tuple[Path, str, int]],
            ) -> None:
                nonlocal terminal
                terminal = True
                original_assert(context, snapshots)

            with (
                patch.object(split_module, "PROJECT_ROOT", fixture.root),
                patch.object(split_module.os, "stat", side_effect=synthesize_terminal_reparse),
                patch.object(
                    split_module,
                    "_assert_formal_context_unchanged",
                    side_effect=activate_reparse_then_assert,
                ),
            ):
                with self.assertRaisesRegex(
                    (ValueError, RuntimeError),
                    "plain|reparse|ancestor|snapshot",
                ):
                    split_module.main(fixture.cli())
            self.assertFalse(fixture.output_dir.exists())
            self.assertEqual(list(fixture.pack_root.glob(".splits.staging-*")), [])

    def test_legacy_split_behavior_remains_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "motion_samples.jsonl"
            rows = [
                {"session_id": "session_b", "history": [], "future": []},
                {"session_id": "session_a", "history": [], "future": []},
            ]
            source.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
                newline="\n",
            )
            output = root / "legacy_splits"
            result = split_module.main(
                [
                    "--input",
                    str(source),
                    "--output-dir",
                    str(output),
                    "--val-ratio",
                    "0",
                    "--test-ratio",
                    "0",
                    "--seed",
                    "7",
                    "--prefix",
                    "legacy_samples",
                ]
            )
            self.assertEqual(result["counts"], {"train": 2, "val": 0, "test": 0})
            self.assertEqual(
                [
                    json.loads(line)
                    for line in (output / "legacy_samples_train.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ],
                rows,
            )
            manifest = json.loads((output / "legacy_samples_split_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["seed"], 7)
            self.assertEqual(manifest["val_ratio"], 0.0)
            self.assertEqual(manifest["test_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
