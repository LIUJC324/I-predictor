from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import sys
from copy import deepcopy
from datetime import datetime
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the i-predictor motion predictor.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default_motion_predictor.yaml")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional checkpoint path (best.pt or last.pt) to resume training from.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override train.device in config, e.g. auto/cpu/cuda/cuda:0.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override total train.epochs in config.",
    )
    parser.add_argument(
        "--reinit-schedule",
        action="store_true",
        help=(
            "After loading --resume-from weights, start at epoch 1 for this run's epoch budget "
            "(fresh optimizer; use for finetune when checkpoint epoch would otherwise skip early epochs)."
        ),
    )
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--lineage-decision", type=Path, default=None)
    parser.add_argument(
        "--require-clean-source",
        action="store_true",
        help="Require a clean committed source revision for formal candidate training.",
    )
    return parser.parse_args()


def load_config(path: Path) -> Dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("train_motion_predictor.py requires PyYAML to read YAML configs.") from exc
    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_EMPTY_DIRTY_SHA256 = hashlib.sha256(b"[]\n").hexdigest()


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


def _strict_json(raw: bytes, *, label: str, canonical: bool = False) -> object:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid {label}: {exc}") from exc

    def reject_nonfinite(item: object) -> None:
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"{label} contains a non-finite number")
        if type(item) is list:
            for child in item:
                reject_nonfinite(child)
        elif type(item) is dict:
            for child in item.values():
                reject_nonfinite(child)

    reject_nonfinite(value)
    if canonical and _canonical_json_bytes(value) != raw:
        raise ValueError(f"{label} is not canonical JSON")
    return value


def _strict_yaml(raw: bytes, *, label: str) -> dict[str, object]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("formal training requires PyYAML") from exc

    class UniqueSafeLoader(yaml.SafeLoader):
        pass

    def unique_mapping(
        loader: yaml.SafeLoader,
        node: yaml.nodes.MappingNode,
        deep: bool = False,
    ) -> dict[object, object]:
        result: dict[object, object] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"{label} contains duplicate YAML key: {key!r}")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    UniqueSafeLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        unique_mapping,
    )
    try:
        value = yaml.load(raw.decode("utf-8"), Loader=UniqueSafeLoader)
    except (UnicodeDecodeError, yaml.YAMLError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid {label}: {exc}") from exc
    if type(value) is not dict:
        raise ValueError(f"{label} must decode to an object")
    return dict(value)


def _sha256(value: object, *, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _exact_int(value: object, *, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an exact integer >= {minimum}")
    return value


def _project_path(path: Path | str, *, project_root: Path, label: str) -> tuple[Path, str]:
    candidate = Path(path)
    absolute = Path(os.path.abspath(candidate if candidate.is_absolute() else project_root / candidate))
    try:
        relative = absolute.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{label} must stay under PROJECT_ROOT") from exc
    logical = relative.as_posix()
    if not logical or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"{label} is not a portable project-relative path")
    return absolute, logical


def _require_plain_input(path: Path, *, label: str) -> None:
    from src.prediction.idsafe_control_plane import _plain_file_ancestry

    _plain_file_ancestry(path, label=label)


def _digest_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _record_for_file(
    path: Path,
    *,
    logical_path: str,
    schema: str,
    row_count: int = 1,
) -> dict[str, object]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return {
        "logical_path": logical_path,
        "row_count": row_count,
        "schema": schema,
        "sha256": digest.hexdigest(),
        "size_bytes": size,
    }


def _verify_record(
    actual: dict[str, object],
    expected: object,
    *,
    label: str,
    usage: str | None = None,
) -> None:
    if type(expected) is not dict:
        raise ValueError(f"{label} record must be an object")
    keys = {"logical_path", "row_count", "schema", "sha256", "size_bytes"}
    if usage is not None:
        keys.add("usage")
    if set(expected) != keys:
        raise ValueError(f"{label} record keys mismatch")
    _sha256(expected["sha256"], label=f"{label}.sha256")
    _exact_int(expected["row_count"], label=f"{label}.row_count")
    _exact_int(expected["size_bytes"], label=f"{label}.size_bytes")
    if usage is not None and expected["usage"] != usage:
        raise ValueError(f"{label}.usage mismatch")
    for key in ("logical_path", "sha256", "size_bytes", "row_count", "schema"):
        if actual[key] != expected[key]:
            raise ValueError(f"{label} {key} mismatch")


def _summarize_split(path: Path, *, expected: object, usage: str) -> dict[str, object]:
    if type(expected) is not dict:
        raise ValueError(f"{usage} split record must be an object")
    digest = hashlib.sha256()
    size = 0
    rows = 0
    sessions: set[str] = set()
    with path.open("rb") as fp:
        for line_number, raw_line in enumerate(fp, start=1):
            digest.update(raw_line)
            size += len(raw_line)
            if raw_line in {b"", b"\n"} or not raw_line.endswith(b"\n"):
                raise ValueError(f"{usage} row {line_number} is not valid JSONL")
            row = _strict_json(raw_line, label=f"{usage} row {line_number}")
            if type(row) is not dict:
                raise ValueError(f"{usage} row {line_number} must be an object")
            session_id = row.get("session_id")
            if type(session_id) is not str or not session_id.strip():
                raise ValueError(f"{usage} row {line_number} has no session_id")
            sessions.add(session_id)
            rows += 1
    actual = {
        "logical_path": expected.get("logical_path"),
        "row_count": rows,
        "schema": "motion_prediction_samples_jsonl_v1",
        "sha256": digest.hexdigest(),
        "size_bytes": size,
    }
    _verify_record(actual, expected, label=f"{usage} split", usage=usage)
    return {**dict(expected), "session_ids": sorted(sessions)}


def _capture_git_state(project_root: Path) -> dict[str, object]:
    from src.prediction.idsafe_control_plane import _git_state

    return _git_state(project_root)


def _dependency_versions() -> dict[str, object]:
    torch = ensure_torch()

    def required(distribution: str) -> str:
        try:
            value = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"required dependency version unavailable: {distribution}") from exc
        if not value:
            raise RuntimeError(f"required dependency version unavailable: {distribution}")
        return value

    cudnn_version = torch.backends.cudnn.version()
    return {
        "cuda": str(torch.version.cuda) if torch.version.cuda is not None else "not_available",
        "cudnn": str(cudnn_version) if cudnn_version is not None else "not_available",
        "lap": required("lap"),
        "numpy": required("numpy"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pyyaml": required("PyYAML"),
        "torch": str(torch.__version__),
        "ultralytics": required("ultralytics"),
    }


class FormalTrainingPlan:
    __slots__ = (
        "bound_inputs",
        "component_dir",
        "effective_config",
        "input_provenance",
        "input_provenance_raw",
        "lineage_transition",
        "resume_path",
        "source_git_state",
    )

    def __init__(
        self,
        *,
        bound_inputs: tuple[tuple[Path, str, int], ...],
        component_dir: Path,
        effective_config: dict[str, object],
        input_provenance: dict[str, object],
        input_provenance_raw: bytes,
        lineage_transition: dict[str, str],
        resume_path: Path | None,
        source_git_state: dict[str, object],
    ) -> None:
        self.bound_inputs = bound_inputs
        self.component_dir = component_dir
        self.effective_config = effective_config
        self.input_provenance = input_provenance
        self.input_provenance_raw = input_provenance_raw
        self.lineage_transition = lineage_transition
        self.resume_path = resume_path
        self.source_git_state = source_git_state


def _formal_arguments(args: argparse.Namespace) -> bool:
    values = (
        getattr(args, "run_id", None),
        getattr(args, "output_root", None),
        getattr(args, "lineage_decision", None),
        bool(getattr(args, "require_clean_source", False)),
    )
    present = [values[0] is not None, values[1] is not None, values[2] is not None, values[3]]
    if any(present) and not all(present):
        raise ValueError(
            "formal training requires --run-id, --output-root, --lineage-decision and --require-clean-source together"
        )
    return all(present)


def prepare_formal_training(
    *,
    args: argparse.Namespace,
    cfg: dict[str, object],
    config_raw: bytes,
) -> FormalTrainingPlan:
    """Authenticate formal inputs without opening the test JSONL."""

    if not _formal_arguments(args):
        raise ValueError("prepare_formal_training requires formal CLI arguments")
    project_root = Path(os.path.abspath(PROJECT_ROOT))
    run_id = args.run_id
    if type(run_id) is not str or _RUN_ID_RE.fullmatch(run_id) is None or run_id in {".", ".."}:
        raise ValueError("run_id is not portable")
    output_root, _ = _project_path(args.output_root, project_root=project_root, label="output_root")
    component_dir = output_root / run_id / "candidate"

    config_path, config_logical = _project_path(args.config, project_root=project_root, label="config")
    _require_plain_input(config_path, label="formal training config")
    if config_path.read_bytes() != config_raw:
        raise ValueError("config bytes drifted before formal preflight")
    parsed_config = _strict_yaml(config_raw, label="formal training config")
    if parsed_config != cfg:
        raise ValueError("in-memory config differs from authenticated raw config")
    if type(cfg) is not dict or type(cfg.get("data")) is not dict or type(cfg.get("model")) is not dict or type(cfg.get("train")) is not dict:
        raise ValueError("formal config must contain data/model/train objects")
    effective = deepcopy(cfg)
    train_cfg = effective["train"]
    data_cfg = effective["data"]
    if args.device is not None:
        train_cfg["device"] = args.device
    if args.epochs is not None:
        train_cfg["epochs"] = int(args.epochs)
    if args.resume_from is not None:
        train_cfg["resume_from"] = str(args.resume_from)

    required_data = {
        "train_samples_path",
        "val_samples_path",
        "split_manifest",
        "data_version_manifest",
        "pack_config",
    }
    if set(data_cfg) != required_data:
        raise ValueError(
            "formal data config must contain exactly train/val, split/data manifests and pack_config"
        )

    resolved: dict[str, tuple[Path, str]] = {}
    for key in sorted(required_data):
        absolute, logical = _project_path(data_cfg[key], project_root=project_root, label=f"data.{key}")
        if not absolute.is_file():
            raise FileNotFoundError(f"data.{key} does not exist: {logical}")
        _require_plain_input(absolute, label=f"data.{key}")
        resolved[key] = (absolute, logical)
        data_cfg[key] = logical
    _, component_logical = _project_path(component_dir, project_root=project_root, label="candidate component")
    train_cfg["output_dir"] = component_logical

    manifest_path, manifest_logical = resolved["data_version_manifest"]
    split_path, split_logical = resolved["split_manifest"]
    manifest_raw = manifest_path.read_bytes()
    split_raw = split_path.read_bytes()
    manifest = _strict_json(manifest_raw, label="data manifest", canonical=True)
    split = _strict_json(split_raw, label="split manifest", canonical=True)
    if type(manifest) is not dict or manifest.get("schema_version") != 2:
        raise ValueError("data manifest must be schema v2")
    if type(split) is not dict or split.get("artifact_kind") != "idsafe_motion_samples_split_manifest" or split.get("schema_version") != 1:
        raise ValueError("split manifest schema mismatch")
    if split.get("logical_root") != manifest.get("logical_root"):
        raise ValueError("manifest logical roots mismatch")
    manifest_actual = _record_for_file(
        manifest_path,
        logical_path="manifest.json",
        schema="idsafe_motion_pack_manifest_v2",
    )
    _verify_record(manifest_actual, split.get("data_manifest"), label="split data manifest")
    outputs = split.get("outputs")
    if type(outputs) is not dict or set(outputs) != {"train", "val", "test"}:
        raise ValueError("split outputs must contain train, val and test")

    pack_root = manifest_path.parent
    expected_split = pack_root / "splits" / "motion_samples_split_manifest.json"
    if split_path.name != "manifest.json" and Path(os.path.abspath(split_path)) != Path(os.path.abspath(expected_split)):
        raise ValueError("formal split manifest is outside its authenticated pack shape")
    train_path, _ = resolved["train_samples_path"]
    val_path, _ = resolved["val_samples_path"]
    expected_train = pack_root / str(outputs["train"]["logical_path"])
    expected_val = pack_root / str(outputs["val"]["logical_path"])
    if Path(os.path.abspath(train_path)) != Path(os.path.abspath(expected_train)):
        raise ValueError("train path differs from split manifest")
    if Path(os.path.abspath(val_path)) != Path(os.path.abspath(expected_val)):
        raise ValueError("val path differs from split manifest")
    train_summary = _summarize_split(train_path, expected=outputs["train"], usage="train")
    val_summary = _summarize_split(val_path, expected=outputs["val"], usage="val")

    sessions = split.get("sessions")
    if type(sessions) is not list:
        raise ValueError("split sessions must be a list")
    session_sets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for item in sessions:
        if type(item) is not dict:
            raise ValueError("split session must be an object")
        usage = item.get("usage")
        session_id = item.get("session_id")
        if usage in session_sets and type(session_id) is str:
            if session_id in set().union(*session_sets.values()):
                raise ValueError("split session is duplicated")
            session_sets[usage].add(session_id)
    if set(train_summary["session_ids"]) != session_sets["train"]:
        raise ValueError("train session set differs from split manifest")
    if set(val_summary["session_ids"]) != session_sets["val"]:
        raise ValueError("val session set differs from split manifest")
    if session_sets["train"] & session_sets["val"] or session_sets["train"] & session_sets["test"] or session_sets["val"] & session_sets["test"]:
        raise ValueError("train/val/test session sets must be disjoint")

    test_reference = outputs["test"]
    _verify_record(
        {key: test_reference[key] for key in ("logical_path", "row_count", "schema", "sha256", "size_bytes")},
        test_reference,
        label="test reference",
        usage="test",
    )
    if type(manifest.get("tracker_contract")) is not dict:
        raise ValueError("data manifest tracker contract is missing")

    pack_config_path, pack_config_logical = resolved["pack_config"]
    pack_config_actual = _record_for_file(
        pack_config_path,
        logical_path=pack_config_logical,
        schema="source_pack_config_yaml_v1",
    )
    _verify_record(pack_config_actual, split.get("pack_config"), label="pack config")
    source_pack = manifest.get("source_pack")
    if type(source_pack) is not dict or source_pack.get("config") != split.get("pack_config"):
        raise ValueError("data manifest source pack binding mismatch")

    lineage_path, lineage_logical = _project_path(
        args.lineage_decision, project_root=project_root, label="lineage decision"
    )
    _require_plain_input(lineage_path, label="initial lineage state")
    lineage_raw = lineage_path.read_bytes()
    lineage_payload = _strict_json(lineage_raw, label="initial lineage state", canonical=True)
    from src.prediction.idsafe_lineage import validate_initial_lineage_state, validate_transition

    lineage = validate_initial_lineage_state(lineage_payload)
    if lineage["data_manifest_sha256"] != hashlib.sha256(manifest_raw).hexdigest():
        raise ValueError("lineage data manifest SHA-256 mismatch")
    if lineage["split_manifest_sha256"] != hashlib.sha256(split_raw).hexdigest():
        raise ValueError("lineage split manifest SHA-256 mismatch")

    pretraining_index_path = (
        project_root / "outputs" / "idsafe_pretraining" / "pack_comparison_index.json"
    )
    _require_plain_input(pretraining_index_path, label="pretraining comparison index")
    pretraining_index_raw = pretraining_index_path.read_bytes()
    pretraining_index = _strict_json(
        pretraining_index_raw,
        label="pretraining comparison index",
        canonical=True,
    )
    if type(pretraining_index) is not dict or set(pretraining_index) != {
        "artifact_kind",
        "control_record",
        "initial_lineage_state",
        "pack_comparison",
        "schema_version",
        "selection_pack_view",
    }:
        raise ValueError("pretraining comparison index schema mismatch")
    if (
        pretraining_index["artifact_kind"] != "idsafe_pack_comparison_index"
        or pretraining_index["schema_version"] != 1
    ):
        raise ValueError("pretraining comparison index header mismatch")
    index_lineage = pretraining_index["initial_lineage_state"]
    if type(index_lineage) is not dict or set(index_lineage) != {
        "logical_path", "row_count", "schema", "sha256", "size_bytes"
    }:
        raise ValueError("pretraining index lineage record schema mismatch")
    lineage_parts = PurePosixPath(str(index_lineage["logical_path"])).parts
    if (
        len(lineage_parts) != 4
        or lineage_parts[0] != "runs"
        or lineage_parts[2:] != ("pack_comparison", "initial_lineage_state.json")
        or any(part in {"", ".", ".."} or "\\" in part or ":" in part for part in lineage_parts)
    ):
        raise ValueError("pretraining index lineage path is outside the fixed run shape")
    expected_lineage_path = project_root / "outputs" / "idsafe_pretraining" / str(
        index_lineage["logical_path"]
    )
    if Path(os.path.abspath(expected_lineage_path)) != Path(os.path.abspath(lineage_path)):
        raise ValueError("lineage decision is not authorized by the pretraining index")
    lineage_actual = _record_for_file(
        lineage_path,
        logical_path=str(index_lineage["logical_path"]),
        schema="idsafe_initial_lineage_state_v1",
    )
    _verify_record(lineage_actual, index_lineage, label="pretraining index lineage")
    transition = validate_transition(
        lineage["initial_state"], "candidate_trained_selection_required"
    )

    git_state = _capture_git_state(project_root)
    if bool(git_state.get("git_dirty")):
        raise ValueError("formal training requires a clean source revision")
    if git_state.get("git_dirty_paths") != [] or git_state.get("git_dirty_content_sha256") != _EMPTY_DIRTY_SHA256:
        raise ValueError("clean git source metadata is inconsistent")

    runtime_versions = _dependency_versions()
    tracker_contract = manifest["tracker_contract"]
    if (
        runtime_versions["ultralytics"] != tracker_contract.get("backend_package_version")
        or runtime_versions["lap"] != tracker_contract.get("assignment_package_version")
        or ".".join(str(runtime_versions["python"]).split(".")[:2])
        != tracker_contract.get("python_version")
    ):
        raise ValueError("runtime dependency versions differ from the tracker contract")

    resume_path: Path | None = None
    resume_input_path: Path | None = None
    resume_record: dict[str, object] | None = None
    resume_embedded: dict[str, object] | None = None
    resume_resolution = "not_requested"
    resume_raw = train_cfg.get("resume_from")
    if resume_raw:
        resume_input_path, resume_logical = _project_path(
            resume_raw, project_root=project_root, label="resume checkpoint"
        )
        if not resume_input_path.is_file():
            raise FileNotFoundError(f"resume checkpoint does not exist: {resume_logical}")
        _require_plain_input(resume_input_path, label="resume checkpoint")
        resume_record = _record_for_file(
            resume_input_path,
            logical_path=resume_logical,
            schema="motion_predictor_checkpoint_pt_v1",
        )
        disable_legacy_resume = (
            args.resume_from is None
            and lineage["initial_state"] == "data_changed_retrain_required"
            and lineage["legacy_checkpoint_input_provenance"] == "legacy_unbound"
        )
        if disable_legacy_resume:
            train_cfg["resume_from"] = None
            resume_resolution = "disabled_data_changed_legacy_unbound"
        else:
            checkpoint = ensure_torch().load(
                resume_input_path, map_location="cpu", weights_only=False
            )
            if type(checkpoint) is not dict or type(checkpoint.get("training_provenance")) is not dict:
                raise ValueError("formal resume checkpoint is missing embedded training provenance")
            embedded_sha = checkpoint.get("input_provenance_sha256")
            _sha256(embedded_sha, label="resume input provenance SHA-256")
            resume_embedded = {
                "input_provenance_sha256": embedded_sha,
                "training_provenance": checkpoint["training_provenance"],
            }
            train_cfg["resume_from"] = resume_logical
            resume_path = resume_input_path
            resume_resolution = "enabled_verified_provenance"
    else:
        train_cfg["resume_from"] = None

    effective_raw = _canonical_json_bytes(effective)
    input_provenance: dict[str, object] = {
        "artifact_kind": "idsafe_training_input_provenance",
        "command": list(sys.argv),
        "config": {
            "effective_config": deepcopy(effective),
            "effective_config_sha256": hashlib.sha256(effective_raw).hexdigest(),
            "logical_path": config_logical,
            "raw_sha256": hashlib.sha256(config_raw).hexdigest(),
            "size_bytes": len(config_raw),
        },
        "contracts": {
            "coordinate": {
                "agent_centric": bool(data_cfg.get("agent_centric", False)),
                "coordinate_frame": str(data_cfg.get("coordinate_frame", "pixel")),
            },
            "data": {
                "logical_root": manifest["logical_root"],
                "motion_schema": "motion_prediction_samples_jsonl_v1",
            },
            "model": deepcopy(effective["model"]),
            "tracker": deepcopy(manifest["tracker_contract"]),
        },
        "data": {
            "data_manifest": {
                **manifest_actual,
                "logical_path": manifest_logical,
            },
            "split_manifest": _record_for_file(
                split_path,
                logical_path=split_logical,
                schema="idsafe_motion_samples_split_manifest_v1",
            ),
            "test_policy": {
                "mode": "manifest_reference_only",
                "rows_decoded": False,
            },
            "test_reference": dict(test_reference),
            "train": train_summary,
            "val": val_summary,
        },
        "lineage": {
            "decision": lineage,
            "decision_record": _record_for_file(
                lineage_path,
                logical_path=lineage_logical,
                schema="idsafe_initial_lineage_state_v1",
            ),
            "transition": transition,
        },
        "resume": {
            "checkpoint": resume_record,
            "embedded_provenance": resume_embedded,
            "reinit_schedule": bool(args.reinit_schedule),
            "resolution": resume_resolution,
        },
        "runtime": runtime_versions,
        "schema_version": 1,
        "source": dict(git_state),
    }
    input_raw = _canonical_json_bytes(input_provenance)
    bound_paths = [
        config_path,
        manifest_path,
        split_path,
        train_path,
        val_path,
        pack_config_path,
        lineage_path,
        pretraining_index_path,
    ]
    if resume_input_path is not None:
        bound_paths.append(resume_input_path)
    bound_inputs = tuple(
        (path, *_digest_size(path)) for path in bound_paths
    )
    return FormalTrainingPlan(
        bound_inputs=bound_inputs,
        component_dir=component_dir,
        effective_config=effective,
        input_provenance=input_provenance,
        input_provenance_raw=input_raw,
        lineage_transition=transition,
        resume_path=resume_path,
        source_git_state=dict(git_state),
    )


def build_checkpoint_payload(
    *,
    model_state_dict: object,
    optimizer_state_dict: object,
    config: dict[str, object],
    epoch: int,
    metrics: dict[str, object],
    best_fde: float,
    history: list[object],
    training_provenance: dict[str, object] | None = None,
    input_provenance_sha256: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "best_fde": best_fde,
        "config": config,
        "epoch": epoch,
        "history": history,
        "metrics": metrics,
        "model_state_dict": model_state_dict,
        "optimizer_state_dict": optimizer_state_dict,
    }
    if training_provenance is not None or input_provenance_sha256 is not None:
        if type(training_provenance) is not dict:
            raise ValueError("formal checkpoint requires training_provenance")
        digest = _sha256(input_provenance_sha256, label="input provenance SHA-256")
        if hashlib.sha256(_canonical_json_bytes(training_provenance)).hexdigest() != digest:
            raise ValueError("training provenance bytes do not match input provenance SHA-256")
        payload["training_provenance"] = training_provenance
        payload["input_provenance_sha256"] = digest
    return payload


def _bundle_object(path: Path, logical_path: str) -> dict[str, object]:
    record = _record_for_file(
        path,
        logical_path=logical_path,
        schema="candidate_bundle_object_v1",
    )
    return {
        "logical_path": logical_path,
        "sha256": record["sha256"],
        "size_bytes": record["size_bytes"],
    }


def write_candidate_bundle(
    candidate_dir: Path,
    *,
    input_provenance_sha256: str,
    transition: dict[str, str],
    best_metrics: dict[str, object],
) -> dict[str, object]:
    candidate_dir = Path(candidate_dir)
    input_path = candidate_dir / "input_provenance.json"
    best_path = candidate_dir / "best.pt"
    last_path = candidate_dir / "last.pt"
    for path in (input_path, best_path, last_path):
        if not path.is_file():
            raise FileNotFoundError(f"candidate object missing: {path.name}")
    _sha256(input_provenance_sha256, label="input provenance SHA-256")
    input_raw = input_path.read_bytes()
    if hashlib.sha256(input_raw).hexdigest() != input_provenance_sha256:
        raise ValueError("input provenance SHA-256 mismatch")
    from src.prediction.idsafe_lineage import validate_transition

    checked_transition = validate_transition(
        transition.get("from_state"), transition.get("to_state")
    )
    if checked_transition["to_state"] != "candidate_trained_selection_required":
        raise ValueError("candidate bundle transition target mismatch")
    best_record = _bundle_object(best_path, "best.pt")
    last_record = _bundle_object(last_path, "last.pt")
    input_record = _bundle_object(input_path, "input_provenance.json")
    checkpoint_id = f"public_v2_bytetrack_idsafe_v2_{str(best_record['sha256'])[:12]}"
    manifest: dict[str, object] = {
        "artifact_kind": "idsafe_candidate_bundle_manifest",
        "best_checkpoint": best_record,
        "best_metrics": best_metrics,
        "checkpoint_id": checkpoint_id,
        "input_provenance": input_record,
        "last_checkpoint": last_record,
        "lineage_transition": checked_transition,
        "schema_version": 1,
        "state": "candidate_trained_selection_required",
    }
    manifest_path = candidate_dir / "candidate_bundle_manifest.json"
    if manifest_path.exists():
        raise FileExistsError("candidate bundle manifest already exists")
    manifest_raw = _canonical_json_bytes(manifest)
    manifest_path.write_bytes(manifest_raw)
    objects = sorted(
        (
            _bundle_object(manifest_path, "candidate_bundle_manifest.json"),
            input_record,
            best_record,
            last_record,
        ),
        key=lambda item: str(item["logical_path"]),
    )
    digest_payload = {
        "candidate_bundle_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "objects": objects,
        "schema_version": 1,
    }
    candidate_digest = hashlib.sha256(_canonical_json_bytes(digest_payload)).hexdigest()
    envelope = {
        "artifact_kind": "idsafe_candidate_sealed_bundle_envelope",
        "candidate_bundle_sha256": candidate_digest,
        "digest_payload": digest_payload,
        "schema_version": 1,
    }
    envelope_path = candidate_dir / "sealed_bundle_envelope.json"
    envelope_raw = _canonical_json_bytes(envelope)
    envelope_path.write_bytes(envelope_raw)
    control = {
        "artifact_kind": "idsafe_candidate_control_record",
        "candidate_bundle_sha256": candidate_digest,
        "candidate_bundle_manifest": _bundle_object(
            manifest_path, "candidate_bundle_manifest.json"
        ),
        "input_provenance": input_record,
        "sealed_bundle_envelope": _bundle_object(
            envelope_path, "sealed_bundle_envelope.json"
        ),
        "schema_version": 1,
        "status": "pass",
    }
    (candidate_dir / "control_record.json").write_bytes(_canonical_json_bytes(control))
    return manifest


def verify_candidate_bundle(candidate_dir: Path) -> dict[str, object]:
    candidate_dir = Path(candidate_dir)
    manifest_raw = (candidate_dir / "candidate_bundle_manifest.json").read_bytes()
    manifest = _strict_json(manifest_raw, label="candidate bundle manifest", canonical=True)
    if type(manifest) is not dict or "candidate_bundle_sha256" in manifest:
        raise ValueError("candidate bundle manifest schema/self-hash mismatch")
    envelope_raw = (candidate_dir / "sealed_bundle_envelope.json").read_bytes()
    envelope = _strict_json(envelope_raw, label="sealed bundle envelope", canonical=True)
    if type(envelope) is not dict or set(envelope) != {
        "artifact_kind", "candidate_bundle_sha256", "digest_payload", "schema_version"
    }:
        raise ValueError("sealed bundle envelope schema mismatch")
    payload = envelope["digest_payload"]
    if type(payload) is not dict or set(payload) != {
        "candidate_bundle_manifest_sha256", "objects", "schema_version"
    }:
        raise ValueError("candidate bundle digest payload schema mismatch")
    expected_digest = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    if envelope["candidate_bundle_sha256"] != expected_digest:
        raise ValueError("candidate bundle digest mismatch")
    expected_names = {
        "best.pt", "candidate_bundle_manifest.json", "input_provenance.json", "last.pt"
    }
    objects = payload["objects"]
    if type(objects) is not list or {item.get("logical_path") for item in objects if type(item) is dict} != expected_names:
        raise ValueError("candidate bundle object inventory mismatch")
    for record in objects:
        if type(record) is not dict or set(record) != {"logical_path", "sha256", "size_bytes"}:
            raise ValueError("candidate bundle object record schema mismatch")
        logical = record["logical_path"]
        if type(logical) is not str or Path(logical).name != logical:
            raise ValueError("candidate bundle object path mismatch")
        actual = _bundle_object(candidate_dir / logical, logical)
        if actual != record:
            raise ValueError(f"candidate object {logical} SHA-256/size mismatch")
    if payload["candidate_bundle_manifest_sha256"] != hashlib.sha256(manifest_raw).hexdigest():
        raise ValueError("candidate bundle manifest SHA-256 mismatch")
    control = _strict_json(
        (candidate_dir / "control_record.json").read_bytes(),
        label="candidate control record",
        canonical=True,
    )
    if type(control) is not dict or control.get("candidate_bundle_sha256") != expected_digest:
        raise ValueError("candidate control record digest mismatch")
    return envelope


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "train_motion_predictor.py requires PyTorch. Install torch in this environment first."
        ) from exc
    return torch


def ensure_run_dir(base_dir: Path) -> Path:
    run_dir = base_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)


def init_metric_log_files(run_dir: Path) -> Tuple[Path, Path]:
    metrics_jsonl_path = run_dir / "metrics.jsonl"
    metrics_csv_path = run_dir / "metrics.csv"
    with metrics_csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=(
            "epoch",
            "lr",
            "train_loss",
            "ade",
            "fde",
            "velocity_l1",
            "point_rmse",
            "cv_ade",
            "cv_fde",
        ),
        )
        writer.writeheader()
    return metrics_jsonl_path, metrics_csv_path


def append_metric_logs(metrics_jsonl_path: Path, metrics_csv_path: Path, epoch_row: Dict) -> None:
    with metrics_jsonl_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(epoch_row, ensure_ascii=False) + "\n")
    with metrics_csv_path.open("a", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=(
                "epoch",
                "lr",
                "train_loss",
                "ade",
                "fde",
                "velocity_l1",
                "point_rmse",
                "cv_ade",
                "cv_fde",
            ),
        )
        writer.writerow(epoch_row)


def lr_factor_cosine_warmup(
    epoch: int,
    total_epochs: int,
    warmup_epochs: int,
    eta_min_ratio: float,
) -> float:
    """Per-epoch multiplicative factor on base lr: linear warmup then cosine decay to eta_min_ratio."""
    if total_epochs < 1:
        return 1.0
    w = max(0, int(warmup_epochs))
    if w > 0 and epoch <= w:
        return epoch / float(w)
    post = total_epochs - w
    if post <= 1:
        return float(eta_min_ratio)
    t = (epoch - w - 1) / float(post - 1)
    t = min(1.0, max(0.0, t))
    return float(eta_min_ratio) + (1.0 - float(eta_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * t))


def init_text_log(run_dir: Path) -> Path:
    text_log_path = run_dir / "training.log"
    text_log_path.write_text("", encoding="utf-8")
    return text_log_path


def emit_log(text_log_path: Path, payload: str | Dict) -> None:
    if isinstance(payload, dict):
        line = json.dumps(payload, ensure_ascii=False)
    else:
        line = str(payload)
    print(line)
    with text_log_path.open("a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def ensure_tensorboard_writer(run_dir: Path, enabled: bool) -> Tuple[Optional[object], Optional[Path], Optional[str]]:
    if not enabled:
        return None, None, None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:  # pragma: no cover - optional dependency
        return None, None, f"TensorBoard unavailable, fallback to CSV/JSONL only: {exc}"
    tensorboard_dir = run_dir / "tensorboard"
    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    return writer, tensorboard_dir, None


def resolve_device(torch, requested_device: str) -> Tuple[object, str]:
    normalized = requested_device.strip().lower()
    if normalized in {"auto", "gpu"}:
        if torch.cuda.is_available():
            return torch.device("cuda"), "auto->cuda"
        return torch.device("cpu"), "auto->cpu (cuda not available)"

    if normalized.startswith("cuda"):
        if torch.cuda.is_available():
            try:
                return torch.device(requested_device), f"manual->{requested_device}"
            except Exception:
                return torch.device("cuda"), f"manual->{requested_device} (fallback cuda)"
        return torch.device("cpu"), f"manual->{requested_device} (fallback cpu, cuda unavailable)"

    try:
        return torch.device(requested_device), f"manual->{requested_device}"
    except Exception:
        return torch.device("cpu"), f"manual->{requested_device} (fallback cpu, invalid device)"


def ensure_cuda_required(torch, requested_device: str, resolved_device) -> None:
    normalized = requested_device.strip().lower()
    requires_cuda = normalized == "gpu" or normalized.startswith("cuda")
    if not requires_cuda:
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was explicitly requested for training, but no GPU is available. "
            "Install a CUDA-enabled torch build and verify `torch.cuda.is_available()` is True, "
            "or run with `--device cpu` only when intentionally using CPU."
        )
    if resolved_device.type != "cuda":
        raise RuntimeError(
            f"CUDA was requested with device='{requested_device}', but resolved device is '{resolved_device}'. "
            "Please use a valid CUDA device such as cuda or cuda:0."
        )


def _sample_session_id(row: Dict[str, Any]) -> str:
    sid = row.get("session_id", row.get("sessionId"))
    if isinstance(sid, str) and sid.strip():
        return sid.strip()
    sample_id = row.get("sample_id", "")
    if isinstance(sample_id, str) and "_" in sample_id:
        return sample_id.split("_", 1)[0]
    return "__missing_session__"


def compute_session_split_indices(
    samples: List[Dict[str, Any]],
    val_ratio: float,
    seed: int,
    *,
    val_sessions: Optional[List[str]] = None,
    train_sessions: Optional[List[str]] = None,
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    """Assign whole sessions to train or val so no session spans both splits.

    If `val_sessions` is provided, those session_ids are used as validation sessions
    (and all others become training sessions). If `train_sessions` is provided, those
    session_ids are used as training sessions (and all others become validation sessions).
    """
    by_session: Dict[str, List[int]] = defaultdict(list)
    for i, row in enumerate(samples):
        by_session[_sample_session_id(row)].append(i)
    sessions = sorted(by_session.keys(), key=lambda s: (s == "__missing_session__", s))
    n_sessions = len(sessions)
    if n_sessions < 2:
        raise ValueError(
            "split_mode=by_session requires at least 2 distinct session_id values; "
            f"found {n_sessions}. Use split_mode=random or fix JSONL session_id fields."
        )
    if val_sessions and train_sessions:
        raise ValueError("Provide only one of data.val_sessions or data.train_sessions, not both.")

    if val_sessions:
        val_session_set = {str(s).strip() for s in val_sessions if str(s).strip()}
        unknown = sorted(val_session_set - set(sessions))
        if unknown:
            raise ValueError(f"Unknown val_sessions not present in data: {unknown}")
        if len(val_session_set) >= n_sessions:
            raise ValueError("val_sessions covers all sessions; need at least 1 train session.")
        n_val_sessions = len(val_session_set)
    elif train_sessions:
        train_session_set = {str(s).strip() for s in train_sessions if str(s).strip()}
        unknown = sorted(train_session_set - set(sessions))
        if unknown:
            raise ValueError(f"Unknown train_sessions not present in data: {unknown}")
        if len(train_session_set) >= n_sessions:
            raise ValueError("train_sessions covers all sessions; need at least 1 val session.")
        val_session_set = set(sessions) - train_session_set
        n_val_sessions = len(val_session_set)
    else:
        vr = min(0.95, max(0.05, float(val_ratio)))
        n_val_sessions = max(1, int(round(n_sessions * vr)))
        n_val_sessions = min(n_val_sessions, n_sessions - 1)
        rng = random.Random(int(seed))
        shuffled = sessions[:]
        rng.shuffle(shuffled)
        val_session_set = set(shuffled[:n_val_sessions])
    train_indices: List[int] = []
    val_indices: List[int] = []
    for sid in sessions:
        bucket = sorted(by_session[sid])
        if sid in val_session_set:
            val_indices.extend(bucket)
        else:
            train_indices.extend(bucket)
    train_indices.sort()
    val_indices.sort()
    info: Dict[str, Any] = {
        "mode": "by_session",
        "num_sessions": n_sessions,
        "num_val_sessions": n_val_sessions,
        "num_train_sessions": n_sessions - n_val_sessions,
        "val_sessions": sorted(val_session_set),
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
    }
    return train_indices, val_indices, info


def _parse_max_samples_cap(raw: object) -> Optional[int]:
    if raw is None:
        return None
    t = int(raw)
    return t if t > 0 else None


def resolve_resume_path(args: argparse.Namespace, train_cfg: Dict) -> Optional[Path]:
    if args.resume_from is not None:
        return args.resume_from.resolve()
    resume_raw = train_cfg.get("resume_from")
    if not resume_raw:
        return None
    return Path(str(resume_raw)).resolve()


def build_train_val_datasets(torch, cfg: Dict[str, Any]) -> Tuple[Any, Any, Optional[Dict[str, Any]]]:
    """Construct train/val datasets from cfg['data']. Mutates cfg['data']['split_detail'] and optionally ['subset']."""
    from torch.utils.data import Subset, random_split

    from src.prediction.dataset import MotionPredictionDataset

    data_cfg = cfg["data"]
    seed = int(cfg.get("seed", 42))
    spatial_size = int(data_cfg.get("spatial_size", 32))
    spatial_channels = int(data_cfg.get("spatial_channels", 6))
    agent_centric = bool(data_cfg.get("agent_centric", False))
    quality_feature_schema = str(data_cfg.get("quality_feature_schema", "legacy_v1"))

    train_path_raw = data_cfg.get("train_samples_path")
    val_path_raw = data_cfg.get("val_samples_path")
    train_path = train_path_raw.strip() if isinstance(train_path_raw, str) else ""
    val_path = val_path_raw.strip() if isinstance(val_path_raw, str) else ""

    subset_detail: Optional[Dict[str, Any]] = None

    if train_path or val_path:
        if not train_path or not val_path:
            raise ValueError(
                "Explicit split requires both data.train_samples_path and data.val_samples_path (non-empty). "
                "Otherwise use data.samples_path with split_mode random/by_session."
            )
        max_train_n = _parse_max_samples_cap(
            data_cfg.get("max_samples_train", data_cfg.get("max_samples"))
        )
        max_val_n = _parse_max_samples_cap(data_cfg.get("max_samples_val"))
        train_dataset = MotionPredictionDataset(
            sample_path=train_path,
            spatial_size=spatial_size,
            default_spatial_channels=spatial_channels,
            max_samples=max_train_n,
            max_samples_seed=seed,
            agent_centric=agent_centric,
            quality_feature_schema=quality_feature_schema,
        )
        val_dataset = MotionPredictionDataset(
            sample_path=val_path,
            spatial_size=spatial_size,
            default_spatial_channels=spatial_channels,
            max_samples=max_val_n,
            max_samples_seed=seed,
            agent_centric=agent_centric,
            quality_feature_schema=quality_feature_schema,
        )
        train_set = train_dataset
        val_set = val_dataset
        sub_parts: Dict[str, Any] = {}
        if max_train_n is not None and getattr(
            train_dataset, "source_total_jsonl_rows", len(train_dataset)
        ) > len(train_dataset):
            sub_parts["train"] = {
                "original_samples": int(train_dataset.source_total_jsonl_rows),
                "kept_samples": len(train_dataset),
                "method": "reservoir_sample_streaming",
            }
        if max_val_n is not None and getattr(
            val_dataset, "source_total_jsonl_rows", len(val_dataset)
        ) > len(val_dataset):
            sub_parts["val"] = {
                "original_samples": int(val_dataset.source_total_jsonl_rows),
                "kept_samples": len(val_dataset),
                "method": "reservoir_sample_streaming",
            }
        if sub_parts:
            subset_detail = sub_parts
            data_cfg["subset"] = subset_detail
        split_info = {
            "mode": "explicit_files",
            "train_samples_path": train_path,
            "val_samples_path": val_path,
            "train_samples": len(train_set),
            "val_samples": len(val_set),
        }
    else:
        samples_path = data_cfg.get("samples_path")
        if not samples_path:
            raise ValueError("data.samples_path is required when train_samples_path/val_samples_path are not set.")
        max_n = _parse_max_samples_cap(data_cfg.get("max_samples"))
        dataset = MotionPredictionDataset(
            sample_path=samples_path,
            spatial_size=spatial_size,
            default_spatial_channels=spatial_channels,
            max_samples=max_n,
            max_samples_seed=seed,
            agent_centric=agent_centric,
            quality_feature_schema=quality_feature_schema,
        )
        if max_n is not None and getattr(dataset, "source_total_jsonl_rows", len(dataset)) > len(
            dataset
        ):
            subset_detail = {
                "original_samples": int(dataset.source_total_jsonl_rows),
                "kept_samples": len(dataset),
                "method": "reservoir_sample_streaming",
            }
            data_cfg["subset"] = subset_detail
        val_ratio = float(data_cfg.get("val_ratio", 0.2))
        split_mode = str(data_cfg.get("split_mode", "random")).strip().lower()
        if split_mode == "by_session":
            val_sessions = data_cfg.get("val_sessions")
            train_sessions = data_cfg.get("train_sessions")
            train_indices, val_indices, split_info = compute_session_split_indices(
                dataset.samples,
                val_ratio=val_ratio,
                seed=seed,
                val_sessions=None if val_sessions is None else list(val_sessions),
                train_sessions=None if train_sessions is None else list(train_sessions),
            )
            train_set = Subset(dataset, train_indices)
            val_set = Subset(dataset, val_indices)
        elif split_mode in {"", "random"}:
            val_size = max(1, int(len(dataset) * val_ratio))
            train_size = max(1, len(dataset) - val_size)
            if train_size + val_size > len(dataset):
                val_size = len(dataset) - train_size
            train_set, val_set = random_split(
                dataset,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(seed),
            )
            split_info = {
                "mode": "random",
                "train_samples": int(train_size),
                "val_samples": int(val_size),
            }
        else:
            raise ValueError(
                f"Unknown data.split_mode={split_mode!r}. Use 'random' or 'by_session'."
            )
    data_cfg["split_detail"] = split_info
    return train_set, val_set, subset_detail


def load_resume_checkpoint(torch, resume_path: Path, model, optimizer) -> Tuple[int, float, list, bool]:
    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer_loaded = False
    optimizer_state = checkpoint.get("optimizer_state_dict")
    if isinstance(optimizer_state, dict):
        try:
            optimizer.load_state_dict(optimizer_state)
            optimizer_loaded = True
        except Exception:
            optimizer_loaded = False
    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    metrics = checkpoint.get("metrics", {}) if isinstance(checkpoint.get("metrics"), dict) else {}
    best_fde = float(checkpoint.get("best_fde", metrics.get("fde", float("inf"))))
    history = checkpoint.get("history", [])
    if not isinstance(history, list):
        history = []
    return start_epoch, best_fde, history, optimizer_loaded


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config_raw = config_path.read_bytes()
    cfg = load_config(config_path)
    if type(cfg) is not dict:
        raise ValueError("training config must be a mapping")
    cfg.setdefault("train", {})
    torch = ensure_torch()

    formal_mode = _formal_arguments(args)
    formal_plan: FormalTrainingPlan | None = None
    if formal_mode:
        formal_plan = prepare_formal_training(args=args, cfg=cfg, config_raw=config_raw)
        cfg = deepcopy(formal_plan.effective_config)
        for split_key in ("train_samples_path", "val_samples_path"):
            cfg["data"][split_key] = str(
                Path(os.path.abspath(PROJECT_ROOT / cfg["data"][split_key]))
            )
        run_root = formal_plan.component_dir.parent
        run_root.parent.mkdir(parents=True, exist_ok=True)
        run_root.mkdir(exist_ok=False)
        formal_plan.component_dir.mkdir(exist_ok=False)
        run_dir = formal_plan.component_dir
        provenance_path = run_dir / "input_provenance.json"
        with provenance_path.open("xb") as fp:
            fp.write(formal_plan.input_provenance_raw)
            fp.flush()
            os.fsync(fp.fileno())
    else:
        if args.device is not None:
            cfg["train"]["device"] = args.device
        if args.epochs is not None:
            cfg["train"]["epochs"] = int(args.epochs)
        if args.resume_from is not None:
            cfg["train"]["resume_from"] = str(args.resume_from)
        run_dir = ensure_run_dir(
            Path(cfg["train"].get("output_dir", PROJECT_ROOT / "outputs" / "train_runs"))
        )

    from torch.utils.data import DataLoader

    from src.prediction.dataset import motion_collate_fn
    from src.prediction.metrics import summarize_cv_baseline_metrics, summarize_prediction_metrics
    from src.prediction.models import build_motion_predictor

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]

    train_set, val_set, subset_detail = build_train_val_datasets(torch=torch, cfg=cfg)

    requested_device = str(train_cfg.get("device", "cuda:0"))
    device, device_note = resolve_device(torch=torch, requested_device=requested_device)
    ensure_cuda_required(torch=torch, requested_device=requested_device, resolved_device=device)
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=motion_collate_fn,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=motion_collate_fn,
        pin_memory=pin_memory,
    )
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(train_cfg.get("cudnn_benchmark", True))

    model = build_motion_predictor(model_cfg).to(device)

    base_lr = float(train_cfg.get("lr", 1e-3))
    lr_scheduler_name = str(train_cfg.get("lr_scheduler", "")).strip().lower()
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.05))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 0.0))
    early_stop_patience = int(train_cfg.get("early_stop_patience", 0))
    motion_dt = float(data_cfg.get("motion_dt", 0.1))
    log_cv_baseline = bool(data_cfg.get("log_constant_velocity_baseline", True))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    point_loss_weight = float(train_cfg.get("point_loss_weight", 1.0))
    velocity_loss_weight = float(train_cfg.get("velocity_loss_weight", 0.2))
    uncertainty_loss_weight = float(train_cfg.get("uncertainty_loss_weight", 0.0))
    epochs = int(train_cfg.get("epochs", 20))
    amp_enabled = bool(train_cfg.get("amp", device.type == "cuda")) and device.type == "cuda"
    scaler = None
    if amp_enabled:
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=True)
    resume_path = (
        formal_plan.resume_path
        if formal_plan is not None
        else resolve_resume_path(args=args, train_cfg=train_cfg)
    )

    write_json(run_dir / "resolved_config.json", cfg)
    metrics_jsonl_path, metrics_csv_path = init_metric_log_files(run_dir)
    text_log_path = init_text_log(run_dir)
    tensorboard_enabled = bool(train_cfg.get("tensorboard", False))
    tb_writer, tensorboard_dir, tensorboard_warning = ensure_tensorboard_writer(
        run_dir=run_dir,
        enabled=tensorboard_enabled,
    )

    best_fde = float("inf")
    history = []
    start_epoch = 1
    optimizer_state_loaded = False
    if resume_path is not None:
        start_epoch, best_fde, history, optimizer_state_loaded = load_resume_checkpoint(
            torch=torch,
            resume_path=resume_path,
            model=model,
            optimizer=optimizer,
        )
        if start_epoch > epochs:
            emit_log(
                text_log_path=text_log_path,
                payload={
                    "type": "warning",
                    "message": (
                        "Checkpoint would start beyond this run's epoch budget; "
                        "restarting the schedule at epoch 1 while keeping loaded weights "
                        "(e.g. KITTI finetune after a longer MOT pretrain)."
                    ),
                    "checkpoint_next_epoch": start_epoch,
                    "configured_epochs": epochs,
                },
            )
            start_epoch = 1
            best_fde = float("inf")
            history = []
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=base_lr,
                weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
            )
            optimizer_state_loaded = False

    if resume_path is not None and bool(args.reinit_schedule):
        emit_log(
            text_log_path=text_log_path,
            payload={
                "type": "warning",
                "message": (
                    "--reinit-schedule: starting at epoch 1 for this run while keeping loaded weights; "
                    "optimizer state reset."
                ),
                "checkpoint_next_epoch": start_epoch,
                "configured_epochs": epochs,
            },
        )
        start_epoch = 1
        best_fde = float("inf")
        history = []
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        )
        optimizer_state_loaded = False

    if resume_path is not None:
        # New run_dir: track best FDE only on this run's val split / config (weights still loaded).
        best_fde = float("inf")

    run_started_payload: Dict[str, Any] = {
        "type": "run_started",
        "run_dir": str(run_dir),
        "device": str(device),
        "device_note": device_note,
        "amp_enabled": amp_enabled,
        "epochs": epochs,
        "start_epoch": start_epoch,
        "resume_from": None if resume_path is None else str(resume_path),
        "optimizer_state_loaded": optimizer_state_loaded,
        "split": data_cfg.get("split_detail", {}),
        "base_lr": base_lr,
        "lr_scheduler": lr_scheduler_name or None,
        "warmup_epochs": warmup_epochs,
        "min_lr_ratio": min_lr_ratio,
        "grad_clip_norm": grad_clip_norm,
        "early_stop_patience": early_stop_patience,
        "motion_dt": motion_dt,
        "log_constant_velocity_baseline": log_cv_baseline,
        "agent_centric": bool(data_cfg.get("agent_centric", False)),
    }
    if subset_detail is not None:
        run_started_payload["subset"] = subset_detail
    emit_log(
        text_log_path=text_log_path,
        payload=run_started_payload,
    )
    if tensorboard_warning:
        emit_log(
            text_log_path=text_log_path,
            payload={
                "type": "warning",
                "message": tensorboard_warning,
            },
        )

    if start_epoch > epochs:
        emit_log(
            text_log_path=text_log_path,
            payload={
                "type": "warning",
                "message": "start_epoch is greater than total epochs; no training steps were run.",
                "start_epoch": start_epoch,
                "epochs": epochs,
            },
        )
    epochs_without_improve = 0
    stopped_early_at: Optional[int] = None
    last_epoch_done = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        if lr_scheduler_name == "cosine":
            lr_factor = lr_factor_cosine_warmup(
                epoch=epoch,
                total_epochs=epochs,
                warmup_epochs=warmup_epochs,
                eta_min_ratio=min_lr_ratio,
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = base_lr * lr_factor
        current_lr = float(optimizer.param_groups[0]["lr"])

        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            history_states = batch["history_states"].to(device, non_blocking=pin_memory)
            spatial_tensor = batch["spatial_tensor"].to(device, non_blocking=pin_memory)
            quality_features = batch["quality_features"].to(device, non_blocking=pin_memory)
            recent_error = batch["recent_error"].to(device, non_blocking=pin_memory)
            target_points = batch["target_points"].to(device, non_blocking=pin_memory)
            target_velocities = batch["target_velocities"].to(device, non_blocking=pin_memory)

            if amp_enabled:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(
                        history_states=history_states,
                        spatial_tensor=spatial_tensor,
                        quality_features=quality_features,
                        recent_error=recent_error,
                    )
                    point_loss = torch.nn.functional.smooth_l1_loss(output.future_points, target_points)
                    velocity_loss = torch.nn.functional.smooth_l1_loss(output.future_velocities, target_velocities)
                    uncertainty_reg = output.uncertainty.mean()
                    loss = (
                        point_loss_weight * point_loss
                        + velocity_loss_weight * velocity_loss
                        + uncertainty_loss_weight * uncertainty_reg
                    )
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip_norm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
            else:
                output = model(
                    history_states=history_states,
                    spatial_tensor=spatial_tensor,
                    quality_features=quality_features,
                    recent_error=recent_error,
                )
                point_loss = torch.nn.functional.smooth_l1_loss(output.future_points, target_points)
                velocity_loss = torch.nn.functional.smooth_l1_loss(output.future_velocities, target_velocities)
                uncertainty_reg = output.uncertainty.mean()
                loss = (
                    point_loss_weight * point_loss
                    + velocity_loss_weight * velocity_loss
                    + uncertainty_loss_weight * uncertainty_reg
                )
                loss.backward()
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            train_loss_sum += float(loss.item())
            train_batches += 1

        model.eval()
        eval_metrics = {
            "ade": 0.0,
            "fde": 0.0,
            "velocity_l1": 0.0,
            "point_rmse": 0.0,
            "cv_ade": 0.0,
            "cv_fde": 0.0,
        }
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                history_states = batch["history_states"].to(device, non_blocking=pin_memory)
                spatial_tensor = batch["spatial_tensor"].to(device, non_blocking=pin_memory)
                quality_features = batch["quality_features"].to(device, non_blocking=pin_memory)
                recent_error = batch["recent_error"].to(device, non_blocking=pin_memory)
                target_points = batch["target_points"].to(device, non_blocking=pin_memory)
                target_velocities = batch["target_velocities"].to(device, non_blocking=pin_memory)

                if amp_enabled:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        output = model(
                            history_states=history_states,
                            spatial_tensor=spatial_tensor,
                            quality_features=quality_features,
                            recent_error=recent_error,
                        )
                else:
                    output = model(
                        history_states=history_states,
                        spatial_tensor=spatial_tensor,
                        quality_features=quality_features,
                        recent_error=recent_error,
                    )
                metrics = summarize_prediction_metrics(
                    pred_points=output.future_points,
                    target_points=target_points,
                    pred_velocities=output.future_velocities,
                    target_velocities=target_velocities,
                )
                for key, value in metrics.items():
                    eval_metrics[key] += float(value)
                if log_cv_baseline:
                    last_xy = history_states[:, -1, 0:2]
                    last_vxy = history_states[:, -1, 2:4]
                    cv_m = summarize_cv_baseline_metrics(
                        last_xy=last_xy,
                        last_vxy=last_vxy,
                        target_points=target_points,
                        dt=motion_dt,
                    )
                    eval_metrics["cv_ade"] += cv_m["cv_ade"]
                    eval_metrics["cv_fde"] += cv_m["cv_fde"]
                val_batches += 1

        if val_batches > 0:
            eval_metrics = {key: value / val_batches for key, value in eval_metrics.items()}
        if not log_cv_baseline:
            eval_metrics["cv_ade"] = None
            eval_metrics["cv_fde"] = None
        epoch_row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss_sum / max(train_batches, 1),
            **eval_metrics,
        }
        history.append(epoch_row)
        append_metric_logs(
            metrics_jsonl_path=metrics_jsonl_path,
            metrics_csv_path=metrics_csv_path,
            epoch_row=epoch_row,
        )
        if tb_writer is not None:
            tb_writer.add_scalar("train/loss", epoch_row["train_loss"], epoch)
            tb_writer.add_scalar("train/lr", epoch_row["lr"], epoch)
            tb_writer.add_scalar("val/ade", epoch_row["ade"], epoch)
            tb_writer.add_scalar("val/fde", epoch_row["fde"], epoch)
            tb_writer.add_scalar("val/velocity_l1", epoch_row["velocity_l1"], epoch)
            tb_writer.add_scalar("val/point_rmse", epoch_row["point_rmse"], epoch)
            if log_cv_baseline and eval_metrics.get("cv_ade") is not None:
                tb_writer.add_scalar("val/cv_ade", float(eval_metrics["cv_ade"]), epoch)
                tb_writer.add_scalar("val/cv_fde", float(eval_metrics["cv_fde"]), epoch)
        emit_log(text_log_path=text_log_path, payload=epoch_row)

        formal_provenance = None if formal_plan is None else formal_plan.input_provenance
        formal_provenance_sha256 = (
            None
            if formal_plan is None
            else hashlib.sha256(formal_plan.input_provenance_raw).hexdigest()
        )
        checkpoint_payload = build_checkpoint_payload(
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            config=cfg,
            epoch=epoch,
            metrics=eval_metrics,
            best_fde=best_fde,
            history=history,
            training_provenance=formal_provenance,
            input_provenance_sha256=formal_provenance_sha256,
        )

        if eval_metrics["fde"] < best_fde:
            best_fde = eval_metrics["fde"]
            epochs_without_improve = 0
            checkpoint_payload["best_fde"] = best_fde
            torch.save(checkpoint_payload, run_dir / "best.pt")
        else:
            epochs_without_improve += 1
        checkpoint_payload["best_fde"] = best_fde
        torch.save(checkpoint_payload, run_dir / "last.pt")
        if tb_writer is not None:
            tb_writer.add_scalar("meta/best_fde", best_fde, epoch)
            tb_writer.flush()

        last_epoch_done = int(epoch)

        if early_stop_patience > 0 and epochs_without_improve >= early_stop_patience:
            stopped_early_at = int(epoch)
            emit_log(
                text_log_path=text_log_path,
                payload={
                    "type": "early_stop",
                    "epoch": epoch,
                    "patience": early_stop_patience,
                    "epochs_without_improve": epochs_without_improve,
                    "best_fde": best_fde,
                },
            )
            break

    epochs_ran = max(0, last_epoch_done - start_epoch + 1) if last_epoch_done >= start_epoch else 0
    emit_log(
        text_log_path=text_log_path,
        payload={
            "type": "run_finished",
            "best_fde": best_fde,
            "epochs_ran": epochs_ran,
            "stopped_early_at_epoch": stopped_early_at,
        },
    )
    write_json(
        run_dir / "training_summary.json",
        {
            "run_dir": str(run_dir),
            "best_fde": best_fde,
            "history": history,
            "num_train": len(train_set),
            "num_val": len(val_set),
            "training_log": str(text_log_path),
            "metrics_jsonl": str(metrics_jsonl_path),
            "metrics_csv": str(metrics_csv_path),
            "tensorboard_dir": None if tensorboard_dir is None else str(tensorboard_dir),
            "resume_from": None if resume_path is None else str(resume_path),
            "device": str(device),
            "amp_enabled": amp_enabled,
            "stopped_early_at_epoch": stopped_early_at,
            "epochs_ran": epochs_ran,
        },
    )
    if tb_writer is not None:
        tb_writer.close()

    if formal_plan is not None:
        input_sha256 = hashlib.sha256(formal_plan.input_provenance_raw).hexdigest()
        if (run_dir / "input_provenance.json").read_bytes() != formal_plan.input_provenance_raw:
            raise RuntimeError("input provenance changed after optimizer creation")
        for path, expected_sha256, expected_size in formal_plan.bound_inputs:
            actual_sha256, actual_size = _digest_size(path)
            if actual_sha256 != expected_sha256 or actual_size != expected_size:
                raise RuntimeError(f"formal input drifted during training: {path}")
        terminal_git_state = _capture_git_state(Path(os.path.abspath(PROJECT_ROOT)))
        if terminal_git_state != formal_plan.source_git_state:
            raise RuntimeError("source git state changed during formal training")
        for checkpoint_name in ("best.pt", "last.pt"):
            checkpoint_path = run_dir / checkpoint_name
            if not checkpoint_path.is_file():
                raise RuntimeError(f"formal training did not produce {checkpoint_name}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if (
                type(checkpoint) is not dict
                or checkpoint.get("training_provenance") != formal_plan.input_provenance
                or checkpoint.get("input_provenance_sha256") != input_sha256
            ):
                raise RuntimeError(f"{checkpoint_name} embedded provenance mismatch")
        manifest = write_candidate_bundle(
            run_dir,
            input_provenance_sha256=input_sha256,
            transition=formal_plan.lineage_transition,
            best_metrics={
                "best_fde": best_fde,
                "epochs_ran": epochs_ran,
                "stopped_early_at_epoch": stopped_early_at,
            },
        )
        envelope = verify_candidate_bundle(run_dir)
        run_envelope = {
            "artifact_kind": "idsafe_candidate_training_run_envelope",
            "candidate_bundle_sha256": envelope["candidate_bundle_sha256"],
            "command": list(sys.argv),
            "component": "candidate",
            "git_dirty": False,
            "git_revision": formal_plan.source_git_state["git_revision"],
            "input_provenance_sha256": input_sha256,
            "run_id": args.run_id,
            "schema_version": 1,
            "status": "pass",
        }
        (run_dir / "run_envelope.json").write_bytes(_canonical_json_bytes(run_envelope))
        print(
            json.dumps(
                {
                    "candidate_bundle_sha256": envelope["candidate_bundle_sha256"],
                    "checkpoint_id": manifest["checkpoint_id"],
                    "component": str(run_dir),
                    "status": "pass",
                    "test_rows_decoded": False,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
