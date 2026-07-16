#!/usr/bin/env python3
"""Bind structural idsafe configs to one verified immutable candidate bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHA256_RE = re.compile(r"[0-9a-f]{64}")


def canonical_json_bytes(payload: object) -> bytes:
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


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    try:
        value = json.loads(
            raw,
            parse_constant=lambda item: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON value: {item}")
            ),
        )
    except Exception as exc:
        raise ValueError(f"candidate bundle JSON is invalid: {path}: {exc}") from exc
    if type(value) is not dict:
        raise ValueError(f"candidate bundle JSON root must be an object: {path}")
    return value, raw


def _record(path: Path, logical_path: str) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "logical_path": logical_path,
        "sha256": _sha256_bytes(raw),
        "size_bytes": len(raw),
    }


def _require_record(value: object, *, logical_path: str, label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {"logical_path", "sha256", "size_bytes"}:
        raise ValueError(f"candidate bundle {label} record shape mismatch")
    if (
        value["logical_path"] != logical_path
        or type(value["sha256"]) is not str
        or SHA256_RE.fullmatch(value["sha256"]) is None
        or type(value["size_bytes"]) is not int
        or value["size_bytes"] < 0
    ):
        raise ValueError(f"candidate bundle {label} record mismatch")
    return dict(value)


def load_candidate_binding(candidate_bundle: Path, *, project_root: Path) -> dict[str, Any]:
    bundle = candidate_bundle.resolve()
    digest = bundle.name
    if SHA256_RE.fullmatch(digest) is None or not bundle.is_dir():
        raise ValueError("candidate bundle path must end in one lowercase SHA-256 directory")
    required_files = {
        "best.pt",
        "candidate_bundle_manifest.json",
        "control_record.json",
        "input_provenance.json",
        "last.pt",
        "sealed_bundle_envelope.json",
    }
    if {path.name for path in bundle.iterdir()} != required_files:
        raise ValueError("candidate bundle object inventory mismatch")
    envelope, _ = _read_json(bundle / "sealed_bundle_envelope.json")
    if (
        set(envelope)
        != {"artifact_kind", "candidate_bundle_sha256", "digest_payload", "schema_version"}
        or envelope["artifact_kind"] != "idsafe_candidate_sealed_bundle_envelope"
        or envelope["schema_version"] != 1
        or envelope["candidate_bundle_sha256"] != digest
        or type(envelope["digest_payload"]) is not dict
    ):
        raise ValueError("candidate bundle sealed envelope mismatch")
    digest_payload = envelope["digest_payload"]
    if (
        set(digest_payload) != {"candidate_bundle_manifest_sha256", "objects", "schema_version"}
        or digest_payload["schema_version"] != 1
        or _sha256_bytes(canonical_json_bytes(digest_payload)) != digest
    ):
        raise ValueError("candidate bundle digest preimage mismatch")
    object_names = (
        "best.pt",
        "candidate_bundle_manifest.json",
        "input_provenance.json",
        "last.pt",
    )
    expected_objects = [_record(bundle / name, name) for name in sorted(object_names)]
    if digest_payload["objects"] != expected_objects:
        raise ValueError("candidate bundle object digest mismatch")
    manifest, _ = _read_json(bundle / "candidate_bundle_manifest.json")
    if digest_payload["candidate_bundle_manifest_sha256"] != expected_objects[1]["sha256"]:
        raise ValueError("candidate bundle manifest digest mismatch")
    if (
        manifest.get("artifact_kind") != "idsafe_candidate_bundle_manifest"
        or manifest.get("schema_version") != 1
        or manifest.get("state") != "candidate_trained_selection_required"
        or "candidate_bundle_sha256" in manifest
    ):
        raise ValueError("candidate bundle manifest header mismatch")
    best_record = _require_record(
        manifest.get("best_checkpoint"), logical_path="best.pt", label="best checkpoint"
    )
    provenance_record = _require_record(
        manifest.get("input_provenance"),
        logical_path="input_provenance.json",
        label="input provenance",
    )
    if best_record != _record(bundle / "best.pt", "best.pt"):
        raise ValueError("candidate bundle best checkpoint binding mismatch")
    if provenance_record != _record(bundle / "input_provenance.json", "input_provenance.json"):
        raise ValueError("candidate bundle input provenance binding mismatch")
    checkpoint_id = manifest.get("checkpoint_id")
    expected_id = f"public_v2_bytetrack_idsafe_v2_{best_record['sha256'][:12]}"
    if checkpoint_id != expected_id:
        raise ValueError("candidate bundle checkpoint ID mismatch")
    control, _ = _read_json(bundle / "control_record.json")
    if (
        control.get("artifact_kind") != "idsafe_candidate_control_record"
        or control.get("candidate_bundle_sha256") != digest
        or control.get("status") != "pass"
    ):
        raise ValueError("candidate bundle control record mismatch")

    fixed_root = project_root.resolve() / "outputs/idsafe_candidates/sha256"
    try:
        relative_bundle = bundle.relative_to(project_root.resolve()).as_posix()
        is_published = bundle.parent == fixed_root
    except ValueError:
        relative_bundle = bundle.as_posix()
        is_published = False
    if is_published:
        index, _ = _read_json(project_root / "outputs/idsafe_candidates/candidate_index.json")
        if (
            index.get("artifact_kind") != "idsafe_candidate_index"
            or index.get("candidate_bundle_sha256") != digest
            or index.get("checkpoint_id") != checkpoint_id
        ):
            raise ValueError("candidate bundle index binding mismatch")
    return {
        "allow_checkpoint_fallback": False,
        "candidate_bundle_sha256": digest,
        "checkpoint_id": checkpoint_id,
        "checkpoint_path": f"{relative_bundle}/best.pt",
        "checkpoint_sha256": best_record["sha256"],
        "input_provenance_sha256": provenance_record["sha256"],
    }


def _yaml_bytes(payload: object) -> bytes:
    return yaml.safe_dump(
        payload,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    ).encode("utf-8")


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError(f"config root must be a mapping: {path}")
    return dict(payload)


def _config_record(path: Path, raw: bytes, payload: dict[str, Any], logical: str) -> dict[str, Any]:
    return {
        "logical_path": logical,
        "raw_sha256": _sha256_bytes(raw),
        "effective_sha256": _sha256_bytes(canonical_json_bytes(payload)),
        "size_bytes": len(raw),
    }


def materialize_configs(
    *,
    candidate_bundle: Path,
    baseline_config: Path,
    evaluation_config: Path,
    selection_config: Path,
    config_lock: Path,
    project_root: Path = PROJECT_ROOT,
    verify_existing: bool = False,
) -> dict[str, Any]:
    binding = load_candidate_binding(candidate_bundle, project_root=project_root)
    specs = {
        "baseline": (baseline_config.resolve(), "idsafe_baseline_comparison_config"),
        "evaluation": (evaluation_config.resolve(), "idsafe_checkpoint_evaluation_config"),
        "selection": (selection_config.resolve(), "idsafe_checkpoint_selection_config"),
    }
    payloads: dict[str, dict[str, Any]] = {}
    raw_configs: dict[str, bytes] = {}
    config_bindings = {
        "baseline": deepcopy(binding),
        "evaluation": {
            key: binding[key]
            for key in (
                "candidate_bundle_sha256",
                "checkpoint_id",
                "checkpoint_path",
                "checkpoint_sha256",
                "input_provenance_sha256",
            )
        },
        "selection": {
            key: binding[key]
            for key in (
                "candidate_bundle_sha256",
                "checkpoint_id",
                "checkpoint_sha256",
                "input_provenance_sha256",
            )
        },
    }
    for name, (path, artifact_kind) in specs.items():
        payload = _load_yaml(path)
        if payload.get("artifact_kind") != artifact_kind or payload.get("schema_version") != 1:
            raise ValueError(f"{name} config header mismatch")
        current_binding = payload.get("candidate_binding")
        if not verify_existing and current_binding != "unresolved":
            raise ValueError(f"{name} candidate_binding is not unresolved")
        if verify_existing and current_binding != config_bindings[name]:
            raise ValueError(f"{name} existing candidate binding mismatch")
        payload["candidate_binding"] = deepcopy(config_bindings[name])
        payloads[name] = payload
        raw_configs[name] = _yaml_bytes(payload)
    records = {}
    for name, (path, _) in specs.items():
        try:
            logical = path.relative_to(project_root.resolve()).as_posix()
        except ValueError:
            logical = path.name
        records[name] = _config_record(path, raw_configs[name], payloads[name], logical)
    lock_payload = {
        "artifact_kind": "idsafe_candidate_config_lock",
        "candidate_binding": binding,
        "configs": records,
        "lineage_transition": {
            "from_state": "candidate_trained_selection_required",
            "to_state": "candidate_configs_frozen_selection_required",
        },
        "schema_version": 1,
    }
    lock_raw = _yaml_bytes(lock_payload)
    if verify_existing:
        for name, (path, _) in specs.items():
            if path.read_bytes() != raw_configs[name]:
                raise ValueError(f"{name} existing config bytes mismatch or tampered")
        if not config_lock.is_file() or config_lock.read_bytes() != lock_raw:
            raise ValueError("existing candidate config lock mismatch or tampered")
    else:
        for name, (path, _) in specs.items():
            path.write_bytes(raw_configs[name])
        if config_lock.exists():
            raise FileExistsError(config_lock)
        config_lock.write_bytes(lock_raw)
    return {"candidate_binding": binding, "config_lock": lock_payload}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--baseline-config", type=Path, required=True)
    parser.add_argument("--evaluation-config", type=Path, required=True)
    parser.add_argument("--selection-config", type=Path, required=True)
    parser.add_argument("--config-lock", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = materialize_configs(
        candidate_bundle=args.candidate_bundle,
        baseline_config=args.baseline_config,
        evaluation_config=args.evaluation_config,
        selection_config=args.selection_config,
        config_lock=args.config_lock,
        verify_existing=args.verify_existing,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
