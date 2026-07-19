from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping


class CheckpointResolutionError(RuntimeError):
    pass


class CheckpointVerificationError(CheckpointResolutionError):
    pass


@dataclass(frozen=True, slots=True)
class CheckpointSpec:
    checkpoint_id: str
    path: Path
    sha256: str
    lifecycle: str
    coordinate_frame: str
    agent_centric: bool
    tracker_types: tuple[str, ...]
    max_mean_uncertainty: float
    model_contract: Mapping[str, Any] = field(default_factory=dict)
    data_contract: Mapping[str, Any] = field(default_factory=dict)
    evidence_contract: Mapping[str, str] = field(default_factory=dict)
    lineage_contract: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CheckpointProfile:
    profile_id: str
    primary: str
    fallback: str | None
    allow_fallback: bool
    tracker_type: str
    coordinate_frame: str


@dataclass(frozen=True, slots=True)
class ResolvedCheckpoint:
    profile_id: str
    checkpoint_id: str
    path: Path
    tracker_type: str
    coordinate_frame: str
    max_mean_uncertainty: float
    fallback_used: bool
    fallback_reason: str = ""
    lifecycle: str = ""
    sha256: str = ""
    evidence_contract: Mapping[str, str] = field(default_factory=dict)
    lineage_contract: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "checkpoint_id": self.checkpoint_id,
            "path": str(self.path),
            "tracker_type": self.tracker_type,
            "coordinate_frame": self.coordinate_frame,
            "max_mean_uncertainty": self.max_mean_uncertainty,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "lifecycle": self.lifecycle,
            "sha256": self.sha256,
            "evidence_contract": dict(self.evidence_contract),
            "lineage_contract": dict(self.lineage_contract),
        }


@dataclass(frozen=True, slots=True)
class RuntimeCheckpointSelection:
    path: Path
    tracker_type: str
    coordinate_frame: str
    max_mean_uncertainty: float
    resolution: Dict[str, Any]


class CheckpointRegistry:
    """Resolve versioned checkpoints only after integrity and contract checks."""

    ALLOWED_LIFECYCLES = {"stable", "candidate", "baseline", "deprecated"}
    ALLOWED_COORDINATE_FRAMES = {"pixel", "agent_centric", "ground_plane"}
    ALLOWED_TRACKERS = {"simple_iou", "sort_like", "byte_track"}
    IDSAFE_EVIDENCE_FIELDS = frozenset(
        {
            "pack_comparison_sha256",
            "selection_pack_view_sha256",
            "candidate_bundle_sha256",
            "input_provenance_sha256",
            "evaluation_manifest_sha256",
            "selection_decision_sha256",
        }
    )
    _SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
    IDSAFE_LINEAGE_FIELDS = frozenset(
        {
            "data_manifest_sha256",
            "merged_samples_sha256",
            "split_manifest_sha256",
            "candidate_config_lock_sha256",
            "tracker_contract",
            "artifacts",
        }
    )
    IDSAFE_TRACKER_FIELDS = frozenset(
        {
            "tracker_type",
            "adapter_version",
            "backend_package",
            "backend_package_version",
            "assignment_package",
            "assignment_package_min_version",
            "assignment_package_version",
            "byte_track_instance_scoped_ids",
            "python_version",
        }
    )
    IDSAFE_ARTIFACT_FIELDS = frozenset(
        {
            "candidate_bundle",
            "candidate_index",
            "input_provenance",
            "pack_comparison",
            "pack_comparison_control",
            "selection_pack_view",
            "data_manifest",
            "merged_samples",
            "split_manifest",
            "candidate_config_lock",
            "evaluation_manifest",
            "selection_decision",
        }
    )

    def __init__(
        self,
        *,
        registry_path: Path,
        project_root: Path,
        checkpoints: Mapping[str, CheckpointSpec],
        profiles: Mapping[str, CheckpointProfile],
    ) -> None:
        self.registry_path = registry_path.resolve()
        self.project_root = project_root.resolve()
        self.checkpoints = dict(checkpoints)
        self.profiles = dict(profiles)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        project_root: str | Path | None = None,
    ) -> "CheckpointRegistry":
        import yaml

        registry_path = Path(path).resolve()
        root = Path(project_root).resolve() if project_root is not None else registry_path.parents[1]
        with registry_path.open("r", encoding="utf-8") as fp:
            payload = yaml.safe_load(fp) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"checkpoint registry root must be a mapping: {registry_path}")
        if int(payload.get("schema_version", 0)) != 1:
            raise ValueError("checkpoint registry schema_version must be 1")

        checkpoints: Dict[str, CheckpointSpec] = {}
        for checkpoint_id, raw in dict(payload.get("checkpoints") or {}).items():
            item = dict(raw or {})
            raw_path = Path(str(item.get("path", "")))
            checkpoint_path = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()
            lifecycle = str(item.get("lifecycle", "")).strip().lower()
            coordinate_frame = str(item.get("coordinate_frame", "")).strip().lower()
            tracker_types = tuple(
                str(value).strip().lower() for value in item.get("tracker_types") or []
            )
            cls._validate_spec_fields(
                checkpoint_id=str(checkpoint_id),
                lifecycle=lifecycle,
                coordinate_frame=coordinate_frame,
                tracker_types=tracker_types,
            )
            evidence_contract = cls._validate_evidence_contract(
                checkpoint_id=str(checkpoint_id),
                lifecycle=lifecycle,
                raw=item.get("evidence_contract"),
            )
            lineage_contract = cls._validate_lineage_contract(
                checkpoint_id=str(checkpoint_id),
                evidence_contract=evidence_contract,
                raw=item.get("lineage_contract"),
            )
            checkpoints[str(checkpoint_id)] = CheckpointSpec(
                checkpoint_id=str(checkpoint_id),
                path=checkpoint_path,
                sha256=str(item.get("sha256", "")).strip().lower(),
                lifecycle=lifecycle,
                coordinate_frame=coordinate_frame,
                agent_centric=bool(item.get("agent_centric", False)),
                tracker_types=tracker_types,
                max_mean_uncertainty=float(item.get("max_mean_uncertainty", 0.0)),
                model_contract=dict(item.get("model_contract") or {}),
                data_contract=dict(item.get("data_contract") or {}),
                evidence_contract=evidence_contract,
                lineage_contract=lineage_contract,
                metadata=dict(item.get("metadata") or {}),
            )
        if not checkpoints:
            raise ValueError("checkpoint registry contains no checkpoints")

        profiles: Dict[str, CheckpointProfile] = {}
        for profile_id, raw in dict(payload.get("profiles") or {}).items():
            item = dict(raw or {})
            primary = str(item.get("primary", "")).strip()
            fallback_raw = item.get("fallback")
            fallback = None if fallback_raw is None or not str(fallback_raw).strip() else str(fallback_raw).strip()
            tracker_type = str(item.get("tracker_type", "")).strip().lower()
            coordinate_frame = str(item.get("coordinate_frame", "")).strip().lower()
            if primary not in checkpoints:
                raise ValueError(f"profile {profile_id!r} references unknown primary {primary!r}")
            if fallback is not None and fallback not in checkpoints:
                raise ValueError(f"profile {profile_id!r} references unknown fallback {fallback!r}")
            if tracker_type not in cls.ALLOWED_TRACKERS:
                raise ValueError(f"profile {profile_id!r} has unknown tracker_type {tracker_type!r}")
            if coordinate_frame not in cls.ALLOWED_COORDINATE_FRAMES:
                raise ValueError(
                    f"profile {profile_id!r} has unknown coordinate_frame {coordinate_frame!r}"
                )
            allow_fallback = bool(item.get("allow_fallback", fallback is not None))
            primary_spec = checkpoints[primary]
            if primary_spec.evidence_contract and (
                fallback is not None
                or "allow_fallback" not in item
                or allow_fallback
            ):
                raise ValueError(
                    f"idsafe profile {profile_id!r} must have no fallback and explicitly "
                    "set allow_fallback=false"
                )
            profiles[str(profile_id)] = CheckpointProfile(
                profile_id=str(profile_id),
                primary=primary,
                fallback=fallback,
                allow_fallback=allow_fallback,
                tracker_type=tracker_type,
                coordinate_frame=coordinate_frame,
            )
        if not profiles:
            raise ValueError("checkpoint registry contains no profiles")
        return cls(
            registry_path=registry_path,
            project_root=root,
            checkpoints=checkpoints,
            profiles=profiles,
        )

    @classmethod
    def _validate_spec_fields(
        cls,
        *,
        checkpoint_id: str,
        lifecycle: str,
        coordinate_frame: str,
        tracker_types: tuple[str, ...],
    ) -> None:
        if not checkpoint_id:
            raise ValueError("checkpoint id must be non-empty")
        if lifecycle not in cls.ALLOWED_LIFECYCLES:
            raise ValueError(f"checkpoint {checkpoint_id!r} has invalid lifecycle {lifecycle!r}")
        if coordinate_frame not in cls.ALLOWED_COORDINATE_FRAMES:
            raise ValueError(
                f"checkpoint {checkpoint_id!r} has invalid coordinate_frame {coordinate_frame!r}"
            )
        if not tracker_types or any(value not in cls.ALLOWED_TRACKERS for value in tracker_types):
            raise ValueError(f"checkpoint {checkpoint_id!r} has invalid tracker_types")

    @classmethod
    def _validate_evidence_contract(
        cls,
        *,
        checkpoint_id: str,
        lifecycle: str,
        raw: Any,
    ) -> Dict[str, str]:
        if raw is None:
            return {}
        if type(raw) is not dict:
            raise ValueError(
                f"checkpoint {checkpoint_id!r} evidence_contract must be a mapping"
            )
        evidence = dict(raw)
        if set(evidence) != cls.IDSAFE_EVIDENCE_FIELDS:
            missing = sorted(cls.IDSAFE_EVIDENCE_FIELDS - set(evidence))
            extra = sorted(set(evidence) - cls.IDSAFE_EVIDENCE_FIELDS)
            raise ValueError(
                f"checkpoint {checkpoint_id!r} evidence_contract keys mismatch: "
                f"missing={missing}, extra={extra}"
            )
        if lifecycle != "candidate":
            raise ValueError(
                f"checkpoint {checkpoint_id!r} evidence_contract requires candidate lifecycle"
            )
        normalized: Dict[str, str] = {}
        for key in sorted(cls.IDSAFE_EVIDENCE_FIELDS):
            value = evidence[key]
            if type(value) is not str or cls._SHA256_RE.fullmatch(value) is None:
                raise ValueError(
                    f"checkpoint {checkpoint_id!r} evidence_contract.{key} "
                    "must be 64 lowercase hexadecimal characters"
                )
            normalized[key] = value
        return normalized

    @classmethod
    def _validate_lineage_contract(
        cls,
        *,
        checkpoint_id: str,
        evidence_contract: Mapping[str, str],
        raw: Any,
    ) -> Dict[str, Any]:
        if not evidence_contract:
            if raw is not None:
                raise ValueError(
                    f"checkpoint {checkpoint_id!r} lineage_contract requires evidence_contract"
                )
            return {}
        if type(raw) is not dict or set(raw) != cls.IDSAFE_LINEAGE_FIELDS:
            raise ValueError(
                f"checkpoint {checkpoint_id!r} lineage_contract must contain exactly "
                f"{sorted(cls.IDSAFE_LINEAGE_FIELDS)}"
            )
        lineage = dict(raw)
        for key in (
            "data_manifest_sha256",
            "merged_samples_sha256",
            "split_manifest_sha256",
            "candidate_config_lock_sha256",
        ):
            value = lineage[key]
            if type(value) is not str or cls._SHA256_RE.fullmatch(value) is None:
                raise ValueError(
                    f"checkpoint {checkpoint_id!r} lineage_contract.{key} must be a "
                    "lowercase SHA-256"
                )
        tracker = lineage["tracker_contract"]
        if type(tracker) is not dict or set(tracker) != cls.IDSAFE_TRACKER_FIELDS:
            raise ValueError(
                f"checkpoint {checkpoint_id!r} lineage_contract.tracker_contract keys mismatch"
            )
        if (
            tracker["tracker_type"] != "byte_track"
            or tracker["backend_package"] != "ultralytics"
            or tracker["assignment_package"] != "lap"
            or tracker["byte_track_instance_scoped_ids"] is not True
            or tracker["python_version"] != "3.11"
        ):
            raise ValueError(
                f"checkpoint {checkpoint_id!r} lineage_contract.tracker_contract mismatch"
            )
        for key in cls.IDSAFE_TRACKER_FIELDS - {"byte_track_instance_scoped_ids"}:
            if type(tracker[key]) is not str or not tracker[key]:
                raise ValueError(
                    f"checkpoint {checkpoint_id!r} lineage_contract.tracker_contract.{key} "
                    "must be a non-empty string"
                )
        artifacts = lineage["artifacts"]
        if type(artifacts) is not dict or set(artifacts) != cls.IDSAFE_ARTIFACT_FIELDS:
            raise ValueError(
                f"checkpoint {checkpoint_id!r} lineage_contract.artifacts keys mismatch"
            )
        for key, raw_path in artifacts.items():
            if type(raw_path) is not str or not raw_path or "\\" in raw_path:
                raise ValueError(
                    f"checkpoint {checkpoint_id!r} lineage_contract.artifacts.{key} "
                    "must be a relative POSIX path"
                )
            path = Path(raw_path)
            if path.is_absolute() or ".." in path.parts or path.as_posix() != raw_path:
                raise ValueError(
                    f"checkpoint {checkpoint_id!r} lineage_contract.artifacts.{key} "
                    "must be a safe relative POSIX path"
                )
        return {
            **{key: lineage[key] for key in sorted(cls.IDSAFE_LINEAGE_FIELDS - {"tracker_contract", "artifacts"})},
            "tracker_contract": dict(tracker),
            "artifacts": dict(artifacts),
        }

    def resolve_profile(
        self,
        profile_id: str,
        *,
        expected_tracker_type: str | None = None,
        expected_coordinate_frame: str | None = None,
    ) -> ResolvedCheckpoint:
        profile = self.profiles.get(str(profile_id))
        if profile is None:
            raise CheckpointResolutionError(f"unknown checkpoint profile: {profile_id}")
        tracker_type = str(expected_tracker_type or profile.tracker_type).strip().lower()
        coordinate_frame = str(
            expected_coordinate_frame or profile.coordinate_frame
        ).strip().lower()
        if tracker_type != profile.tracker_type:
            raise CheckpointResolutionError(
                f"profile {profile_id!r} requires tracker_type={profile.tracker_type}, got {tracker_type}"
            )
        if coordinate_frame != profile.coordinate_frame:
            raise CheckpointResolutionError(
                f"profile {profile_id!r} requires coordinate_frame={profile.coordinate_frame}, "
                f"got {coordinate_frame}"
            )

        primary = self.checkpoints[profile.primary]
        try:
            self._verify_checkpoint(
                primary,
                expected_tracker_type=tracker_type,
                expected_coordinate_frame=coordinate_frame,
            )
            return self._resolved(profile, primary, fallback_used=False)
        except CheckpointVerificationError as primary_error:
            if not profile.allow_fallback or profile.fallback is None:
                raise CheckpointResolutionError(
                    f"profile {profile_id!r} primary failed: {primary_error}"
                ) from primary_error
            fallback = self.checkpoints[profile.fallback]
            try:
                self._verify_checkpoint(
                    fallback,
                    expected_tracker_type=tracker_type,
                    expected_coordinate_frame=coordinate_frame,
                )
            except CheckpointVerificationError as fallback_error:
                raise CheckpointResolutionError(
                    f"profile {profile_id!r} primary failed: {primary_error}; "
                    f"fallback failed: {fallback_error}"
                ) from fallback_error
            return self._resolved(
                profile,
                fallback,
                fallback_used=True,
                fallback_reason=str(primary_error),
            )

    @staticmethod
    def _resolved(
        profile: CheckpointProfile,
        checkpoint: CheckpointSpec,
        *,
        fallback_used: bool,
        fallback_reason: str = "",
    ) -> ResolvedCheckpoint:
        return ResolvedCheckpoint(
            profile_id=profile.profile_id,
            checkpoint_id=checkpoint.checkpoint_id,
            path=checkpoint.path,
            tracker_type=profile.tracker_type,
            coordinate_frame=profile.coordinate_frame,
            max_mean_uncertainty=checkpoint.max_mean_uncertainty,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            lifecycle=checkpoint.lifecycle,
            sha256=checkpoint.sha256,
            evidence_contract=checkpoint.evidence_contract,
            lineage_contract=checkpoint.lineage_contract,
        )

    def _verify_checkpoint(
        self,
        spec: CheckpointSpec,
        *,
        expected_tracker_type: str,
        expected_coordinate_frame: str,
    ) -> None:
        if spec.lifecycle == "deprecated":
            raise CheckpointVerificationError(
                f"checkpoint {spec.checkpoint_id!r} is deprecated"
            )
        if spec.coordinate_frame != expected_coordinate_frame:
            raise CheckpointVerificationError(
                f"checkpoint {spec.checkpoint_id!r} coordinate_frame={spec.coordinate_frame}, "
                f"expected {expected_coordinate_frame}"
            )
        if expected_tracker_type not in spec.tracker_types:
            raise CheckpointVerificationError(
                f"checkpoint {spec.checkpoint_id!r} does not support "
                f"tracker_type={expected_tracker_type}"
            )
        if not spec.path.is_file():
            raise CheckpointVerificationError(
                f"checkpoint {spec.checkpoint_id!r} file not found: {spec.path}"
            )
        expected_hash = spec.sha256.lower()
        if len(expected_hash) != 64:
            raise CheckpointVerificationError(
                f"checkpoint {spec.checkpoint_id!r} sha256 must contain 64 hex characters"
            )
        actual_hash = self._sha256(spec.path)
        if actual_hash != expected_hash:
            raise CheckpointVerificationError(
                f"checkpoint {spec.checkpoint_id!r} sha256 mismatch: "
                f"expected {expected_hash}, got {actual_hash}"
            )

        import torch

        try:
            payload = torch.load(spec.path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise CheckpointVerificationError(
                f"checkpoint {spec.checkpoint_id!r} cannot be loaded: {exc}"
            ) from exc
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise CheckpointVerificationError(
                f"checkpoint {spec.checkpoint_id!r} missing model_state_dict"
            )
        config = dict(payload.get("config") or {})
        model = dict(config.get("model") or {})
        data = dict(config.get("data") or {})
        self._verify_contract(spec.checkpoint_id, "model", model, spec.model_contract)
        data_with_defaults = {
            "agent_centric": bool(data.get("agent_centric", False)),
            "quality_feature_schema": str(data.get("quality_feature_schema", "legacy_v1")),
            **data,
        }
        self._verify_contract(
            spec.checkpoint_id,
            "data",
            data_with_defaults,
            spec.data_contract,
        )
        actual_agent_centric = bool(data.get("agent_centric", False))
        if actual_agent_centric != spec.agent_centric:
            raise CheckpointVerificationError(
                f"checkpoint {spec.checkpoint_id!r} agent_centric={actual_agent_centric}, "
                f"registry declares {spec.agent_centric}"
            )

    @staticmethod
    def _verify_contract(
        checkpoint_id: str,
        section_name: str,
        actual: Mapping[str, Any],
        expected: Mapping[str, Any],
    ) -> None:
        for key, expected_value in expected.items():
            if key not in actual:
                raise CheckpointVerificationError(
                    f"checkpoint {checkpoint_id!r} missing {section_name}.{key}"
                )
            actual_value = actual[key]
            if isinstance(expected_value, (int, float)) and not isinstance(expected_value, bool):
                try:
                    matches = math.isclose(
                        float(actual_value),
                        float(expected_value),
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    )
                except (TypeError, ValueError):
                    matches = False
            else:
                matches = actual_value == expected_value
            if not matches:
                raise CheckpointVerificationError(
                    f"checkpoint {checkpoint_id!r} {section_name}.{key}={actual_value!r}, "
                    f"expected {expected_value!r}"
                )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as fp:
            for block in iter(lambda: fp.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest().lower()


def resolve_runtime_checkpoint(
    *,
    project_root: str | Path,
    checkpoint: str | Path | None = None,
    checkpoint_profile: str | None = None,
    checkpoint_registry: str | Path | None = None,
    tracker_type: str | None = None,
    coordinate_frame: str | None = "pixel",
    max_mean_uncertainty: float | None = None,
    expected_checkpoint_id: str | None = None,
    allow_fallback: bool = True,
    expected_evidence_contract: Mapping[str, str] | None = None,
    expected_lineage_contract: Mapping[str, Any] | None = None,
) -> RuntimeCheckpointSelection:
    """Resolve either a legacy direct path or a verified registry profile."""

    root = Path(project_root).resolve()
    has_direct = checkpoint is not None
    has_profile = checkpoint_profile is not None and str(checkpoint_profile).strip() != ""
    if has_direct == has_profile:
        raise CheckpointResolutionError(
            "exactly one of checkpoint or checkpoint_profile must be provided"
        )

    normalized_coordinate_frame = (
        None
        if coordinate_frame is None
        else str(coordinate_frame).strip().lower()
    )
    if has_direct:
        if expected_checkpoint_id:
            raise CheckpointResolutionError(
                "expected_checkpoint_id requires a verified checkpoint_profile"
            )
        raw_path = Path(str(checkpoint))
        path = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()
        selected_tracker = str(tracker_type or "simple_iou").strip().lower()
        threshold = float(0.0 if max_mean_uncertainty is None else max_mean_uncertainty)
        return RuntimeCheckpointSelection(
            path=path,
            tracker_type=selected_tracker,
            coordinate_frame=normalized_coordinate_frame or "pixel",
            max_mean_uncertainty=threshold,
            resolution={
                "mode": "direct",
                "path": str(path),
                "verified": False,
                "warning": (
                    "direct checkpoint path bypasses registry integrity and contract checks"
                ),
            },
        )

    if checkpoint_registry is None:
        raise CheckpointResolutionError(
            "checkpoint_registry is required when checkpoint_profile is used"
        )
    raw_registry_path = Path(checkpoint_registry)
    registry_path = (
        raw_registry_path.resolve()
        if raw_registry_path.is_absolute()
        else (root / raw_registry_path).resolve()
    )
    registry = CheckpointRegistry.from_yaml(registry_path, project_root=root)
    profile_id = str(checkpoint_profile).strip()
    profile = registry.profiles.get(profile_id)
    if profile is None:
        available = ", ".join(sorted(registry.profiles))
        raise CheckpointResolutionError(
            f"unknown checkpoint profile {profile_id!r}; available: {available}"
        )
    selected_tracker = str(tracker_type or profile.tracker_type).strip().lower()
    resolved = registry.resolve_profile(
        profile_id,
        expected_tracker_type=selected_tracker,
        expected_coordinate_frame=normalized_coordinate_frame,
    )
    if expected_checkpoint_id and resolved.checkpoint_id != str(expected_checkpoint_id):
        raise CheckpointResolutionError(
            f"profile {profile_id!r} selected checkpoint_id={resolved.checkpoint_id!r}, "
            f"expected {expected_checkpoint_id!r}; fallback_used={resolved.fallback_used}"
        )
    if resolved.fallback_used and not allow_fallback:
        raise CheckpointResolutionError(
            f"profile {profile_id!r} used fallback checkpoint {resolved.checkpoint_id!r}: "
            f"{resolved.fallback_reason}"
        )
    if resolved.evidence_contract:
        if not expected_checkpoint_id or allow_fallback:
            raise CheckpointResolutionError(
                f"idsafe profile {profile_id!r} requires expected_checkpoint_id and "
                "allow_fallback=False"
            )
        if expected_evidence_contract is not None and (
            type(expected_evidence_contract) is not dict
            or dict(expected_evidence_contract) != dict(resolved.evidence_contract)
        ):
            raise CheckpointResolutionError(
                f"idsafe profile {profile_id!r} evidence_contract mismatch"
            )
        if expected_lineage_contract is not None and (
            type(expected_lineage_contract) is not dict
            or dict(expected_lineage_contract) != dict(resolved.lineage_contract)
        ):
            raise CheckpointResolutionError(
                f"idsafe profile {profile_id!r} lineage_contract mismatch"
            )
    elif expected_evidence_contract is not None or expected_lineage_contract is not None:
        raise CheckpointResolutionError(
            f"profile {profile_id!r} does not declare idsafe lineage contracts"
        )
    threshold = float(
        resolved.max_mean_uncertainty
        if max_mean_uncertainty is None
        else max_mean_uncertainty
    )
    return RuntimeCheckpointSelection(
        path=resolved.path,
        tracker_type=resolved.tracker_type,
        coordinate_frame=resolved.coordinate_frame,
        max_mean_uncertainty=threshold,
        resolution={
            "mode": "registry_profile",
            "registry": str(registry_path),
            **resolved.to_dict(),
        },
    )
