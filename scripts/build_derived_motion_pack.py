#!/usr/bin/env python3
"""Build a versioned motion-sample pack from existing standardized frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_diagnostic_set import (  # noqa: E402
    summarize_frames,
    summarize_samples,
    summarize_track_diagnostics,
)
from scripts.build_motion_prediction_dataset import (  # noqa: E402
    build_samples,
    group_by_session,
    load_frames,
    save_samples,
)
from src.tracking.byte_track import get_byte_track_contract  # noqa: E402
from src.tracking.tracker import normalize_tracker_type  # noqa: E402


_FORMAL_CLIP_TRACKER_KEYS = frozenset(
    {
        "byte_track",
        "center_fallback",
        "expected_tracker_contract",
        "sort",
        "tracker",
        "tracker_config",
        "tracker_contract",
        "tracker_parameters",
        "tracker_params",
        "tracking",
        "lifecycle",
        "max_history",
        "max_missed_frames",
        "min_track_age",
        "max_velocity_delta_norm",
        "track_buffer",
    }
)
_FORMAL_CLIP_TRACKER_PREFIXES = (
    "tracker_",
    "tracking_",
    "lifecycle_",
    "byte_track_",
    "sort_",
    "center_fallback_",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Derived-pack YAML recipe.")
    parser.add_argument("--output-root", type=Path, default=None, help="Override derived_pack.output_root.")
    parser.add_argument(
        "--include-qualitative",
        action="store_true",
        help="Include qualitative_only clip samples in the merged JSONL.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the plan without writing files.")
    return parser.parse_args()


def _load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        payload = yaml.safe_load(fp) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return dict(payload)


def _resolve_project_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _value(clip: Dict[str, Any], derived: Dict[str, Any], source: Dict[str, Any], key: str, default: Any) -> Any:
    if key in clip:
        return clip[key]
    if key in derived:
        return derived[key]
    return source.get(key, default)


def _clip_session_id(clip: Dict[str, Any]) -> str:
    session_id = str(clip.get("session_id") or clip.get("id") or "").strip()
    if not session_id:
        raise ValueError(f"clip is missing id/session_id: {clip}")
    return session_id


def _merge_jsonl(paths: Iterable[Path], output: Path) -> int:
    total = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as out:
        for path in paths:
            with path.open("r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    out.write(line + "\n")
                    total += 1
    return total


def _guard_output_root(source_root: Path, output_root: Path) -> None:
    if output_root == source_root or source_root in output_root.parents:
        raise ValueError(
            "derived output_root must differ from and must not be inside source_root"
        )


def _formal_clip_overrides(clip: Dict[str, Any]) -> List[str]:
    return sorted(
        key
        for key in clip
        if key in _FORMAL_CLIP_TRACKER_KEYS
        or key.startswith(_FORMAL_CLIP_TRACKER_PREFIXES)
    )


def _validate_tracker_contract(
    actual: Dict[str, object],
    expected: object,
) -> None:
    if type(expected) is not dict:
        raise ValueError("expected_tracker_contract must be a mapping")
    if set(actual) != set(expected):
        raise ValueError(
            "tracker contract key set mismatch: "
            f"actual={sorted(map(repr, actual))} "
            f"expected={sorted(map(repr, expected))}"
        )
    for key, actual_value in actual.items():
        expected_value = expected[key]
        if type(actual_value) is not type(expected_value):
            raise ValueError(
                f"tracker contract type mismatch for {key}: "
                f"actual={type(actual_value).__name__} "
                f"expected={type(expected_value).__name__}"
            )
        if actual_value != expected_value:
            raise ValueError(
                f"tracker contract value mismatch for {key}: "
                f"actual={actual_value!r} expected={expected_value!r}"
            )


def _resolve_formal_tracker_contract(
    derived_pack: Dict[str, Any],
    clips: List[Dict[str, Any]],
) -> Dict[str, object] | None:
    if "expected_tracker_contract" not in derived_pack:
        return None
    if type(derived_pack.get("tracker_type")) is not str or derived_pack["tracker_type"] != "byte_track":
        raise ValueError("formal recipe top-level tracker_type must be byte_track")
    for clip in clips:
        overrides = _formal_clip_overrides(clip)
        if overrides:
            raise ValueError(
                f"clip {_clip_session_id(clip)!r} contains forbidden tracker/lifecycle override: "
                + ", ".join(overrides)
            )
    actual = get_byte_track_contract()
    _validate_tracker_contract(actual, derived_pack["expected_tracker_contract"])
    return actual


def _build_clip(
    *,
    clip: Dict[str, Any],
    source_pack: Dict[str, Any],
    derived_pack: Dict[str, Any],
    source_root: Path,
    output_root: Path,
    tracker_contract: Dict[str, object] | None,
    dry_run: bool,
) -> Dict[str, Any]:
    session_id = _clip_session_id(clip)
    source_dir = source_root / "clips" / session_id
    target_dir = output_root / "clips" / session_id
    source_frames = source_dir / "frames.jsonl"
    target_frames = target_dir / "frames.jsonl"
    samples_path = target_dir / "motion_samples.jsonl"
    diagnostics_path = target_dir / "diagnostics.json"
    if not source_frames.is_file():
        raise FileNotFoundError(f"source frames not found: {source_frames}")

    frames_hash = _sha256(source_frames)
    tracker_type = normalize_tracker_type(
        str(_value(clip, derived_pack, source_pack, "tracker_type", "simple_iou"))
    )
    params = {
        "history_size": int(_value(clip, derived_pack, source_pack, "history_size", 8)),
        "future_steps": int(_value(clip, derived_pack, source_pack, "future_steps", 5)),
        "confidence_threshold": float(_value(clip, derived_pack, source_pack, "confidence_threshold", 0.0)),
        "min_bbox_area_ratio": float(_value(clip, derived_pack, source_pack, "min_bbox_area_ratio", 0.0)),
        "max_bbox_area_ratio": float(_value(clip, derived_pack, source_pack, "max_bbox_area_ratio", 1.0)),
        "tracker_type": tracker_type,
        "tracker_iou_threshold": float(_value(clip, derived_pack, source_pack, "tracker_iou_threshold", 0.3)),
        "max_missed_frames": int(_value(clip, derived_pack, source_pack, "max_missed_frames", 6)),
        "min_track_age": int(_value(clip, derived_pack, source_pack, "min_track_age", 1)),
        "max_velocity_delta_norm": float(_value(clip, derived_pack, source_pack, "max_velocity_delta_norm", 0.0)),
        "sort_second_stage_iou": float(_value(clip, derived_pack, source_pack, "sort_second_stage_iou", 0.15)),
        "sort_high_confidence": float(_value(clip, derived_pack, source_pack, "sort_high_confidence", 0.5)),
        "sort_max_center_distance": float(_value(clip, derived_pack, source_pack, "sort_max_center_distance", 180.0)),
        "center_fallback_distance": float(_value(clip, derived_pack, source_pack, "center_fallback_distance", 0.0)),
        "center_fallback_min_iou": float(_value(clip, derived_pack, source_pack, "center_fallback_min_iou", 0.0)),
        "center_fallback_max_speed": float(_value(clip, derived_pack, source_pack, "center_fallback_max_speed", 0.0)),
        "center_fallback_max_scale_ratio": float(_value(clip, derived_pack, source_pack, "center_fallback_max_scale_ratio", 0.0)),
        "center_fallback_min_velocity_cosine": float(_value(clip, derived_pack, source_pack, "center_fallback_min_velocity_cosine", -1.0)),
        "byte_track_frame_rate": int(_value(clip, derived_pack, source_pack, "byte_track_frame_rate", 30)),
        "byte_track_high_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_high_threshold", 0.25)),
        "byte_track_low_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_low_threshold", 0.10)),
        "byte_track_new_track_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_new_track_threshold", 0.25)),
        "byte_track_buffer": int(_value(clip, derived_pack, source_pack, "byte_track_buffer", 30)),
        "byte_track_match_threshold": float(_value(clip, derived_pack, source_pack, "byte_track_match_threshold", 0.80)),
        "byte_track_fuse_score": bool(_value(clip, derived_pack, source_pack, "byte_track_fuse_score", True)),
    }
    if dry_run:
        planned_clip = {
            "id": str(clip.get("id", session_id)),
            "session_id": session_id,
            "usage": str(clip.get("usage", "train")),
            "scene_tags": list(clip.get("scene_tags", [])),
            "source_frames": str(source_frames),
            "frames": str(target_frames),
            "samples": str(samples_path),
            "frames_sha256": frames_hash,
            "params": params,
            "status": "planned",
        }
        if tracker_contract is not None:
            planned_clip["tracker_contract"] = dict(tracker_contract)
        return planned_clip

    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_frames, target_frames)
    if _sha256(target_frames) != frames_hash or _sha256(source_frames) != frames_hash:
        raise RuntimeError(f"frames integrity check failed for {session_id}")
    source_note = source_dir / "source_note.txt"
    if source_note.is_file():
        shutil.copy2(source_note, target_dir / "source_note.txt")

    frames = load_frames(
        target_frames,
        min_confidence=params["confidence_threshold"],
        min_bbox_area_ratio=params["min_bbox_area_ratio"],
        max_bbox_area_ratio=params["max_bbox_area_ratio"],
    )
    frames_by_session = group_by_session(frames)
    samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=params["history_size"],
        future_size=params["future_steps"],
        iou_threshold=params["tracker_iou_threshold"],
        max_missed_frames=params["max_missed_frames"],
        tracker_type=params["tracker_type"],
        sort_second_stage_iou=params["sort_second_stage_iou"],
        sort_high_confidence=params["sort_high_confidence"],
        sort_max_center_distance=params["sort_max_center_distance"],
        center_fallback_distance=params["center_fallback_distance"],
        center_fallback_min_iou=params["center_fallback_min_iou"],
        center_fallback_max_speed=params["center_fallback_max_speed"],
        center_fallback_max_scale_ratio=params["center_fallback_max_scale_ratio"],
        center_fallback_min_velocity_cosine=params["center_fallback_min_velocity_cosine"],
        byte_track_frame_rate=params["byte_track_frame_rate"],
        byte_track_high_threshold=params["byte_track_high_threshold"],
        byte_track_low_threshold=params["byte_track_low_threshold"],
        byte_track_new_track_threshold=params["byte_track_new_track_threshold"],
        byte_track_buffer=params["byte_track_buffer"],
        byte_track_match_threshold=params["byte_track_match_threshold"],
        byte_track_fuse_score=params["byte_track_fuse_score"],
        min_track_age=params["min_track_age"],
        max_bbox_area_ratio=params["max_bbox_area_ratio"],
        max_velocity_delta_norm=params["max_velocity_delta_norm"],
    )
    save_samples(samples_path, samples)
    track_diagnostics = summarize_track_diagnostics(
        target_frames,
        tracker_type=params["tracker_type"],
        iou_threshold=params["tracker_iou_threshold"],
        max_missed_frames=params["max_missed_frames"],
        max_history=max(params["history_size"] + params["future_steps"], 32),
        short_track_age=params["min_track_age"],
        velocity_jump_threshold=params["max_velocity_delta_norm"],
        min_confidence=params["confidence_threshold"],
        min_bbox_area_ratio=params["min_bbox_area_ratio"],
        max_bbox_area_ratio_filter=params["max_bbox_area_ratio"],
        sort_second_stage_iou=params["sort_second_stage_iou"],
        sort_high_confidence=params["sort_high_confidence"],
        sort_max_center_distance=params["sort_max_center_distance"],
        center_fallback_distance=params["center_fallback_distance"],
        center_fallback_min_iou=params["center_fallback_min_iou"],
        center_fallback_max_speed=params["center_fallback_max_speed"],
        center_fallback_max_scale_ratio=params["center_fallback_max_scale_ratio"],
        center_fallback_min_velocity_cosine=params["center_fallback_min_velocity_cosine"],
        byte_track_frame_rate=params["byte_track_frame_rate"],
        byte_track_high_threshold=params["byte_track_high_threshold"],
        byte_track_low_threshold=params["byte_track_low_threshold"],
        byte_track_new_track_threshold=params["byte_track_new_track_threshold"],
        byte_track_buffer=params["byte_track_buffer"],
        byte_track_match_threshold=params["byte_track_match_threshold"],
        byte_track_fuse_score=params["byte_track_fuse_score"],
    )
    diagnostics = {
        "frames": summarize_frames(target_frames),
        "samples": summarize_samples(samples_path),
        "track_diagnostics": track_diagnostics,
    }
    diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    built_clip = {
        "id": str(clip.get("id", session_id)),
        "session_id": session_id,
        "usage": str(clip.get("usage", "train")),
        "scene_tags": list(clip.get("scene_tags", [])),
        "source_page": str(clip.get("source_page", "")),
        "source_frames": str(source_frames),
        "source_video": str(source_dir / "source.mp4"),
        "frames": str(target_frames),
        "samples": str(samples_path),
        "diagnostics": str(diagnostics_path),
        "frames_sha256": frames_hash,
        "num_frames": len(frames),
        "num_samples": len(samples),
        "params": params,
        "track_diagnostics": track_diagnostics,
        "status": "derived_from_frames",
    }
    if tracker_contract is not None:
        built_clip["tracker_contract"] = dict(tracker_contract)
    return built_clip


def build_derived_pack(
    config_path: Path,
    *,
    output_root_override: Path | None = None,
    include_qualitative: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    config_path = config_path.resolve()
    config = _load_yaml(config_path)
    derived_pack = dict(config.get("derived_pack") or {})
    if not derived_pack:
        raise ValueError(f"missing derived_pack mapping in {config_path}")
    source_config_raw = derived_pack.get("source_pack_config")
    if not source_config_raw:
        raise ValueError("derived_pack.source_pack_config is required")
    source_config_path = _resolve_project_path(source_config_raw)
    source_config = _load_yaml(source_config_path)
    source_pack = dict(source_config.get("pack") or {})
    clips = list(source_config.get("clips") or [])
    if not clips:
        raise ValueError(f"source pack has no clips: {source_config_path}")
    tracker_contract = _resolve_formal_tracker_contract(derived_pack, clips)

    source_root_raw = derived_pack.get("source_root") or source_pack.get("output_root")
    output_root_raw = output_root_override or derived_pack.get("output_root")
    if not source_root_raw or not output_root_raw:
        raise ValueError("derived pack requires source_root and output_root")
    source_root = _resolve_project_path(source_root_raw)
    output_root = _resolve_project_path(output_root_raw)
    _guard_output_root(source_root, output_root)

    built_clips = [
        _build_clip(
            clip=clip,
            source_pack=source_pack,
            derived_pack=derived_pack,
            source_root=source_root,
            output_root=output_root,
            tracker_contract=tracker_contract,
            dry_run=dry_run,
        )
        for clip in clips
    ]
    merged_paths = [
        Path(item["samples"])
        for item in built_clips
        if include_qualitative or str(item.get("usage", "train")).lower() != "qualitative_only"
    ]
    merged_path = output_root / "merged_motion_samples.jsonl"
    merged_count = None if dry_run else _merge_jsonl(merged_paths, merged_path)
    usage_counts = Counter(str(item.get("usage", "train")) for item in built_clips)
    tracker_type = normalize_tracker_type(str(derived_pack.get("tracker_type", source_pack.get("tracker_type", "simple_iou"))))
    manifest_pack: Dict[str, Any] = {
        **derived_pack,
        "tracker_type": tracker_type,
        "source_root": str(source_root),
        "output_root": str(output_root),
    }
    if tracker_contract is not None:
        manifest_pack["tracker_contract"] = dict(tracker_contract)
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "pack": manifest_pack,
        "source_pack": {
            "name": str(source_pack.get("name", source_config_path.stem)),
            "config": str(source_config_path),
            "config_sha256": _sha256(source_config_path),
            "root": str(source_root),
        },
        "include_qualitative": bool(include_qualitative),
        "merged_samples": str(merged_path),
        "merged_sample_count": merged_count,
        "usage_counts": dict(sorted(usage_counts.items())),
        "clips": built_clips,
        "dry_run": bool(dry_run),
    }
    if not dry_run:
        output_root.mkdir(parents=True, exist_ok=True)
        manifest["merged_samples_sha256"] = _sha256(merged_path)
        (output_root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return manifest


def main() -> None:
    args = parse_args()
    manifest = build_derived_pack(
        args.config,
        output_root_override=args.output_root,
        include_qualitative=args.include_qualitative,
        dry_run=args.dry_run,
    )
    print(
        json.dumps(
            {
                "manifest": str(Path(manifest["pack"]["output_root"]) / "manifest.json"),
                "tracker_type": manifest["pack"]["tracker_type"],
                "num_clips": len(manifest["clips"]),
                "merged_sample_count": manifest["merged_sample_count"],
                "dry_run": manifest["dry_run"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
