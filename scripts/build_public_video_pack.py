#!/usr/bin/env python3
"""Build a configured public-video pseudo-label pack."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_diagnostic_set import summarize_frames, summarize_samples, summarize_track_diagnostics  # noqa: E402


def load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def resolve_project_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "public_video_v2.yaml")
    p.add_argument("--output-root", type=Path, default=None, help="Override pack.output_root.")
    p.add_argument("--max-frames", type=int, default=None, help="Override per-clip frame cap.")
    p.add_argument("--yolo-model", type=str, default=None, help="Override pack.yolo_model.")
    p.add_argument("--device", type=str, default="cpu", help="YOLO device.")
    p.add_argument("--skip-download", action="store_true", help="Reuse existing source.mp4.")
    p.add_argument("--rebuild-from-frames-only", action="store_true", help="Reuse frames.jsonl, rebuild samples, and merge.")
    p.add_argument("--include-qualitative", action="store_true", help="Include qualitative_only clips in merged samples.")
    p.add_argument("--dry-run", action="store_true", help="Print planned operations without running download/YOLO.")
    return p.parse_args()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fp:
        fp.write(resp.read())


def _clip_value(clip: Dict[str, Any], pack: Dict[str, Any], key: str, default: Any) -> Any:
    return clip.get(key, pack.get(key, default))


def _session_id(clip: Dict[str, Any]) -> str:
    return str(clip.get("session_id") or clip["id"])


def _clip_dir(output_root: Path, clip: Dict[str, Any]) -> Path:
    return output_root / "clips" / _session_id(clip)


def _sample_paths_for_merge(output_root: Path, clips: Iterable[Dict[str, Any]], include_qualitative: bool) -> List[Path]:
    paths: List[Path] = []
    for clip in clips:
        usage = str(clip.get("usage", "train")).strip().lower()
        if usage == "qualitative_only" and not include_qualitative:
            continue
        paths.append(_clip_dir(output_root, clip) / "motion_samples.jsonl")
    return paths


def _run(cmd: List[str], *, dry_run: bool) -> None:
    print(json.dumps({"cmd": cmd, "dry_run": dry_run}, ensure_ascii=False))
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def _build_diagnostics(
    *,
    clip: Dict[str, Any],
    pack: Dict[str, Any],
    frames_path: Path,
    samples_path: Path,
    diagnostics_path: Path,
    dry_run: bool,
) -> Dict[str, Any]:
    if dry_run:
        return {"path": str(diagnostics_path), "status": "planned"}
    diagnostics = {
        "path": str(diagnostics_path),
        "frames": summarize_frames(frames_path),
        "samples": summarize_samples(samples_path),
        "track_diagnostics": summarize_track_diagnostics(
            frames_path,
            iou_threshold=float(_clip_value(clip, pack, "tracker_iou_threshold", 0.3)),
            max_missed_frames=int(_clip_value(clip, pack, "max_missed_frames", 6)),
            max_history=max(
                int(_clip_value(clip, pack, "history_size", 8))
                + int(_clip_value(clip, pack, "future_steps", 5)),
                32,
            ),
            tracker_type=str(_clip_value(clip, pack, "tracker_type", "simple_iou")),
            short_track_age=int(_clip_value(clip, pack, "min_track_age", 1)),
            velocity_jump_threshold=float(_clip_value(clip, pack, "max_velocity_delta_norm", 0.0)),
            min_confidence=float(_clip_value(clip, pack, "confidence_threshold", 0.0)),
            min_bbox_area_ratio=float(_clip_value(clip, pack, "min_bbox_area_ratio", 0.0)),
            max_bbox_area_ratio_filter=float(_clip_value(clip, pack, "max_bbox_area_ratio", 1.0)),
            sort_second_stage_iou=float(_clip_value(clip, pack, "sort_second_stage_iou", 0.15)),
            sort_high_confidence=float(_clip_value(clip, pack, "sort_high_confidence", 0.5)),
            sort_max_center_distance=float(_clip_value(clip, pack, "sort_max_center_distance", 180.0)),
            center_fallback_distance=float(_clip_value(clip, pack, "center_fallback_distance", 0.0)),
            center_fallback_min_iou=float(_clip_value(clip, pack, "center_fallback_min_iou", 0.0)),
            center_fallback_max_speed=float(_clip_value(clip, pack, "center_fallback_max_speed", 0.0)),
            center_fallback_max_scale_ratio=float(_clip_value(clip, pack, "center_fallback_max_scale_ratio", 0.0)),
            center_fallback_min_velocity_cosine=float(_clip_value(clip, pack, "center_fallback_min_velocity_cosine", -1.0)),
        ),
    }
    diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    return diagnostics


def _build_clip(
    *,
    clip: Dict[str, Any],
    pack: Dict[str, Any],
    output_root: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    clip_dir = _clip_dir(output_root, clip)
    video_path = clip_dir / "source.mp4"
    frames_path = clip_dir / "frames.jsonl"
    samples_path = clip_dir / "motion_samples.jsonl"
    diagnostics_path = clip_dir / "diagnostics.json"
    download_url = str(clip.get("download_url") or f"https://assets.mixkit.co/videos/{clip['mixkit_id']}/{clip['mixkit_id']}-720.mp4")

    if args.dry_run:
        status = "planned"
    elif args.rebuild_from_frames_only:
        if not frames_path.is_file():
            raise FileNotFoundError(f"missing frames.jsonl for rebuild: {frames_path}")
        status = "rebuilt_from_frames"
    else:
        if not args.skip_download or not video_path.is_file():
            print(json.dumps({"download": download_url, "dest": str(video_path)}, ensure_ascii=False))
            download(download_url, video_path)
        status = "built_from_video"

    if args.rebuild_from_frames_only:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "rebuild_motion_samples_from_frames.py"),
            "--input",
            str(frames_path),
            "--output",
            str(samples_path),
            "--history",
            str(int(_clip_value(clip, pack, "history_size", 8))),
            "--future",
            str(int(_clip_value(clip, pack, "future_steps", 5))),
            "--tracker-type",
            str(_clip_value(clip, pack, "tracker_type", "simple_iou")),
            "--iou-threshold",
            str(float(_clip_value(clip, pack, "tracker_iou_threshold", 0.3))),
            "--max-missed-frames",
            str(int(_clip_value(clip, pack, "max_missed_frames", 6))),
            "--sort-second-stage-iou",
            str(float(_clip_value(clip, pack, "sort_second_stage_iou", 0.15))),
            "--sort-high-confidence",
            str(float(_clip_value(clip, pack, "sort_high_confidence", 0.5))),
            "--sort-max-center-distance",
            str(float(_clip_value(clip, pack, "sort_max_center_distance", 180.0))),
            "--center-fallback-distance",
            str(float(_clip_value(clip, pack, "center_fallback_distance", 0.0))),
            "--center-fallback-min-iou",
            str(float(_clip_value(clip, pack, "center_fallback_min_iou", 0.0))),
            "--center-fallback-max-speed",
            str(float(_clip_value(clip, pack, "center_fallback_max_speed", 0.0))),
            "--center-fallback-max-scale-ratio",
            str(float(_clip_value(clip, pack, "center_fallback_max_scale_ratio", 0.0))),
            "--center-fallback-min-velocity-cosine",
            str(float(_clip_value(clip, pack, "center_fallback_min_velocity_cosine", -1.0))),
            "--min-confidence",
            str(float(_clip_value(clip, pack, "confidence_threshold", 0.35))),
            "--min-bbox-area-ratio",
            str(float(_clip_value(clip, pack, "min_bbox_area_ratio", 0.0))),
            "--max-bbox-area-ratio",
            str(float(_clip_value(clip, pack, "max_bbox_area_ratio", 1.0))),
            "--min-track-age",
            str(int(_clip_value(clip, pack, "min_track_age", 1))),
            "--max-velocity-delta-norm",
            str(float(_clip_value(clip, pack, "max_velocity_delta_norm", 0.0))),
        ]
    else:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "public_video_to_motion_finetune.py"),
            "--video",
            str(video_path),
            "--output-dir",
            str(clip_dir),
            "--session-id",
            _session_id(clip),
            "--max-frames",
            str(int(args.max_frames or _clip_value(clip, pack, "max_frames", 450))),
            "--yolo-model",
            str(args.yolo_model or _clip_value(clip, pack, "yolo_model", "yolo11n.pt")),
            "--device",
            str(args.device),
            "--conf",
            str(float(_clip_value(clip, pack, "confidence_threshold", 0.35))),
            "--min-bbox-area-ratio",
            str(float(_clip_value(clip, pack, "min_bbox_area_ratio", 0.0))),
            "--max-bbox-area-ratio",
            str(float(_clip_value(clip, pack, "max_bbox_area_ratio", 1.0))),
            "--history",
            str(int(_clip_value(clip, pack, "history_size", 8))),
            "--future",
            str(int(_clip_value(clip, pack, "future_steps", 5))),
            "--tracker-type",
            str(_clip_value(clip, pack, "tracker_type", "simple_iou")),
            "--tracker-iou-threshold",
            str(float(_clip_value(clip, pack, "tracker_iou_threshold", 0.3))),
            "--max-missed-frames",
            str(int(_clip_value(clip, pack, "max_missed_frames", 6))),
            "--sort-second-stage-iou",
            str(float(_clip_value(clip, pack, "sort_second_stage_iou", 0.15))),
            "--sort-high-confidence",
            str(float(_clip_value(clip, pack, "sort_high_confidence", 0.5))),
            "--sort-max-center-distance",
            str(float(_clip_value(clip, pack, "sort_max_center_distance", 180.0))),
            "--center-fallback-distance",
            str(float(_clip_value(clip, pack, "center_fallback_distance", 0.0))),
            "--center-fallback-min-iou",
            str(float(_clip_value(clip, pack, "center_fallback_min_iou", 0.0))),
            "--center-fallback-max-speed",
            str(float(_clip_value(clip, pack, "center_fallback_max_speed", 0.0))),
            "--center-fallback-max-scale-ratio",
            str(float(_clip_value(clip, pack, "center_fallback_max_scale_ratio", 0.0))),
            "--center-fallback-min-velocity-cosine",
            str(float(_clip_value(clip, pack, "center_fallback_min_velocity_cosine", -1.0))),
            "--min-track-age",
            str(int(_clip_value(clip, pack, "min_track_age", 1))),
            "--max-velocity-delta-norm",
            str(float(_clip_value(clip, pack, "max_velocity_delta_norm", 0.0))),
            "--skip-train",
        ]
    _run(cmd, dry_run=args.dry_run)
    if not args.dry_run and not samples_path.is_file():
        raise RuntimeError(f"missing motion samples after clip build: {samples_path}")

    source_note = clip_dir / "source_note.txt"
    if not args.dry_run:
        note = [
            f"title: {clip.get('title', '')}",
            f"source_page: {clip.get('source_page', '')}",
            f"download_url: {download_url}",
            f"license: {pack.get('license_note', '')}",
            f"usage: {clip.get('usage', 'train')}",
            "scene_tags: " + ", ".join(str(tag) for tag in clip.get("scene_tags", [])),
        ]
        source_note.write_text("\n".join(note) + "\n", encoding="utf-8")

    diagnostics = _build_diagnostics(
        clip=clip,
        pack=pack,
        frames_path=frames_path,
        samples_path=samples_path,
        diagnostics_path=diagnostics_path,
        dry_run=args.dry_run,
    )

    return {
        "id": clip["id"],
        "session_id": _session_id(clip),
        "title": clip.get("title", ""),
        "usage": clip.get("usage", "train"),
        "scene_tags": list(clip.get("scene_tags", [])),
        "source_page": clip.get("source_page", ""),
        "download_url": download_url,
        "frames": str(frames_path),
        "samples": str(samples_path),
        "diagnostics": str(diagnostics_path),
        "frames_summary": diagnostics.get("frames", {}),
        "samples_summary": diagnostics.get("samples", {}),
        "track_diagnostics": diagnostics.get("track_diagnostics", {}),
        "status": status,
    }


def _merge_samples(output_root: Path, sample_paths: List[Path], *, dry_run: bool) -> Path:
    merged = output_root / "merged_motion_samples.jsonl"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "merge_motion_samples_jsonl.py"),
        "--output",
        str(merged),
        "--inputs",
        *[str(path) for path in sample_paths],
    ]
    _run(cmd, dry_run=dry_run)
    return merged


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config.resolve())
    pack = dict(cfg.get("pack") or {})
    clips = list(cfg.get("clips") or [])
    if not clips:
        raise ValueError(f"No clips configured in {args.config}")
    output_root = resolve_project_path(args.output_root or pack.get("output_root", "datasets/motion_samples/public_video_v2"))
    if not args.dry_run:
        output_root.mkdir(parents=True, exist_ok=True)

    built_clips = [
        _build_clip(clip=clip, pack=pack, output_root=output_root, args=args)
        for clip in clips
    ]
    sample_paths = _sample_paths_for_merge(output_root, clips, args.include_qualitative)
    merged = _merge_samples(output_root, sample_paths, dry_run=args.dry_run)
    usage_counts = Counter(str(item.get("usage", "train")) for item in built_clips)
    tag_counts: Counter[str] = Counter()
    for item in built_clips:
        tag_counts.update(str(tag) for tag in item.get("scene_tags", []))

    manifest = {
        "pack": pack,
        "config": str(args.config.resolve()),
        "output_root": str(output_root),
        "merged_samples": str(merged),
        "include_qualitative": bool(args.include_qualitative),
        "clips": built_clips,
        "usage_counts": dict(sorted(usage_counts.items())),
        "scene_tag_counts": dict(sorted(tag_counts.items())),
    }
    manifest_path = output_root / "manifest.json"
    if not args.dry_run:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "merged_samples": str(merged),
                "num_clips": len(built_clips),
                "dry_run": bool(args.dry_run),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
