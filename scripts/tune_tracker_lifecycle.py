#!/usr/bin/env python3
"""Tune tracker lifecycle parameters on fixed public-video frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_diagnostic_set import load_yaml, resolve_project_path, summarize_track_diagnostics  # noqa: E402
from scripts.build_motion_prediction_dataset import build_samples, group_by_session, load_frames  # noqa: E402
from src.serving import MotionPredictionPipeline, PredictionPipelineConfig  # noqa: E402


FIXED_CLIP_IDS = (
    "mixkit_4401_crosswalk_crowd",
    "mixkit_42039_night_traffic_car_view",
    "mixkit_2026_dark_tunnel",
    "mixkit_4442_times_square_sunny",
)

CANDIDATES: List[Dict[str, Any]] = [
    {
        "label": "simple_iou_baseline",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
    },
    {
        "label": "simple_iou_more_miss",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 10,
        "min_track_age": 8,
    },
    {
        "label": "simple_iou_looser_iou",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.2,
        "max_missed_frames": 10,
        "min_track_age": 8,
    },
    {
        "label": "simple_iou_stricter_iou",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.4,
        "max_missed_frames": 10,
        "min_track_age": 8,
    },
    {
        "label": "simple_iou_center_120",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "center_fallback_distance": 120.0,
        "center_fallback_min_iou": 0.0,
    },
    {
        "label": "simple_iou_center_180",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "center_fallback_distance": 180.0,
        "center_fallback_min_iou": 0.0,
    },
    {
        "label": "simple_iou_center_240",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "center_fallback_distance": 240.0,
        "center_fallback_min_iou": 0.0,
    },
    {
        "label": "simple_iou_center_120_gated",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "center_fallback_distance": 120.0,
        "center_fallback_min_iou": 0.0,
        "center_fallback_max_speed": 1200.0,
        "center_fallback_max_scale_ratio": 2.0,
    },
    {
        "label": "simple_iou_center_180_gated",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "center_fallback_distance": 180.0,
        "center_fallback_min_iou": 0.0,
        "center_fallback_max_speed": 1200.0,
        "center_fallback_max_scale_ratio": 2.0,
    },
    {
        "label": "simple_iou_center_120_gated_strict",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "center_fallback_distance": 120.0,
        "center_fallback_min_iou": 0.0,
        "center_fallback_max_speed": 800.0,
        "center_fallback_max_scale_ratio": 1.5,
    },
    {
        "label": "simple_iou_center_180_gated_strict",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "center_fallback_distance": 180.0,
        "center_fallback_min_iou": 0.0,
        "center_fallback_max_speed": 800.0,
        "center_fallback_max_scale_ratio": 1.5,
    },
    {
        "label": "simple_iou_center_120_motion_consistent",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "center_fallback_distance": 120.0,
        "center_fallback_min_iou": 0.0,
        "center_fallback_max_speed": 800.0,
        "center_fallback_max_scale_ratio": 1.5,
        "center_fallback_min_velocity_cosine": 0.35,
    },
    {
        "label": "simple_iou_center_180_motion_consistent",
        "tracker_type": "simple_iou",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "center_fallback_distance": 180.0,
        "center_fallback_min_iou": 0.0,
        "center_fallback_max_speed": 800.0,
        "center_fallback_max_scale_ratio": 1.5,
        "center_fallback_min_velocity_cosine": 0.35,
    },
    {
        "label": "sort_like_default",
        "tracker_type": "sort_like",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "sort_second_stage_iou": 0.15,
        "sort_high_confidence": 0.5,
        "sort_max_center_distance": 180.0,
    },
    {
        "label": "sort_like_looser",
        "tracker_type": "sort_like",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "sort_second_stage_iou": 0.10,
        "sort_high_confidence": 0.45,
        "sort_max_center_distance": 240.0,
    },
    {
        "label": "byte_track_default",
        "tracker_type": "byte_track",
        "tracker_iou_threshold": 0.3,
        "max_missed_frames": 6,
        "min_track_age": 8,
        "byte_track_frame_rate": 30,
        "byte_track_high_threshold": 0.25,
        "byte_track_low_threshold": 0.10,
        "byte_track_new_track_threshold": 0.25,
        "byte_track_buffer": 30,
        "byte_track_match_threshold": 0.80,
        "byte_track_fuse_score": True,
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "public_video_v2.yaml")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--max-mean-uncertainty", type=float, default=43.215626)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "diagnostics" / "tracker_lifecycle_tuning")
    p.add_argument("--clip", action="append", default=None, help="Optional clip id override; can be repeated.")
    p.add_argument("--candidate", action="append", default=None, help="Candidate label override; baseline is always included.")
    return p.parse_args()


def _load_selected_candidates(selected: Iterable[str] | None) -> List[Dict[str, Any]]:
    if not selected:
        return list(CANDIDATES)
    by_label = {str(candidate["label"]): candidate for candidate in CANDIDATES}
    requested = ["simple_iou_baseline", *[str(label) for label in selected]]
    missing = sorted({label for label in requested if label not in by_label})
    if missing:
        raise ValueError(f"Configured candidate labels not found: {missing}")
    labels: List[str] = []
    for label in requested:
        if label not in labels:
            labels.append(label)
    return [by_label[label] for label in labels]


def _clip_value(clip: Dict[str, Any], pack: Dict[str, Any], key: str, default: Any) -> Any:
    return clip.get(key, pack.get(key, default))


def _candidate_value(candidate: Dict[str, Any], key: str, default: Any) -> Any:
    return candidate.get(key, default)


def _clip_session_id(clip: Dict[str, Any]) -> str:
    return str(clip.get("session_id") or clip["id"])


def _clip_frames_path(output_root: Path, clip: Dict[str, Any]) -> Path:
    return output_root / "clips" / _clip_session_id(clip) / "frames.jsonl"


def _load_selected_clips(cfg: Dict[str, Any], selected: Iterable[str] | None) -> List[Dict[str, Any]]:
    by_id = {str(clip.get("id")): clip for clip in cfg.get("clips", [])}
    ids = list(selected or FIXED_CLIP_IDS)
    missing = [clip_id for clip_id in ids if clip_id not in by_id]
    if missing:
        raise ValueError(f"Configured clip ids not found: {missing}")
    return [by_id[clip_id] for clip_id in ids]


def _candidate_params(candidate: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "tracker_type": str(candidate["tracker_type"]),
        "tracker_iou_threshold": float(candidate["tracker_iou_threshold"]),
        "max_missed_frames": int(candidate["max_missed_frames"]),
        "min_track_age": int(candidate["min_track_age"]),
        "sort_second_stage_iou": float(candidate.get("sort_second_stage_iou", 0.15)),
        "sort_high_confidence": float(candidate.get("sort_high_confidence", 0.5)),
        "sort_max_center_distance": float(candidate.get("sort_max_center_distance", 180.0)),
        "center_fallback_distance": float(candidate.get("center_fallback_distance", 0.0)),
        "center_fallback_min_iou": float(candidate.get("center_fallback_min_iou", 0.0)),
        "center_fallback_max_speed": float(candidate.get("center_fallback_max_speed", 0.0)),
        "center_fallback_max_scale_ratio": float(candidate.get("center_fallback_max_scale_ratio", 0.0)),
        "center_fallback_min_velocity_cosine": float(candidate.get("center_fallback_min_velocity_cosine", -1.0)),
        "byte_track_frame_rate": int(candidate.get("byte_track_frame_rate", 30)),
        "byte_track_high_threshold": float(candidate.get("byte_track_high_threshold", 0.25)),
        "byte_track_low_threshold": float(candidate.get("byte_track_low_threshold", 0.10)),
        "byte_track_new_track_threshold": float(candidate.get("byte_track_new_track_threshold", 0.25)),
        "byte_track_buffer": int(candidate.get("byte_track_buffer", 30)),
        "byte_track_match_threshold": float(candidate.get("byte_track_match_threshold", 0.80)),
        "byte_track_fuse_score": bool(candidate.get("byte_track_fuse_score", True)),
    }


def _status_summary(status_counts: Dict[str, int], num_predictions: int) -> Dict[str, Any]:
    ok_count = int(status_counts.get("ok", 0))
    history_short = int(status_counts.get("history_too_short", 0))
    no_predict = max(0, int(num_predictions) - ok_count)
    return {
        "prediction_status_counts": dict(sorted(status_counts.items())),
        "num_predictions": int(num_predictions),
        "ok_ratio": 0.0 if num_predictions == 0 else ok_count / num_predictions,
        "no_predict_ratio": 0.0 if num_predictions == 0 else no_predict / num_predictions,
        "history_too_short_ratio": 0.0 if num_predictions == 0 else history_short / num_predictions,
    }


def _run_prediction_status(
    *,
    frames_by_session: Dict[str, list],
    candidate: Dict[str, Any],
    pack: Dict[str, Any],
    checkpoint: Path,
    device: str,
    max_mean_uncertainty: float,
) -> Dict[str, Any]:
    params = _candidate_params(candidate)
    pipeline = MotionPredictionPipeline(
        PredictionPipelineConfig(
            checkpoint_path=checkpoint.resolve(),
            device=device,
            tracker_type=params["tracker_type"],
            tracker_iou_threshold=params["tracker_iou_threshold"],
            max_missed_frames=params["max_missed_frames"],
            history_size=int(pack.get("history_size", 8)),
            min_track_age=params["min_track_age"],
            max_bbox_area_ratio=float(pack.get("max_bbox_area_ratio", 1.0)),
            max_velocity_delta_norm=float(pack.get("max_velocity_delta_norm", 0.0)),
            max_mean_uncertainty=float(max_mean_uncertainty),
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
    )
    status_counts: Dict[str, int] = {}
    num_predictions = 0
    track_ids: set[str] = set()
    for session_id, frames in frames_by_session.items():
        pipeline.reset()
        for frame in frames:
            for prediction in pipeline.update(frame):
                status = str(prediction.prediction_status)
                status_counts[status] = status_counts.get(status, 0) + 1
                track_ids.add(f"{session_id}:{prediction.track_id}")
                num_predictions += 1
    summary = _status_summary(status_counts, num_predictions)
    summary["num_tracks"] = len(track_ids)
    return summary


def evaluate_clip(
    *,
    clip: Dict[str, Any],
    pack: Dict[str, Any],
    output_root: Path,
    candidate: Dict[str, Any],
    checkpoint: Path,
    device: str,
    max_mean_uncertainty: float,
) -> Dict[str, Any]:
    frames_path = _clip_frames_path(output_root, clip)
    if not frames_path.is_file():
        raise FileNotFoundError(f"missing frames.jsonl: {frames_path}")
    params = _candidate_params(candidate)
    history_size = int(_clip_value(clip, pack, "history_size", 8))
    future_steps = int(_clip_value(clip, pack, "future_steps", 5))
    min_confidence = float(_clip_value(clip, pack, "confidence_threshold", 0.0))
    min_bbox = float(_clip_value(clip, pack, "min_bbox_area_ratio", 0.0))
    max_bbox = float(_clip_value(clip, pack, "max_bbox_area_ratio", 1.0))
    max_velocity_delta = float(_clip_value(clip, pack, "max_velocity_delta_norm", 0.0))

    frames = load_frames(
        frames_path,
        min_confidence=min_confidence,
        min_bbox_area_ratio=min_bbox,
        max_bbox_area_ratio=max_bbox,
    )
    frames_by_session = group_by_session(frames)
    samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=history_size,
        future_size=future_steps,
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
        max_bbox_area_ratio=max_bbox,
        max_velocity_delta_norm=max_velocity_delta,
    )
    diagnostics = summarize_track_diagnostics(
        frames_path,
        iou_threshold=params["tracker_iou_threshold"],
        max_missed_frames=params["max_missed_frames"],
        max_history=max(history_size + future_steps, 32),
        tracker_type=params["tracker_type"],
        short_track_age=params["min_track_age"],
        velocity_jump_threshold=max_velocity_delta,
        min_confidence=min_confidence,
        min_bbox_area_ratio=min_bbox,
        max_bbox_area_ratio_filter=max_bbox,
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
    prediction = _run_prediction_status(
        frames_by_session=frames_by_session,
        candidate=candidate,
        pack=pack,
        checkpoint=checkpoint,
        device=device,
        max_mean_uncertainty=max_mean_uncertainty,
    )
    return {
        "clip_id": str(clip["id"]),
        "usage": str(clip.get("usage", "")),
        "frames_path": str(frames_path),
        "num_frames": len(frames),
        "num_samples": len(samples),
        "track_diagnostics": diagnostics,
        "prediction": prediction,
    }


def _sum_for_candidate(candidate_result: Dict[str, Any], key: str) -> int:
    total = 0
    for clip in candidate_result.get("clips", []):
        if key == "num_samples":
            total += int(clip.get("num_samples", 0))
        elif key == "velocity_jump_count":
            total += int((clip.get("track_diagnostics") or {}).get("velocity_jump_count", 0))
        elif key == "id_switch_proxy_count":
            total += int((clip.get("track_diagnostics") or {}).get("id_switch_proxy_count", 0))
    return total


def _ratio_delta(candidate: float, baseline: float) -> float:
    if baseline <= 0:
        return 0.0 if candidate <= 0 else float("inf")
    return (candidate - baseline) / baseline


def choose_candidate(report: Dict[str, Any]) -> Dict[str, Any]:
    by_label = {candidate["label"]: candidate for candidate in report["candidates"]}
    baseline = by_label["simple_iou_baseline"]
    crowd_id = "mixkit_4401_crosswalk_crowd"
    base_crowd = next(clip for clip in baseline["clips"] if clip["clip_id"] == crowd_id)
    base_hist_ratio = float(base_crowd["prediction"]["history_too_short_ratio"])
    base_samples = _sum_for_candidate(baseline, "num_samples")
    base_jumps = _sum_for_candidate(baseline, "velocity_jump_count")
    base_switches = _sum_for_candidate(baseline, "id_switch_proxy_count")

    evaluations = []
    for candidate in report["candidates"]:
        crowd = next(clip for clip in candidate["clips"] if clip["clip_id"] == crowd_id)
        hist_ratio = float(crowd["prediction"]["history_too_short_ratio"])
        hist_drop = 0.0 if base_hist_ratio <= 0 else (base_hist_ratio - hist_ratio) / base_hist_ratio
        sample_drop = 0.0 if base_samples <= 0 else (base_samples - _sum_for_candidate(candidate, "num_samples")) / base_samples
        jump_worse = _ratio_delta(float(_sum_for_candidate(candidate, "velocity_jump_count")), float(base_jumps))
        switch_worse = _ratio_delta(float(_sum_for_candidate(candidate, "id_switch_proxy_count")), float(base_switches))
        passed = (
            hist_drop >= 0.20
            and sample_drop <= 0.15
            and jump_worse <= 0.10
            and switch_worse <= 0.10
        )
        evaluations.append(
            {
                "label": candidate["label"],
                "crowd_history_too_short_drop": hist_drop,
                "sample_drop": sample_drop,
                "velocity_jump_worsening": jump_worse,
                "id_switch_proxy_worsening": switch_worse,
                "passed": passed,
            }
        )
    passed_items = [item for item in evaluations if item["passed"] and item["label"] != "simple_iou_baseline"]
    if not passed_items:
        return {
            "selected_label": "simple_iou_baseline",
            "should_update_config": False,
            "reason": "No candidate met the fixed lifecycle tuning rule.",
            "evaluations": evaluations,
        }
    selected = max(passed_items, key=lambda item: item["crowd_history_too_short_drop"])
    return {
        "selected_label": selected["label"],
        "should_update_config": True,
        "reason": "Candidate met the fixed lifecycle tuning rule.",
        "evaluations": evaluations,
    }


def write_markdown(report: Dict[str, Any], path: Path) -> None:
    lines = [
        "# Tracker Lifecycle Tuning",
        "",
        f"- Config: `{report['config']}`",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Max mean uncertainty: `{report['max_mean_uncertainty']}`",
        f"- Recommendation: `{report['recommendation']['selected_label']}`",
        f"- Update config: `{report['recommendation']['should_update_config']}`",
        f"- Reason: {report['recommendation']['reason']}",
        "",
        "## Selection Rule",
        "",
        "- Crowd `history_too_short` ratio must drop by at least 20%.",
        "- Total val/test sample count must drop by no more than 15%.",
        "- Velocity jump and ID switch proxy must not worsen by more than 10%.",
        "",
        "## Candidate Summary",
        "",
        "| Candidate | Crowd history short drop | Sample drop | Jump worse | Switch worse | Passed |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for item in report["recommendation"]["evaluations"]:
        lines.append(
            "| {label} | {hist:.2%} | {sample:.2%} | {jump:.2%} | {switch:.2%} | {passed} |".format(
                label=item["label"],
                hist=float(item["crowd_history_too_short_drop"]),
                sample=float(item["sample_drop"]),
                jump=float(item["velocity_jump_worsening"]),
                switch=float(item["id_switch_proxy_worsening"]),
                passed="yes" if item["passed"] else "no",
            )
        )
    lines.extend(["", "## Clip Metrics", ""])
    for candidate in report["candidates"]:
        lines.append(f"### {candidate['label']}")
        lines.append("")
        lines.append("| Clip | Samples | Tracks | Short ratio | Avg age | Jumps | Switch proxy | OK ratio | History short ratio | No-predict ratio |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for clip in candidate["clips"]:
            diag = clip["track_diagnostics"]
            pred = clip["prediction"]
            lines.append(
                "| {clip} | {samples} | {tracks} | {short:.4f} | {age:.2f} | {jumps} | {switches} | {ok:.4f} | {hist:.4f} | {nopred:.4f} |".format(
                    clip=clip["clip_id"],
                    samples=int(clip["num_samples"]),
                    tracks=int(diag.get("num_tracks", 0)),
                    short=float(diag.get("short_track_ratio", 0.0)),
                    age=float(diag.get("average_track_age", 0.0)),
                    jumps=int(diag.get("velocity_jump_count", 0)),
                    switches=int(diag.get("id_switch_proxy_count", 0)),
                    ok=float(pred.get("ok_ratio", 0.0)),
                    hist=float(pred.get("history_too_short_ratio", 0.0)),
                    nopred=float(pred.get("no_predict_ratio", 0.0)),
                )
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config.resolve())
    pack = dict(cfg.get("pack") or {})
    output_root = resolve_project_path(pack.get("output_root", "datasets/motion_samples/public_video_v2"))
    clips = _load_selected_clips(cfg, args.clip)
    candidates = _load_selected_candidates(args.candidate)
    report: Dict[str, Any] = {
        "config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "output_root": str(output_root),
        "clip_ids": [str(clip["id"]) for clip in clips],
        "max_mean_uncertainty": float(args.max_mean_uncertainty),
        "candidates": [],
    }
    for candidate in candidates:
        candidate_result: Dict[str, Any] = {
            "label": str(candidate["label"]),
            "params": _candidate_params(candidate),
            "clips": [],
        }
        for clip in clips:
            candidate_result["clips"].append(
                evaluate_clip(
                    clip=clip,
                    pack=pack,
                    output_root=output_root,
                    candidate=candidate,
                    checkpoint=args.checkpoint,
                    device=args.device,
                    max_mean_uncertainty=args.max_mean_uncertainty,
                )
            )
        report["candidates"].append(candidate_result)
    report["recommendation"] = choose_candidate(report)
    args.output_dir.resolve().mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir.resolve() / "tracker_lifecycle_tuning.json"
    md_path = args.output_dir.resolve() / "tracker_lifecycle_tuning.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, md_path)
    print(
        json.dumps(
            {
                "json": str(json_path),
                "markdown": str(md_path),
                "selected_label": report["recommendation"]["selected_label"],
                "should_update_config": report["recommendation"]["should_update_config"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
