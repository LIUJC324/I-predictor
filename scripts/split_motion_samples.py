#!/usr/bin/env python3
"""Split motion sample JSONL by session to avoid trajectory leakage."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Input motion_samples.jsonl.")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory for train/val/test JSONL and manifest.")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefix", type=str, default="motion_samples")
    p.add_argument("--pack-config", type=Path, default=None, help="Optional public-video pack config with per-session usage roles.")
    return p.parse_args()


def read_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def session_id(row: Dict[str, Any]) -> str:
    value = row.get("session_id", row.get("sessionId"))
    if value is None or str(value).strip() == "":
        return "__missing_session__"
    return str(value)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def allocate_sessions(sessions: List[str], val_ratio: float, test_ratio: float, seed: int) -> Dict[str, str]:
    if len(sessions) < 2:
        raise ValueError("session split requires at least 2 distinct session_id values")
    rng = random.Random(seed)
    shuffled = sessions[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = int(round(n * max(0.0, min(0.8, test_ratio))))
    n_val = int(round(n * max(0.0, min(0.8, val_ratio))))
    if test_ratio > 0:
        n_test = max(1, n_test)
    if val_ratio > 0:
        n_val = max(1, n_val)
    while n_test + n_val >= n:
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break
    roles: Dict[str, str] = {}
    for sid in shuffled[:n_test]:
        roles[sid] = "test"
    for sid in shuffled[n_test : n_test + n_val]:
        roles[sid] = "val"
    for sid in shuffled[n_test + n_val :]:
        roles[sid] = "train"
    return roles


def load_pack_roles(path: Path, sessions: List[str]) -> Dict[str, str]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    configured: Dict[str, str] = {}
    for clip in cfg.get("clips", []):
        sid = str(clip.get("session_id") or clip.get("id") or "").strip()
        usage = str(clip.get("usage", "train")).strip().lower()
        if usage == "qualitative_only":
            usage = "ignore"
        if sid:
            configured[sid] = usage
    allowed = {"train", "val", "test", "ignore"}
    bad_roles = {sid: role for sid, role in configured.items() if role not in allowed}
    if bad_roles:
        raise ValueError(f"Unknown usage roles in {path}: {bad_roles}")
    missing = [sid for sid in sessions if sid not in configured]
    if missing:
        raise ValueError(f"Sessions missing from pack config usage roles: {missing}")
    return {sid: configured[sid] for sid in sessions}


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    classes: Counter[str] = Counter()
    sessions = set()
    history_lengths: Counter[int] = Counter()
    future_lengths: Counter[int] = Counter()
    for row in rows:
        sessions.add(session_id(row))
        history = row.get("history") or []
        future = row.get("future") or []
        history_lengths[len(history)] += 1
        future_lengths[len(future)] += 1
        if history:
            classes[str(history[-1].get("class_name", "unknown"))] += 1
    return {
        "num_samples": len(rows),
        "num_sessions": len(sessions),
        "class_counts": dict(sorted(classes.items())),
        "history_lengths": {str(k): v for k, v in sorted(history_lengths.items())},
        "future_lengths": {str(k): v for k, v in sorted(future_lengths.items())},
    }


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input.resolve())
    by_session: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_session[session_id(row)].append(row)
    if args.pack_config is not None:
        roles = load_pack_roles(args.pack_config.resolve(), sorted(by_session))
    else:
        roles = allocate_sessions(sorted(by_session), args.val_ratio, args.test_ratio, args.seed)
    splits = {"train": [], "val": [], "test": []}
    ignored: Dict[str, int] = {}
    for sid, bucket in by_session.items():
        role = roles[sid]
        if role == "ignore":
            ignored[sid] = len(bucket)
            continue
        splits[role].extend(bucket)

    output_dir = args.output_dir.resolve()
    paths = {
        split: output_dir / f"{args.prefix}_{split}.jsonl"
        for split in ("train", "val", "test")
    }
    counts = {split: write_jsonl(paths[split], splits[split]) for split in paths}
    manifest = {
        "input": str(args.input.resolve()),
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
        "test_ratio": float(args.test_ratio),
        "pack_config": None if args.pack_config is None else str(args.pack_config.resolve()),
        "session_roles": dict(sorted(roles.items())),
        "ignored_sessions": dict(sorted(ignored.items())),
        "outputs": {split: str(path) for split, path in paths.items()},
        "counts": counts,
        "summary": {split: summarize(splits[split]) for split in splits},
    }
    manifest_path = output_dir / f"{args.prefix}_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "counts": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
