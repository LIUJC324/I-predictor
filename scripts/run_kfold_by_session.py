from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run K-fold training with by-session splits.")
    p.add_argument("--base-config", type=Path, required=True, help="YAML config to use as base.")
    p.add_argument("--resume-from", type=Path, required=True, help="Checkpoint weights to start from.")
    p.add_argument("--k", type=int, default=5, help="Number of folds.")
    p.add_argument("--epochs", type=int, default=None, help="Override train.epochs for each fold.")
    p.add_argument("--seed", type=int, default=42, help="Seed used to shuffle sessions into folds.")
    p.add_argument(
        "--run-train",
        action="store_true",
        help="Actually execute training for each fold (otherwise only prints fold plan).",
    )
    return p.parse_args()


def load_yaml(path: Path) -> Dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("run_kfold_by_session.py requires PyYAML.") from exc
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(path: Path, payload: Dict) -> None:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("run_kfold_by_session.py requires PyYAML.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def list_sessions_from_jsonl(samples_path: Path) -> List[str]:
    sessions = set()
    with samples_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = row.get("session_id") or row.get("sessionId")
            if isinstance(sid, str) and sid.strip():
                sessions.add(sid.strip())
                continue
            sample_id = row.get("sample_id") or ""
            if isinstance(sample_id, str) and "_" in sample_id:
                sessions.add(sample_id.split("_", 1)[0])
    return sorted(sessions)


def make_folds(sessions: List[str], k: int, seed: int) -> List[List[str]]:
    import random

    if k < 2:
        raise ValueError("k must be >= 2")
    if len(sessions) < k:
        raise ValueError(f"Not enough sessions ({len(sessions)}) for k={k}")
    rng = random.Random(int(seed))
    items = sessions[:]
    rng.shuffle(items)
    folds: List[List[str]] = [[] for _ in range(k)]
    for i, sid in enumerate(items):
        folds[i % k].append(sid)
    # stable ordering within each fold
    return [sorted(f) for f in folds]


def run_one_fold(cfg_path: Path, resume_from: Path, epochs: int | None) -> Tuple[Path, Dict]:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "train_motion_predictor.py"),
        "--config",
        str(cfg_path),
        "--resume-from",
        str(resume_from),
        "--reinit-schedule",
    ]
    if epochs is not None:
        cmd += ["--epochs", str(int(epochs))]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Fold failed.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    # Find run_dir from stdout JSON line
    run_dir = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except Exception:
            continue
        if payload.get("type") == "run_started":
            run_dir = payload.get("run_dir")
            break
    if not run_dir:
        raise RuntimeError(f"Could not parse run_dir from training output.\nSTDOUT:\n{proc.stdout}")
    run_path = PROJECT_ROOT / str(run_dir)
    summary = json.loads((run_path / "training_summary.json").read_text(encoding="utf-8"))
    return run_path, summary


def main() -> None:
    args = parse_args()
    base_cfg = load_yaml(args.base_config.resolve())
    base_cfg.setdefault("data", {})
    base_cfg["data"]["split_mode"] = "by_session"

    samples_path = (PROJECT_ROOT / str(base_cfg["data"]["samples_path"])).resolve()
    sessions = list_sessions_from_jsonl(samples_path)
    folds = make_folds(sessions, k=int(args.k), seed=int(args.seed))

    out_root = PROJECT_ROOT / "outputs" / "kfold_runs" / Path(args.base_config).stem
    out_root.mkdir(parents=True, exist_ok=True)
    plan_path = out_root / "kfold_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "base_config": str(args.base_config),
                "resume_from": str(args.resume_from),
                "k": int(args.k),
                "seed": int(args.seed),
                "epochs": None if args.epochs is None else int(args.epochs),
                "sessions": sessions,
                "folds": folds,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps({"type": "kfold_plan_written", "path": str(plan_path)}, ensure_ascii=False))

    if not args.run_train:
        print(json.dumps({"type": "kfold_preview", "folds": folds}, ensure_ascii=False))
        return

    results = []
    for i, val_sessions in enumerate(folds):
        fold_cfg = json.loads(json.dumps(base_cfg))  # cheap deep copy
        fold_cfg["project_name"] = f"{fold_cfg.get('project_name','i_predictor')}_kfold{i+1}"
        fold_cfg.setdefault("data", {})
        fold_cfg["data"]["val_sessions"] = val_sessions
        fold_cfg["data"].pop("train_sessions", None)
        fold_cfg_path = out_root / f"fold_{i+1}.yaml"
        dump_yaml(fold_cfg_path, fold_cfg)

        print(json.dumps({"type": "kfold_fold_start", "fold": i + 1, "val_sessions": val_sessions}, ensure_ascii=False))
        run_path, summary = run_one_fold(
            cfg_path=fold_cfg_path,
            resume_from=args.resume_from.resolve(),
            epochs=args.epochs,
        )
        best_fde = float(summary["best_fde"])
        results.append({"fold": i + 1, "run_dir": str(run_path), "best_fde": best_fde, "val_sessions": val_sessions})
        print(json.dumps({"type": "kfold_fold_done", "fold": i + 1, "best_fde": best_fde, "run_dir": str(run_path)}, ensure_ascii=False))

    best_fdes = [r["best_fde"] for r in results]
    agg = {
        "k": int(args.k),
        "mean_best_fde": mean(best_fdes),
        "std_best_fde": pstdev(best_fdes) if len(best_fdes) > 1 else 0.0,
        "folds": results,
    }
    (out_root / "kfold_results.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"type": "kfold_done", **agg}, ensure_ascii=False))


if __name__ == "__main__":
    main()

