from __future__ import annotations

import argparse
import json
import re
import sys
from importlib import metadata
from pathlib import Path
from typing import Callable, Mapping, Sequence


DEFAULT_PINS: dict[str, str] = {
    "numpy": "2.2.6",
    "torch": "2.11.0",
    "PyYAML": "6.0.3",
    "opencv-python": "4.13.0.92",
    "ultralytics": "8.4.37",
    "lap": "0.5.13",
    "psutil": "7.2.2",
    "tensorboard": "2.20.0",
}
_EXACT_REQUIREMENT = re.compile(r"([A-Za-z0-9_.-]+)==([^\s]+)")


def load_exact_constraints(path: str | Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = _EXACT_REQUIREMENT.fullmatch(line)
        if match is None:
            raise ValueError(f"constraint line {line_number} must use one exact name==version pin")
        name, version = match.groups()
        if name in result:
            raise ValueError(f"duplicate constraint: {name}")
        result[name] = version
    if not result:
        raise ValueError("constraint file contains no exact pins")
    return result


def _version_matches(name: str, installed: str, expected: str) -> bool:
    if name == "torch":
        return installed.split("+", 1)[0] == expected
    return installed == expected


def verify_environment(
    *,
    python_version: Sequence[int] | None = None,
    pins: Mapping[str, str] | None = None,
    version_reader: Callable[[str], str] = metadata.version,
) -> dict[str, object]:
    version = tuple(python_version or sys.version_info[:3])
    expected = dict(pins or DEFAULT_PINS)
    checks: list[dict[str, object]] = [
        {
            "name": "python",
            "expected": "3.11.x",
            "installed": ".".join(str(item) for item in version[:3]),
            "status": "pass" if version[:2] == (3, 11) else "fail",
        }
    ]
    for name, expected_version in expected.items():
        try:
            installed = str(version_reader(name))
        except Exception as exc:
            checks.append(
                {
                    "name": name,
                    "expected": expected_version,
                    "installed": None,
                    "status": "fail",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        checks.append(
            {
                "name": name,
                "expected": expected_version,
                "installed": installed,
                "status": (
                    "pass" if _version_matches(name, installed, expected_version) else "fail"
                ),
            }
        )
    return {
        "artifact_kind": "research_prototype_environment_preflight",
        "schema_version": 1,
        "status": "pass" if all(item["status"] == "pass" for item in checks) else "fail",
        "checks": checks,
        "notes": [
            "PyTorch accelerator/local build suffixes are allowed only when the base version matches.",
            "This environment lock supports research reproducibility, not production safety certification.",
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the Python 3.11 research release environment.")
    parser.add_argument("--constraints", type=Path)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pins = load_exact_constraints(args.constraints) if args.constraints else DEFAULT_PINS
    report = verify_environment(pins=pins)
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded, encoding="utf-8", newline="\n")
    print(encoded, end="")
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
