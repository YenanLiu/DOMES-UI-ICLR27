"""Report mean scores for a complete DataScope run."""

import argparse
import json
from pathlib import Path
from statistics import fmean


def summarize(root: Path):
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    expected = set(run["tasks"])
    paths = sorted(root.glob("*/traj.json"))
    rows = {}
    for path in paths:
        name = path.parent.name
        if name in rows:
            raise ValueError(f"Duplicate task {name}. Select a single run directory.")
        data = json.loads(path.read_text(encoding="utf-8"))
        rows[name] = data.get("0", {})
    if not expected:
        raise ValueError(f"No task records under {root}")
    if set(rows) - expected:
        raise ValueError("Unexpected results outside the task manifest.")
    valid = [row for row in rows.values() if "score" in row]
    missing = sorted(name for name in expected if "score" not in rows.get(name, {}))
    print(f"Scored {len(valid)}/{len(expected)}")
    if missing:
        raise ValueError(f"Missing scores for {', '.join(missing)}")
    metrics = {"score": [r["score"] for r in valid]}
    for key in ("task_binary", "app_binary", "app_jaccard"):
        metrics[key] = [r["all_scores"][key] for r in valid]
    for name, values in metrics.items():
        if not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid score for {name}")
        print(f"{name:<14} {fmean(values):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory")
    try:
        summarize(parser.parse_args().root)
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc)) from None
