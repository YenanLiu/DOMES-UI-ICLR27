# Copyright 2025
"""Read task_goal / variant fields from ``task_template.json`` for agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_variant_from_template(
    task_folder: str | Path,
    variant_id: int = 1,
) -> dict[str, Any] | None:
  """Return the variant dict for ``variant_id``, or ``None``."""
  path = Path(task_folder) / "task_template.json"
  if not path.is_file():
    return None
  with open(path, encoding="utf-8") as f:
    data = json.load(f)
  for v in data.get("variants") or []:
    if isinstance(v, dict) and v.get("variant_id") == variant_id:
      return v
  variants = data.get("variants") or []
  if variants and isinstance(variants[0], dict):
    return variants[0]
  return None


def load_agent_task_goal(
    task_folder: str | Path,
    variant_id: int = 1,
    prefer_cn: bool = False,
) -> str | None:
  """Return the English task_goal used as the agent instruction."""
  del prefer_cn  # Public templates ship English task_goal only.
  v = load_variant_from_template(task_folder, variant_id)
  if not v:
    return None
  goal = v.get("task_goal")
  return goal if isinstance(goal, str) else None
