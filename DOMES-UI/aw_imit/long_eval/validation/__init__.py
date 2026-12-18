# Copyright 2025
"""Load custom_params from task_template.json and score with lh_v1_scoring."""

from __future__ import annotations

from typing import Any

__all__ = [
    "iter_lh_v1_task_folders",
    "load_eval_params_for_each_lh_v1_task",
    "load_eval_params_from_task_template",
    "score_lh_v1_from_template",
]


def __getattr__(name: str) -> Any:
  if name in __all__:
    from aw_imit.long_eval.validation import template_params as m

    return getattr(m, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
