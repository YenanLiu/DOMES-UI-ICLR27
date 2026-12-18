# Copyright 2025 The android_world Authors.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""LH_v1 support for ``server.android_server`` (``ROLLOUT_MODE`` unset / 0).

By default the standard FastAPI server registers LH_v1 task classes for
``/task/initialize`` and ``/task/initialize_with_params`` lookups without putting
them in the initial ``create_suite`` bundle (stock AndroidWorld suite unchanged).

Opt-out (rare): set ``ANDROID_STANDARD_SERVER_DISABLE_LH_V1=1`` (or ``true``),
or ``ANDROID_STANDARD_SERVER_ENABLE_LH_V1=0`` / ``false``.
"""

from __future__ import annotations

import os
from typing import Any


def standard_server_lh_v1_enabled() -> bool:
  """Whether to attach LH_v1 class registry to the standard server (default: on)."""
  if os.environ.get("ANDROID_STANDARD_SERVER_DISABLE_LH_V1", "").strip().lower() in (
      "1",
      "true",
      "yes",
      "on",
  ):
    return False
  v = os.environ.get("ANDROID_STANDARD_SERVER_ENABLE_LH_V1", "").strip().lower()
  if v in ("0", "false", "no", "off"):
    return False
  return True


def lh_v1_registry_dict() -> dict[str, type[Any]]:
  """Maps LH_v1 task class name -> class (``aw_imit`` TaskEval subclasses)."""
  from aw_imit.aw_task_imit.task_evals.long_horizon import lh_v1

  return {cls.__name__: cls for cls in lh_v1.LH_V1_TASK_CLASSES}
