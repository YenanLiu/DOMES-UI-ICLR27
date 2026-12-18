# Copyright 2025
"""Build custom_params from task_template.json for TaskEval and lh_v1_scoring."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aw_imit.task_init_utils import (
    convert_to_custom_params,
    load_init_data_from_template,
    strip_task_folder_variant_suffix,
)

if TYPE_CHECKING:
  from aw_imit.aw_task_imit.env import interface  # noqa: F401

_LH_VERSION_PREFIX = "LH_v"
_SEED_ONLY_KEYS = frozenset({"seed", "task_idx", "task_goal"})


def _auto_inject_rule_validation(
    task_folder: str | Path,
    variant_id: int,
    params: dict[str, Any],
) -> None:
  """If *rule_validation* is absent, derive it from *expected_output* via GT cascade enrichment."""
  task_folder = Path(task_folder)
  template_file = task_folder / "task_template.json"
  if not template_file.exists():
    return
  with open(template_file, encoding="utf-8") as f:
    data = json.load(f)

  from aw_imit.gt_data_checking.dispatch import enrich_lh_task_template

  enrich_lh_task_template(data)

  for v in data.get("variants", []):
    if v.get("variant_id") == variant_id:
      rv = (v.get("init_data") or {}).get("custom_params", {}).get("rule_validation")
      if rv:
        params["rule_validation"] = rv
      return


def _has_lh_task_templates(root: Path) -> bool:
  if not root.is_dir():
    return False
  try:
    for p in root.iterdir():
      if p.is_dir() and (p / "task_template.json").is_file():
        return True
  except OSError:
    return False
  return False


def default_lh_imitation_parent() -> Path:
  """Parent of ``LH_v0`` / ``LH_v1`` / … (``task_imitation``)."""
  env_root = os.environ.get("AW_LH_TASK_IMITATION_ROOT")
  candidates: list[Path] = []
  if env_root:
    candidates.append(Path(env_root))
  candidates.append(Path.cwd() / "task_imitation")
  candidates.append(Path("/android_world") / "task_imitation")
  for c in candidates:
    if c.is_dir():
      return c
  return Path("/android_world") / "task_imitation"


def default_lh_v1_root() -> Path:
  """Fallback LH version dir when the client omits ``lh_root``.

  Prefer an explicit ``$AW_LH_V1_ROOT``. Otherwise LH_v1 under the imitation
  parent. Callers that know the batch (v0/v2/v3) must pass ``lh_root``.
  """
  env_root = os.environ.get("AW_LH_V1_ROOT")
  parent = default_lh_imitation_parent()
  candidates: list[Path] = []
  if env_root:
    candidates.append(Path(env_root))
  candidates.append(parent / "LH_v1")
  candidates.append(Path.cwd() / "task_imitation" / "LH_v1")
  candidates.append(Path("/android_world") / "task_imitation" / "LH_v1")
  for c in candidates:
    if _has_lh_task_templates(c):
      return c
  raise FileNotFoundError(
      f"Could not locate an LH template root (tried: {[str(c) for c in candidates]!r}). "
      "Pass lh_root on /task/initialize, or set $AW_LH_V1_ROOT / $AW_LH_TASK_IMITATION_ROOT."
  )


def resolve_lh_root(lh_root: str | Path | None = None) -> Path:
  """Map a client/host LH version path onto a directory that exists here."""
  if lh_root is None or str(lh_root).strip() == "":
    return default_lh_v1_root()

  raw = Path(str(lh_root).strip()).expanduser()
  parent = default_lh_imitation_parent()
  candidates: list[Path] = []

  def _add(p: Path) -> None:
    if p not in candidates:
      candidates.append(p)

  _add(raw)
  if not raw.is_absolute():
    _add(Path.cwd() / raw)
    _add(Path("/android_world") / raw)
    _add(parent / raw)
    _add(parent / raw.name)

  name = raw.name
  rel: Path | None = None
  parts = raw.parts
  for i, part in enumerate(parts):
    if part == "task_imitation" and i + 1 < len(parts):
      rel = Path("task_imitation") / parts[i + 1]
      name = parts[i + 1]
      break
  if name.startswith(_LH_VERSION_PREFIX):
    _add(parent / name)
    _add(Path.cwd() / "task_imitation" / name)
    _add(Path("/android_world") / "task_imitation" / name)
  if rel is not None:
    _add(Path.cwd() / rel)
    _add(Path("/android_world") / rel)

  for c in candidates:
    if _has_lh_task_templates(c):
      return c.resolve()
  raise FileNotFoundError(
      f"Could not locate LH root {lh_root!r} (tried: {[str(c) for c in candidates]!r})."
  )


def resolve_lh_task_folder(
    lh_root: str | Path,
    task_type: str,
    variant_id: int = 1,
) -> Path:
  """Find the task folder under *lh_root* (names with or without ``_1``)."""
  root = Path(lh_root)
  t = str(task_type).strip()
  base = strip_task_folder_variant_suffix(t)
  ordered: list[Path] = []
  for cand in (
      root / t,
      root / f"{base}_{variant_id}",
      root / base,
  ):
    if cand not in ordered:
      ordered.append(cand)
  for folder in ordered:
    if folder.is_dir() and (folder / "task_template.json").is_file():
      return folder
  for folder in iter_lh_v1_task_folders(root):
    if strip_task_folder_variant_suffix(folder.name) == base:
      return folder
  raise FileNotFoundError(
      f"LH template missing for {task_type!r} under {root} "
      f"(tried {[str(c / 'task_template.json') for c in ordered]})"
  )


def inject_rule_validation_for_lh_task(
    task_type: str,
    params: dict[str, Any],
    *,
    lh_v1_root: str | Path | None = None,
    variant_id: int = 1,
) -> None:
  """Populate ``params['rule_validation']`` from the LH template on disk.

  Looks up ``<resolved_lh_root>/<TaskName>[_<variant_id>]/task_template.json``
  so LH_v0 (bare folder names) and LH_v1 (``TaskName_1``) both work.
  """
  root = resolve_lh_root(lh_v1_root)
  template_file = resolve_lh_task_folder(root, task_type, variant_id) / "task_template.json"
  with open(template_file, encoding="utf-8") as f:
    data = json.load(f)

  from aw_imit.gt_data_checking.dispatch import enrich_lh_task_template

  enrich_lh_task_template(data)

  for v in data.get("variants") or []:
    if not isinstance(v, dict) or v.get("variant_id") != variant_id:
      continue
    rv = (v.get("init_data") or {}).get("custom_params", {}).get("rule_validation")
    if not rv:
      raise ValueError(
          f"GT cascade for {task_type!r} did not produce rule_validation "
          f"from expected_output (template: {template_file})."
      )
    params["rule_validation"] = rv
    return

  raise ValueError(
      f"variant_id={variant_id!r} not found in {template_file}"
  )


def usable_client_rule_validation(rv: Any) -> bool:
  """True if the client sent a graders-ready ``rule_validation`` we can trust."""
  if not isinstance(rv, dict):
    return False
  if rv.get("legacy_success_if_initialized"):
    return True
  rules = rv.get("rules")
  return isinstance(rules, list) and len(rules) > 0


def is_lh_v1_task_class(task_class: Any) -> bool:
  """True if *task_class* is an LH long-horizon ``TaskEval`` subclass."""
  try:
    from aw_imit.aw_task_imit.task_evals.long_horizon.lh_v1 import _LhV1Task
  except ImportError:
    return False
  return isinstance(task_class, type) and issubclass(task_class, _LhV1Task)


def load_lh_template_params(
    task_type: str,
    *,
    lh_root: str | Path | None = None,
    variant_id: int = 1,
) -> dict[str, Any]:
  """Load full ``custom_params`` (seed + grader + task_goal) for one LH task."""
  root = resolve_lh_root(lh_root)
  folder = resolve_lh_task_folder(root, task_type, variant_id)
  params = load_eval_params_from_task_template(folder, variant_id=variant_id)
  if not params:
    raise ValueError(
        f"LH template for {task_type!r} has no usable init_data (folder: {folder})."
    )
  return params


def prepare_lh_custom_params(
    task_type: str,
    custom_params: dict[str, Any] | None,
    *,
    lh_root: str | Path | None = None,
    variant_id: int = 1,
) -> dict[str, Any]:
  """Build LH ``custom_params`` for initialize.

  Empty (or seed-only) client params → load the full template for *lh_root*.
  Otherwise keep client seed data and inject ``rule_validation`` / ``task_goal``
  from that same version so seed and grade cannot drift across LH_v0..v3.
  """
  params = dict(custom_params or {})
  meaningful = {k: v for k, v in params.items() if k not in _SEED_ONLY_KEYS}
  if not meaningful:
    loaded = load_lh_template_params(
        task_type, lh_root=lh_root, variant_id=variant_id
    )
    if "seed" in params:
      loaded["seed"] = params["seed"]
    elif "seed" not in loaded:
      loaded["seed"] = random.randint(0, 2**32 - 1)
    return loaded

  if not usable_client_rule_validation(params.get("rule_validation")):
    params.pop("rule_validation", None)
    inject_rule_validation_for_lh_task(
        task_type, params, lh_v1_root=lh_root, variant_id=variant_id
    )
  if not params.get("task_goal"):
    from aw_imit.long_eval.template_meta import load_agent_task_goal

    folder = resolve_lh_task_folder(resolve_lh_root(lh_root), task_type, variant_id)
    goal = load_agent_task_goal(folder, variant_id)
    if goal:
      params["task_goal"] = goal
  if "seed" not in params:
    params["seed"] = random.randint(0, 2**32 - 1)
  return params


def load_eval_params_from_task_template(
    task_folder: str | Path,
    variant_id: int = 1,
    *,
    data_source: str | None = None,
) -> dict[str, Any] | None:
  """Load init_data from task_template.json and convert it to custom_params."""
  init = load_init_data_from_template(
      str(task_folder), variant_id=variant_id, data_source=data_source
  )
  if not init:
    return None
  params = convert_to_custom_params(init)
  if not params:
    return None

  if "rule_validation" not in params:
    _auto_inject_rule_validation(task_folder, variant_id, params)

  return params


def iter_lh_v1_task_folders(lh_v1_root: str | Path) -> list[Path]:
  """Return sorted task directories that contain task_template.json."""
  root = Path(lh_v1_root)
  if not root.is_dir():
    return []
  out: list[Path] = []
  for p in sorted(root.iterdir()):
    if p.is_dir() and (p / "task_template.json").is_file():
      out.append(p)
  return out


def load_eval_params_for_each_lh_v1_task(
    lh_v1_root: str | Path,
    variant_id: int = 1,
) -> dict[str, dict[str, Any] | None]:
  """Map a task directory name to custom_params, or None when init_data is absent."""
  result: dict[str, dict[str, Any] | None] = {}
  for folder in iter_lh_v1_task_folders(lh_v1_root):
    result[folder.name] = load_eval_params_from_task_template(folder, variant_id=variant_id)
  return result


def score_lh_v1_from_template(
    env: "interface.AsyncEnv",
    task_folder: str | Path,
    variant_id: int = 1,
) -> float:
  """Score a seeded device with lh_v1_scoring. The primary score matches TaskEval.is_successful."""
  from aw_imit.aw_task_imit.task_evals.long_horizon import lh_v1_scoring

  params = load_eval_params_from_task_template(task_folder, variant_id=variant_id)
  if not params:
    return 0.0
  return lh_v1_scoring.score_lh_v1(env, params)
