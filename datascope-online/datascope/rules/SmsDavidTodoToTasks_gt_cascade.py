# Copyright 2025
"""GT cascade for SmsDavidTodoToTasks.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself never stores ``rule_validation``.

Derivation mapping (expected_output → rule_validation):
  **仅** ``expected_output.tasks`` → 单条 ``tasks_state``（``new_tasks_spec``：标题子串、截止、紧急程度、备注等）。
  不写 ``download_file_gt``：参考文件由 ``custom_params.task_reference_file`` 播种即可，不参与评测。
  optional ``preserved_title_substrings`` / ``min_new_task_count`` 仍支持，默认省略；预置任务由 init 保留，
  实机 Jaccard FP 由 ``jaccard_fp_baseline`` 扣播种快照；``eval_flow_options.clear_all_skip_kinds`` 可跳过
  ``tasks_state`` 清空以保留预置行。
"""

from __future__ import annotations

import json
from typing import Any

TASK_TYPE = "SmsDavidTodoToTasks"


def _download_rule_from_gt(block: dict[str, Any]) -> dict[str, Any] | None:
    rel = str(block.get("relative_or_abs") or "").strip()
    if not rel:
        return None
    subs = [str(x) for x in (block.get("must_contain_substrings") or []) if str(x).strip()]
    return {
        "kind": "download_file",
        "app": "files",
        "relative_or_abs": rel,
        "must_contain_substrings": subs,
    }


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine."""
    rules: list[dict[str, Any]] = []

    df = expected_output.get("download_file_gt")
    if isinstance(df, dict):
        dr = _download_rule_from_gt(df)
        if dr:
            rules.append(dr)

    tasks = expected_output.get("tasks") or {}
    specs = list(tasks.get("new_task_specs") or [])
    preserved = list(tasks.get("preserved_title_substrings") or [])
    min_count = int(tasks.get("min_new_task_count") or 0)

    task_rule: dict[str, Any] = {
        "kind": "tasks_state",
        "app": "tasks",
        "new_tasks_spec": specs,
    }
    if preserved:
        task_rule["preserved_task_title_substrings"] = preserved
    if min_count > 0:
        task_rule["min_new_task_count"] = min_count
    rules.append(task_rule)
    return {
        "scoring_mode": "app_jaccard",
        "rules": rules,
    }


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` into ``custom_params`` from ``expected_output`` (in-place).

    Called by ``dispatch.enrich_dc_task_template`` before any scoring or validation.
    """
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for v in data.get("variants") or []:
        if not isinstance(v, dict):
            continue
        eo = v.get("expected_output")
        if not isinstance(eo, dict):
            continue
        init = v.get("init_data")
        if not isinstance(init, dict):
            continue
        cp = init.get("custom_params")
        if not isinstance(cp, dict):
            cp = {}
            init["custom_params"] = cp
        cp["rule_validation"] = derive_rule_validation(eo)


def derive_expected_output(custom_params: dict[str, Any]) -> dict[str, Any]:
    """Read ``rule_validation`` (after enrichment) and return ``expected_output`` shape."""
    rv = custom_params.get("rule_validation") or {}
    tasks_payload: dict[str, Any] = {
        "min_new_task_count": 0,
        "new_task_specs": [],
        "preserved_title_substrings": [],
    }
    download_payload: dict[str, Any] | None = None

    for r in rv.get("rules") or []:
        if not isinstance(r, dict):
            continue
        if r.get("kind") == "tasks_state":
            specs = [
                {k: v for k, v in s.items()}
                for s in (r.get("new_tasks_spec") or [])
                if isinstance(s, dict)
            ]
            tasks_payload = {
                "min_new_task_count": int(r.get("min_new_task_count") or 0),
                "new_task_specs": specs,
                "preserved_title_substrings": list(r.get("preserved_task_title_substrings") or []),
            }
        elif r.get("kind") == "download_file":
            rel = str(r.get("relative_or_abs") or "").strip()
            if rel:
                download_payload = {
                    "relative_or_abs": rel,
                    "must_contain_substrings": list(r.get("must_contain_substrings") or []),
                }

    out: dict[str, Any] = {"tasks": tasks_payload}
    if download_payload:
        out["download_file_gt"] = download_payload
    return out


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def _norm_download_gt(block: dict[str, Any]) -> dict[str, Any]:
    """Strip doc-only keys; comparable payload for round-trip."""
    rel = str(block.get("relative_or_abs") or "").strip()
    subs = sorted(str(x) for x in (block.get("must_contain_substrings") or []) if str(x).strip())
    return {"relative_or_abs": rel, "must_contain_substrings": subs}


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate a single variant dict; return list of error strings (empty = ok).

    Assumes ``enrich_task_template`` has already been called so that
    ``custom_params.rule_validation`` exists.
    """
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]
    eo_tasks = eo.get("tasks")
    if not isinstance(eo_tasks, dict):
        return ["cascade: expected_output.tasks is missing or not a dict"]

    if not (eo_tasks.get("new_task_specs") or []):
        errs.append("cascade: expected_output.tasks.new_task_specs is empty")

    min_c = int(eo_tasks.get("min_new_task_count") or 0)
    n_specs = len(eo_tasks.get("new_task_specs") or [])
    n_preserved = len(eo_tasks.get("preserved_title_substrings") or [])
    if min_c and min_c != n_specs + n_preserved:
        errs.append(
            f"min_new_task_count={min_c} != len(new_task_specs)={n_specs}"
            f" + len(preserved_title_substrings)={n_preserved}"
        )

    eo_df = eo.get("download_file_gt")
    if isinstance(eo_df, dict) and str(eo_df.get("relative_or_abs") or "").strip():
        subs = eo_df.get("must_contain_substrings") or []
        if not subs:
            errs.append("cascade: download_file_gt.must_contain_substrings is empty")

    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return errs + ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict):
        errs.append(
            "cascade: rule_validation not found in custom_params (was enrich_task_template called?)"
        )
        return errs

    derived = derive_expected_output(cp)
    derived_tasks = derived.get("tasks", {})

    def _spec_key(s: Any) -> str:
        return json.dumps(s, sort_keys=True, ensure_ascii=False) if isinstance(s, dict) else str(s)

    derived_specs_sorted = sorted(derived_tasks.get("new_task_specs") or [], key=_spec_key)
    eo_specs_sorted = sorted(eo_tasks.get("new_task_specs") or [], key=_spec_key)
    if _norm(derived_specs_sorted) != _norm(eo_specs_sorted):
        errs.append(
            f"round-trip new_task_specs mismatch:\n"
            f"  derived={_norm(derived_specs_sorted)}\n"
            f"  template={_norm(eo_specs_sorted)}"
        )

    derived_preserved = sorted(
        str(x) for x in (derived_tasks.get("preserved_title_substrings") or [])
    )
    eo_preserved = sorted(str(x) for x in (eo_tasks.get("preserved_title_substrings") or []))
    if derived_preserved != eo_preserved:
        errs.append(
            f"round-trip preserved_title_substrings mismatch: "
            f"derived={derived_preserved!r} != template={eo_preserved!r}"
        )

    if isinstance(eo_df, dict) and str(eo_df.get("relative_or_abs") or "").strip():
        dd = derived.get("download_file_gt")
        if not isinstance(dd, dict):
            errs.append("cascade: expected download_file_gt from rule_validation round-trip")
        else:
            if _norm(_norm_download_gt(eo_df)) != _norm(_norm_download_gt(dd)):
                errs.append(
                    f"round-trip download_file_gt mismatch: derived={dd!r} vs template norm={_norm_download_gt(eo_df)!r}"
                )

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants in ``data``.

    Calls ``enrich_task_template`` first to inject ``rule_validation``,
    then validates each variant.
    """
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
