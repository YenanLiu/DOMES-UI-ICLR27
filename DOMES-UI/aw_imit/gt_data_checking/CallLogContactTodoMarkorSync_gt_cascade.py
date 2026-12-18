# Copyright 2025
"""GT cascade for CallLogContactTodoMarkorSync.

Source of truth: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself never stores ``rule_validation``.

Derivation mapping (expected_output → rule_validation):

  ``expected_output.markor`` → ``markor_file`` rule:
    - ``must_contain_substrings`` = ``[header_line] + exact_data_rows``
      (injector joins these with \\n to produce the file; the first item is
      treated as the header and skipped by the Jaccard row-counter)
    - ``exact_data_rows`` = rows that must be present in the file after deletion
      (FP = spuriously retained lines; FN = over-deleted lines)

  ``expected_output.tasks`` → ``tasks_state`` rule with ``new_tasks_spec``:
    - ``title`` (list[str]): all strings must appear in the task title
      (native Tasks DB field name, contains semantics)
    - ``dueDate`` (int): exact due-date timestamp (ms); must equal noon on the
      day after tomorrow relative to the frozen device clock
      (Oct 17 2023 12:00 UTC = 1697544000000 ms)
    Legacy aliases ``title_substrings`` / ``title_substring`` / ``dueDate_exact``
    are also accepted for backward compat.

Scoring semantics (app_jaccard, 2 app buckets = markor + tasks):
  Jaccard = TP / (TP + FP + FN) per bucket; final = average of buckets.
  - Markor bucket uses exact_data_rows item-level TP/FP/FN:
      TP  = correctly retained lines (Gamma kept)
      FP  = spuriously retained lines (Acme/Beta not deleted = under-deletion)
      FN  = incorrectly deleted lines (Gamma also deleted = over-deletion)
  - Tasks bucket uses new_tasks_spec item-level TP/FP/FN:
      TP  = task created whose title contains all title_substrings AND has the
            correct dueDate_exact (name in title + phone in title + correct due = 1 TP)
      FP  = extra tasks created that don't match any spec
      FN  = required tasks not created, or title missing name/phone, or wrong due date
"""

from __future__ import annotations

import copy
from typing import Any

from aw_imit.gt_data_checking._generic_cascade import generic_cascade_validate_task_template

TASK_TYPE = "CallLogContactTodoMarkorSync"


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine."""
    rules: list[dict[str, Any]] = []

    markor = expected_output.get("markor") or {}
    file_name = str(markor.get("file_name") or "").strip()
    header_line = str(markor.get("header_line") or "").strip()
    exact_rows = [str(r) for r in (markor.get("exact_data_rows") or []) if str(r).strip()]
    if file_name:
        rule: dict[str, Any] = {
            "kind": "markor_file",
            "app": "markor",
            "file_name": file_name,
        }
        if exact_rows:
            # must_contain_substrings[0] = header; [1:] = data rows.
            # The injector joins these with \n to write the file; the Jaccard
            # row-counter skips the first non-empty line as a header, so only
            # [1:] participates in TP/FP/FN comparison.
            must_contain = ([header_line] if header_line else []) + exact_rows
            rule["must_contain_substrings"] = must_contain
            rule["exact_data_rows"] = exact_rows
        rules.append(rule)

    tasks = expected_output.get("tasks") or {}
    raw_specs = list(tasks.get("new_task_specs") or [])
    derived_specs: list[dict[str, Any]] = []
    for s in raw_specs:
        if not isinstance(s, dict):
            continue
        spec: dict[str, Any] = {}
        # Native Tasks DB field names (title, dueDate, notes).
        title_native = s.get("title")
        if title_native is not None:
            spec["title"] = title_native
        due_native = s.get("dueDate")
        if due_native is not None:
            spec["dueDate"] = int(due_native)
        notes_native = s.get("notes")
        if notes_native is not None:
            spec["notes"] = notes_native
        # Legacy alias fields — kept for backward compat.
        title_subs = [str(x) for x in (s.get("title_substrings") or []) if str(x).strip()]
        if title_subs:
            spec["title_substrings"] = title_subs
        title_sub = str(s.get("title_substring") or "").strip()
        if title_sub:
            spec["title_substring"] = title_sub
        notes_must = s.get("notes_must_contain")
        if notes_must is not None:
            spec["notes_must_contain"] = notes_must
        due_exact = s.get("dueDate_exact")
        if due_exact is not None:
            spec["dueDate_exact"] = int(due_exact)
        derived_specs.append(spec)
    if derived_specs:
        rules.append(
            {
                "kind": "tasks_state",
                "app": "tasks",
                "new_tasks_spec": derived_specs,
            }
        )

    return {
        "scoring_mode": "app_jaccard",
        "rules": rules,
    }


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` into ``custom_params`` from ``expected_output`` (in-place).

    Called by ``dispatch.enrich_lh_task_template`` before any scoring or validation.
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


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate a single variant dict; return error list (empty = ok).

    Assumes ``enrich_task_template`` has already been called.
    """
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    # Validate markor section
    markor = eo.get("markor")
    if not isinstance(markor, dict):
        errs.append("expected_output.markor must be a dict")
    else:
        allowed_markor = {"file_name", "header_line", "exact_data_rows"}
        extra = set(markor.keys()) - allowed_markor
        if extra:
            errs.append(
                f"expected_output.markor: only {sorted(allowed_markor)!r} allowed, "
                f"remove {sorted(extra)!r}"
            )
        if not markor.get("file_name"):
            errs.append("expected_output.markor.file_name must be non-empty")
        exact_rows = markor.get("exact_data_rows")
        if not isinstance(exact_rows, list) or not exact_rows:
            errs.append("expected_output.markor.exact_data_rows must be a non-empty list")

    # Validate tasks section
    tasks = eo.get("tasks")
    if not isinstance(tasks, dict):
        errs.append("expected_output.tasks must be a dict")
    else:
        allowed_tasks = {"new_task_specs"}
        extra = set(tasks.keys()) - allowed_tasks
        if extra:
            errs.append(
                f"expected_output.tasks: only {sorted(allowed_tasks)!r} allowed, "
                f"remove {sorted(extra)!r}"
            )
        specs = tasks.get("new_task_specs")
        if not isinstance(specs, list) or not specs:
            errs.append("expected_output.tasks.new_task_specs must be a non-empty list")
        else:
            allowed_spec_keys = {
                # Native Tasks DB field names (preferred).
                "title",
                "dueDate",
                "notes",
                # Legacy aliases.
                "title_substring",
                "title_substrings",
                "notes_must_contain",
                "dueDate_exact",
                "importance_exact",
            }
            for j, spec in enumerate(specs):
                if not isinstance(spec, dict):
                    errs.append(f"expected_output.tasks.new_task_specs[{j}] must be a dict")
                    continue
                extra_spec = set(spec.keys()) - allowed_spec_keys
                if extra_spec:
                    errs.append(
                        f"expected_output.tasks.new_task_specs[{j}]: "
                        f"unexpected keys {sorted(extra_spec)!r}"
                    )
                title_native = spec.get("title")
                title_subs = spec.get("title_substrings")
                title_sub = spec.get("title_substring")
                has_title = bool(title_native or title_subs or title_sub)
                if not has_title:
                    errs.append(
                        f"expected_output.tasks.new_task_specs[{j}]: "
                        "must have 'title', 'title_substrings', or 'title_substring'"
                    )
                if title_native is not None:
                    if isinstance(title_native, list):
                        if not title_native:
                            errs.append(
                                f"expected_output.tasks.new_task_specs[{j}].title "
                                "list must be non-empty"
                            )
                    elif not isinstance(title_native, str) or not title_native.strip():
                        errs.append(
                            f"expected_output.tasks.new_task_specs[{j}].title "
                            "must be a non-empty str or non-empty list"
                        )
                if title_subs is not None:
                    if not isinstance(title_subs, list) or not title_subs:
                        errs.append(
                            f"expected_output.tasks.new_task_specs[{j}].title_substrings "
                            "must be a non-empty list"
                        )

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants in ``data``.

    Calls ``enrich_task_template`` first to inject ``rule_validation``,
    then validates each variant using both task-specific and generic checks.
    """
    d = copy.deepcopy(data)
    enrich_task_template(d)
    out: dict[int, list[str]] = {}
    if str(d.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    for v in d.get("variants") or []:
        if not isinstance(v, dict):
            continue
        vid = int(v.get("variant_id", -1))
        specific = cascade_validate_variant(v)
        generic = generic_cascade_validate_task_template(
            {"task_type": TASK_TYPE, "variants": [v]},
            TASK_TYPE,
        ).get(vid, [])
        merged = list(dict.fromkeys(specific + generic))
        out[vid] = merged
    return out
