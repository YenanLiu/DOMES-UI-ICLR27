# Copyright 2025
"""GT cascade for SmsDavidBugfixToCalendar.

**Source of truth**: ``expected_output`` in ``task_template.json``.

``rule_validation`` is **auto-derived** from ``expected_output`` by
``enrich_task_template`` — the template itself must **never** store
``rule_validation`` in ``init_data.custom_params``.

Derivation mapping (expected_output → rule_validation):

  ``expected_output.calendar_events``::

      {
          "min_event_count": 3,
          "titles_must_contain": ["fix", "auth", "checkout", "payment"],
          "events_required": [
              {
                  "title_contains": "auth",
                  "description_contains_all": ["1 open", "low"]
              },
              ...
          ]
      }

  Cascade derives a single ``calendar_state`` rule that merges the three
  constraints: global title keyword check, minimum event count, and per-event
  title/description anchors.
"""

from __future__ import annotations

import json
from typing import Any

TASK_TYPE = "SmsDavidBugfixToCalendar"


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Convert ``expected_output`` → ``rule_validation`` for the scoring engine."""
    cal = expected_output.get("calendar_events") or {}
    rule: dict[str, Any] = {"kind": "calendar_state"}

    mec = cal.get("min_event_count")
    if isinstance(mec, int) and mec > 0:
        rule["min_event_count"] = mec

    tmc = [str(x).strip() for x in (cal.get("titles_must_contain") or []) if str(x).strip()]
    if tmc:
        rule["titles_must_contain"] = tmc

    specs: list[dict[str, Any]] = []
    for s in cal.get("events_required") or []:
        if not isinstance(s, dict):
            continue
        spec: dict[str, Any] = {}
        if s.get("title_contains"):
            spec["title_contains"] = str(s["title_contains"])
        if s.get("title_must_contain_all"):
            spec["title_must_contain_all"] = list(s["title_must_contain_all"])
        dca = [str(x).strip() for x in (s.get("description_contains_all") or []) if str(x).strip()]
        if dca:
            spec["description_contains_all"] = dca
        ts = s.get("start_ts_exact")
        if ts is not None and int(ts) != 0:
            spec["start_ts_exact"] = int(ts)
        if spec:
            specs.append(spec)
    if specs:
        rule["events_required"] = specs

    return {"scoring_mode": "app_jaccard", "rules": [rule]}


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` from ``expected_output`` into ``custom_params`` (in-place)."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for v in data.get("variants") or []:
        if not isinstance(v, dict):
            continue
        eo = v.get("expected_output")
        if not isinstance(eo, dict):
            continue
        init = v.setdefault("init_data", {})
        cp = init.setdefault("custom_params", {})
        cp["rule_validation"] = derive_rule_validation(eo)


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Validate one variant (call after ``enrich_task_template``)."""
    errs: list[str] = []

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]

    cal = eo.get("calendar_events")
    if not isinstance(cal, dict):
        errs.append("cascade: expected_output.calendar_events must be a dict")
    else:
        if not isinstance(cal.get("min_event_count"), int) or cal["min_event_count"] <= 0:
            errs.append(
                "cascade: expected_output.calendar_events.min_event_count must be a positive int"
            )
        specs = cal.get("events_required")
        if not isinstance(specs, list) or not specs:
            errs.append(
                "cascade: expected_output.calendar_events.events_required must be a non-empty list"
            )
        else:
            for i, s in enumerate(specs):
                if not isinstance(s, dict):
                    errs.append(f"cascade: calendar_events.events_required[{i}] not a dict")
                    continue
                if not (s.get("title_contains") or s.get("title_must_contain_all")):
                    errs.append(
                        f"cascade: calendar_events.events_required[{i}] has no title constraint"
                    )

    if "rule_validation" in eo:
        errs.append("cascade: expected_output must not contain legacy field 'rule_validation'")

    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return errs + ["cascade: missing init_data.custom_params"]

    rv = cp.get("rule_validation")
    if not isinstance(rv, dict) or not rv.get("rules"):
        errs.append("cascade: rule_validation not injected (was enrich_task_template called?)")
        return errs

    synthetic = derive_rule_validation(eo)
    if _norm(rv) != _norm(synthetic):
        errs.append("cascade: rule_validation JSON != derive_rule_validation(expected_output)")

    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    """Return ``{variant_id: [errors]}`` for all variants."""
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    enrich_task_template(data)
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
