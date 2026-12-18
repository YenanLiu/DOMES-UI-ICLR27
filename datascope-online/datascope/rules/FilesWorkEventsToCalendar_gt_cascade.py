# Copyright 2025
"""GT cascade for FilesWorkEventsToCalendar.

``expected_output`` format::

    {
        "calendar_events": {
            "events_required": [
                {
                    "title_must_contain_all": ["[Work]", "Deploy hotfix"],
                    "start_ts_exact": 1697623200,
                    "location_contains": "Server Room"
                },
                ...
            ]
        }
    }

Each spec key maps directly to ``_event_matches_calendar_spec``:
- ``title_must_contain_all``: list of substrings that must all appear in the title.
- ``title_contains``: single substring that must appear in the title.
- ``start_ts_exact``: Unix-second timestamp; must match exactly.
- ``location_contains``: substring that must appear in the location field.
- ``description_contains_all`` / ``description_contains_any``: description checks.

An event is correct only when ALL specified fields match (title, time, and
location must all be right for the event to count as a true positive).

``enrich_task_template`` derives ``rule_validation`` (one ``calendar_state`` rule
with all ``events_required`` specs) from ``expected_output`` and injects it into
each variant's ``init_data.custom_params``.
"""

from __future__ import annotations

from typing import Any

from datascope.rules._generic_cascade import generic_cascade_validate_task_template

TASK_TYPE = "FilesWorkEventsToCalendar"


def derive_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """Build ``rule_validation`` from ``expected_output.calendar_events``.

    Each entry in ``events_required`` becomes one spec inside a single
    ``calendar_state`` rule; extra calendar events on the device count as FP
    via ``_jaccard_calendar_state_items``.
    """
    cal = expected_output.get("calendar_events") or {}
    raw_specs = cal.get("events_required") or []

    specs: list[dict[str, Any]] = []
    for s in raw_specs:
        if not isinstance(s, dict):
            continue
        spec: dict[str, Any] = {}
        if s.get("title_must_contain_all"):
            spec["title_must_contain_all"] = list(s["title_must_contain_all"])
        if s.get("title_contains"):
            spec["title_contains"] = str(s["title_contains"])
        ts = s.get("start_ts_exact")
        if ts is not None and int(ts) != 0:
            spec["start_ts_exact"] = int(ts)
        loc = s.get("location_contains")
        if loc and str(loc).strip():
            spec["location_contains"] = str(loc).strip()
        for k in ("description_contains_all", "description_contains_any"):
            if s.get(k):
                spec[k] = list(s[k])
        specs.append(spec)

    return {
        "scoring_mode": "app_jaccard",
        "rules": [
            {
                "kind": "calendar_state",
                "events_required": specs,
            }
        ],
    }


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` derived from ``expected_output`` into each variant."""
    for variant in data.get("variants") or []:
        if not isinstance(variant, dict):
            continue
        eo = variant.get("expected_output") or {}
        if not isinstance(eo, dict) or not eo.get("calendar_events"):
            continue
        init = variant.setdefault("init_data", {})
        cp = init.setdefault("custom_params", {})
        if "rule_validation" not in cp:
            cp["rule_validation"] = derive_rule_validation(eo)


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    enrich_task_template(data)
    return generic_cascade_validate_task_template(data, TASK_TYPE)
