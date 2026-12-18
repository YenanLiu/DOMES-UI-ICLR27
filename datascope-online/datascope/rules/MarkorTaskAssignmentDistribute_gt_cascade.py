# Copyright 2025
"""GT cascade for MarkorTaskAssignmentDistribute.

**Source of truth**: ``init_data.custom_params`` (Markor table + contacts + existing tasks).
``expected_output`` and ``rule_validation`` are **derived** (template JSON does not
hand-write ``rule_validation``).

Scoring scope (aligned with task goal):
  * **SMS**: one entry per table row — each (task name + deadline date) is ONE data
    point.  ``body_contains_all: [task_name, date]`` for every row; the SMS to an
    assignee must contain both fields together.  If the agent omits a task from the
    message, that row is FN.  If the agent sends extra messages to unexpected
    recipients, those are FP.
  * **Tasks**: one ``new_tasks_spec`` entry per table row (title substring,
    ``notes_must_contain`` = ``"Assigned to: <assignee>"`` which maps to the ``notes``
    DB column, and ``dueDate_exact`` in milliseconds UTC-midnight of the deadline).
    Pre-existing tasks in ``existing_tasks_in_app.database`` must not disappear.
  * **Not checked**: task importance/priority, SMS formatting, Markor file content.

``notes_must_contain`` maps to the ``notes`` field (``org.tasks`` DB column ``notes``).
``dueDate_exact`` is in milliseconds (same unit as the Tasks app DB ``dueDate`` column);
the cascade's ``_deadline_to_ms`` converts ISO date strings to ms-UTC-midnight.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

TASK_TYPE = "MarkorTaskAssignmentDistribute"


def _deadline_to_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _parse_assignment_table_ordered(content: str) -> list[tuple[str, str, str, str]]:
    """Table body rows in document order: (assignee, task, deadline, priority)."""
    rows: list[tuple[str, str, str, str]] = []
    for line in content.splitlines():
        line = line.strip()
        if not line.startswith("|") or "---" in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 6:
            continue
        assignee, task, deadline, priority = parts[1], parts[2], parts[3], parts[4]
        if assignee in ("Assignee", ""):
            continue
        rows.append((assignee, task, deadline, priority))
    return rows


def derive_expected_output(custom_params: dict[str, Any]) -> dict[str, Any]:
    """Derive expected_output from custom_params.

    Fields:
      sms_sent: list of {to, body_contains_all} — **one entry per table row**
        (one per task assignment).  Each entry's ``body_contains_all`` contains
        exactly [task_name, deadline_date] so that every (task + date) pair is
        scored as an independent data point in the Jaccard metric.
      tasks_new_specs: list of {title_substring, notes_must_contain, dueDate_exact}.
        ``notes_must_contain`` maps to the Tasks app ``notes`` DB column.
        ``dueDate_exact`` is Unix milliseconds (UTC midnight of the deadline date).
      preserved_task_title_substrings: titles of pre-existing tasks that must not disappear.
    """
    mf = custom_params.get("markor_file") or {}
    content = str(mf.get("content", ""))
    table_rows = _parse_assignment_table_ordered(content)

    contacts = custom_params.get("contacts_data") or {}
    cmap = {
        str(c.get("name", "")): str(c.get("number", ""))
        for c in contacts.get("target_contacts") or []
    }

    # One SMS entry per table row: body_contains_all = [task_name, date].
    sms_sent: list[dict[str, Any]] = []
    for assignee, task, deadline, _priority in table_rows:
        num = cmap.get(assignee)
        if not num:
            continue
        sms_sent.append(
            {
                "to": f"{assignee} ({num})",
                "body_contains_all": [task, deadline],
            }
        )

    tasks_new_specs: list[dict[str, Any]] = []
    for assignee, task, deadline, _priority in table_rows:
        tasks_new_specs.append(
            {
                "title_substring": task,
                "notes_must_contain": f"Assigned to: {assignee}",
                "dueDate_exact": _deadline_to_ms(deadline),
            }
        )

    existing = custom_params.get("existing_tasks_in_app") or {}
    db = list(existing.get("database") or [])
    preserved = [str(row.get("title", "")) for row in db if row.get("title")]

    return {
        "sms_sent": sms_sent,
        "tasks_new_specs": tasks_new_specs,
        "preserved_task_title_substrings": preserved,
    }


def build_rule_validation(expected_output: dict[str, Any]) -> dict[str, Any]:
    """SMS（按人 + body_contains_all）+ Tasks（逐条 + 预置）；不含 markor_file，不检查优先级。"""
    rules: list[dict[str, Any]] = []

    for row in expected_output.get("sms_sent") or []:
        to_field = str(row.get("to", ""))
        m = re.search(r"\((\+[0-9]+)\)", to_field)
        addr = m.group(1) if m else ""
        if not addr:
            continue
        rules.append(
            {
                "kind": "sms_sent",
                "app": "sms",
                "address": addr,
                "body_contains_all": list(row.get("body_contains_all") or []),
            }
        )

    specs = list(expected_output.get("tasks_new_specs") or [])
    preserved = list(expected_output.get("preserved_task_title_substrings") or [])
    rules.append(
        {
            "kind": "tasks_state",
            "app": "tasks",
            "new_tasks_spec": specs,
            "preserved_task_title_substrings": preserved,
        }
    )

    return {"scoring_mode": "app_jaccard", "rules": rules}


def enrich_task_template(data: dict[str, Any]) -> None:
    if str(data.get("task_type", "")) != TASK_TYPE:
        return
    for v in data.get("variants") or []:
        if not isinstance(v, dict):
            continue
        init = v.get("init_data")
        if not isinstance(init, dict):
            continue
        cp = init.get("custom_params")
        if not isinstance(cp, dict):
            continue
        eo = derive_expected_output(cp)
        v["expected_output"] = eo
        cp["rule_validation"] = build_rule_validation(eo)


def _norm(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]
    derived = derive_expected_output(cp)
    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]
    if _norm(derived) != _norm(eo):
        return [
            f"cascade: expected_output != derive_expected_output(custom_params)\n"
            f"  want: {_norm(derived)}\n"
            f"  got:  {_norm(eo)}"
        ]
    if "rule_validation" in cp:
        return ["cascade: remove custom_params.rule_validation — derived from EO"]
    return []


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
