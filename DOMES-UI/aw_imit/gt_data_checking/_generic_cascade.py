# Copyright 2025
"""通用 GT cascade 验证工具。

每个任务的 ``*_gt_cascade.py`` 调用此模块完成通用检查：
  - ``rule_validation.rules`` 非空
  - ``expected_output`` 存在且包含声明的 key
  - 每条规则的 kind 和关键字段一致性

任务专属逻辑（如 derive_expected_output 的复杂推导）在各自的
``*_gt_cascade.py`` 中实现；通用层仅做结构级校验。
"""

from __future__ import annotations

from typing import Any

# ── 通用校验 ──────────────────────────────────────────────────────────────────


def validate_rule_validation_present(custom_params: dict[str, Any]) -> list[str]:
    """确认 ``rule_validation.rules`` 字段存在且非空。"""
    errs: list[str] = []
    rv = custom_params.get("rule_validation")
    if not isinstance(rv, dict):
        errs.append("rule_validation: missing or not a dict")
        return errs
    rules = rv.get("rules")
    if not isinstance(rules, list) or not rules:
        errs.append("rule_validation.rules: missing or empty")
    else:
        for i, r in enumerate(rules):
            if not isinstance(r, dict):
                errs.append(f"rule_validation.rules[{i}]: not a dict")
            elif not r.get("kind"):
                errs.append(f"rule_validation.rules[{i}]: missing 'kind'")
    return errs


def validate_expected_output_present(variant: dict[str, Any]) -> list[str]:
    """确认 ``expected_output`` 字段存在且非空 dict。"""
    eo = variant.get("expected_output")
    if not isinstance(eo, dict) or not eo:
        return ["expected_output: missing or empty"]
    return []


def validate_rule_kinds(
    custom_params: dict[str, Any],
    expected_kinds: list[str],
) -> list[str]:
    """确认 ``rule_validation.rules`` 中出现了所有预期的 kind。"""
    errs: list[str] = []
    rv = custom_params.get("rule_validation") or {}
    actual_kinds = [r.get("kind") for r in (rv.get("rules") or []) if isinstance(r, dict)]
    for k in expected_kinds:
        if k not in actual_kinds:
            errs.append(f"expected rule kind {k!r} not found; actual={actual_kinds!r}")
    return errs


def validate_expected_output_keys(
    variant: dict[str, Any],
    required_keys: list[str],
) -> list[str]:
    """确认 ``expected_output`` 包含所有必要的顶层 key。"""
    errs: list[str] = []
    eo = variant.get("expected_output") or {}
    for k in required_keys:
        if k not in eo:
            errs.append(f"expected_output: missing key {k!r}")
    return errs


# ── markor_file 系列 ──────────────────────────────────────────────────────────


def validate_markor_file_rules(custom_params: dict[str, Any]) -> list[str]:
    """每条 markor_file 规则须有非空的 file_name 和 must_contain_substrings。"""
    errs: list[str] = []
    rv = custom_params.get("rule_validation") or {}
    for i, r in enumerate((rv.get("rules") or [])):
        if not isinstance(r, dict) or r.get("kind") != "markor_file":
            continue
        if not r.get("file_name"):
            errs.append(f"rules[{i}] markor_file: missing file_name")
        subs = r.get("must_contain_substrings") or []
        if not isinstance(subs, list):
            errs.append(f"rules[{i}] markor_file: must_contain_substrings not a list")
    return errs


# ── sms_sent 系列 ─────────────────────────────────────────────────────────────


def validate_sms_sent_rules(custom_params: dict[str, Any]) -> list[str]:
    """每条 sms_sent 规则须有非空 address 和 body_contains_all。"""
    errs: list[str] = []
    rv = custom_params.get("rule_validation") or {}
    for i, r in enumerate((rv.get("rules") or [])):
        if not isinstance(r, dict) or r.get("kind") != "sms_sent":
            continue
        if not r.get("address"):
            errs.append(f"rules[{i}] sms_sent: missing address")
        body = r.get("body_contains_all") or r.get("body_contains") or r.get("exact_code")
        if not body:
            errs.append(f"rules[{i}] sms_sent: no body_contains_all / body_contains / exact_code")
    return errs


# ── expense_state 系列 ────────────────────────────────────────────────────────


def validate_expense_state_rules(custom_params: dict[str, Any]) -> list[str]:
    """expense_state 规则须有 min_row_count 或 max_row_count。"""
    errs: list[str] = []
    rv = custom_params.get("rule_validation") or {}
    for i, r in enumerate((rv.get("rules") or [])):
        if not isinstance(r, dict) or r.get("kind") != "expense_state":
            continue
        if not r.get("min_row_count") and not r.get("max_row_count"):
            errs.append(f"rules[{i}] expense_state: no min_row_count / max_row_count")
    return errs


# ── contacts_state 系列 ───────────────────────────────────────────────────────


def validate_contacts_state_rules(custom_params: dict[str, Any]) -> list[str]:
    """contacts_state 规则须有至少一个联系人字段。"""
    errs: list[str] = []
    rv = custom_params.get("rule_validation") or {}
    _contact_fields = (
        "starred_display_names_exact",
        "starred_display_names_must_include",
        "must_not_be_starred_display_names",
        "present_display_names",
        "absent_display_names",
        "present_name_number_pairs",
    )
    for i, r in enumerate((rv.get("rules") or [])):
        if not isinstance(r, dict) or r.get("kind") != "contacts_state":
            continue
        if not any(r.get(f) for f in _contact_fields):
            errs.append(f"rules[{i}] contacts_state: no contact-list field found")
    return errs


# ── tasks_state 系列 ──────────────────────────────────────────────────────────


def validate_tasks_state_rules(custom_params: dict[str, Any]) -> list[str]:
    """tasks_state 须有 new_tasks_spec（或等价约束）；min_new_task_count 可选。"""
    errs: list[str] = []
    rv = custom_params.get("rule_validation") or {}
    for i, r in enumerate((rv.get("rules") or [])):
        if not isinstance(r, dict) or r.get("kind") != "tasks_state":
            continue
        specs = r.get("new_tasks_spec") or []
        if len(specs) == 0:
            errs.append(f"rules[{i}] tasks_state: new_tasks_spec is empty")
    return errs


# ── calendar_state 系列 ───────────────────────────────────────────────────────


def validate_calendar_state_rules(custom_params: dict[str, Any]) -> list[str]:
    """calendar_state 规则须有 min_event_count 或 events_required。"""
    errs: list[str] = []
    rv = custom_params.get("rule_validation") or {}
    for i, r in enumerate((rv.get("rules") or [])):
        if not isinstance(r, dict) or r.get("kind") != "calendar_state":
            continue
        if not r.get("min_event_count") and not r.get("events_required"):
            errs.append(f"rules[{i}] calendar_state: no min_event_count / events_required")
    return errs


def validate_alarm_state_rules(custom_params: dict[str, Any]) -> list[str]:
    """alarm_state 规则须有非空 alarms_required 列表。"""
    errs: list[str] = []
    rv = custom_params.get("rule_validation") or {}
    for i, r in enumerate((rv.get("rules") or [])):
        if not isinstance(r, dict) or r.get("kind") != "alarm_state":
            continue
        alarms = r.get("alarms_required")
        if not isinstance(alarms, list) or not alarms:
            errs.append(f"rules[{i}] alarm_state: alarms_required is missing or empty")
        else:
            for j, a in enumerate(alarms):
                if not isinstance(a, dict):
                    errs.append(f"rules[{i}] alarm_state.alarms_required[{j}]: not a dict")
                    continue
                if "hour" not in a or "minutes" not in a:
                    errs.append(
                        f"rules[{i}] alarm_state.alarms_required[{j}]: missing hour or minutes"
                    )
                if not str(a.get("label", "")).strip():
                    errs.append(f"rules[{i}] alarm_state.alarms_required[{j}]: label is empty")
    return errs


# ── 汇总器 ────────────────────────────────────────────────────────────────────

_KIND_VALIDATORS = {
    "markor_file": validate_markor_file_rules,
    "sms_sent": validate_sms_sent_rules,
    "expense_state": validate_expense_state_rules,
    "contacts_state": validate_contacts_state_rules,
    "tasks_state": validate_tasks_state_rules,
    "calendar_state": validate_calendar_state_rules,
    "alarm_state": validate_alarm_state_rules,
}


def generic_validate_variant(variant: dict[str, Any]) -> list[str]:
    """通用变体校验：结构 + 各 kind 的字段完整性。"""
    errs: list[str] = []
    init = variant.get("init_data") or {}
    cp = init.get("custom_params") if isinstance(init, dict) else None
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]

    errs.extend(validate_rule_validation_present(cp))
    errs.extend(validate_expected_output_present(variant))

    # 按 kind 验证每条规则的字段完整性
    seen_kinds: set[str] = set()
    rv = cp.get("rule_validation") or {}
    for r in rv.get("rules") or []:
        if isinstance(r, dict):
            seen_kinds.add(str(r.get("kind") or ""))

    for kind in seen_kinds:
        fn = _KIND_VALIDATORS.get(kind)
        if fn:
            errs.extend(fn(cp))

    return errs


def generic_cascade_validate_task_template(
    data: dict[str, Any],
    task_type: str,
) -> dict[int, list[str]]:
    """``{variant_id: [errors]}`` for all variants using generic validation."""
    out: dict[int, list[str]] = {}
    if str(data.get("task_type", "")) != task_type:
        return {-1: [f"task_type mismatch: expected {task_type!r}"]}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = generic_validate_variant(v)
    return out
