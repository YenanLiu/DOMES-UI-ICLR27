# Copyright 2025
"""GT cascade for SmsDavidClientsToContacts.

**GT 真源**：``expected_output.contacts.present`` 列出从 **David 的 target_messages（线索短信）**
中解析后、应**新添加**到通讯录的联系人，每个条目是 ``{"name": "...", "number": "..."}`` 对象。

``contacts_data.noise_contacts`` 仅用于环境播种与干扰；**不得**写入 ``present`` GT
（否则等价于要求 agent「添加」预置噪声联系人，与任务描述矛盾）。

Derivation → single ``contacts_state`` rule with ``present_name_number_pairs``:
  Each ``{name, number}`` pair is one independent TP/FN unit in Jaccard scoring.
  A contact is TP only if BOTH the display name AND the phone number match exactly.
  Extra contacts that are neither expected nor baseline-seeded count as FP.

``rule_validation`` 不在 ``task_template.json`` 里手写；由 :func:`enrich_task_template`
从 ``expected_output.contacts`` 注入 ``contacts_state``。
"""

from __future__ import annotations

import copy
from typing import Any

from aw_imit.gt_data_checking._generic_cascade import generic_validate_variant

TASK_TYPE = "SmsDavidClientsToContacts"


def _noise_contact_display_names(custom_params: dict[str, Any]) -> set[str]:
    cd = custom_params.get("contacts_data") or {}
    out: set[str] = set()
    for row in cd.get("noise_contacts") or []:
        if isinstance(row, dict):
            n = str(row.get("name", "")).strip()
            if n:
                out.add(n)
    return out


def _parse_present(contacts_block: dict[str, Any]) -> tuple[list[dict], list[str]]:
    """Return (name_number_pairs, display_names_only) from ``contacts.present``.

    Each item may be a ``{"name": ..., "number": ...}`` dict (preferred) or a
    plain string (legacy name-only format).  Dicts without a ``number`` field
    fall back to the name-only list.
    """
    pairs: list[dict] = []
    names_only: list[str] = []
    for x in contacts_block.get("present") or []:
        if isinstance(x, dict):
            n = str(x.get("name") or "").strip()
            ph = str(x.get("number") or "").strip()
            if n and ph:
                pairs.append({"name": n, "number": ph})
            elif n:
                names_only.append(n)
        elif str(x).strip():
            names_only.append(str(x).strip())
    return pairs, names_only


def rule_validation_from_expected_contacts(contacts_block: dict[str, Any]) -> dict[str, Any]:
    """``expected_output.contacts`` → single ``contacts_state`` rule.

    When ``present`` items are ``{name, number}`` dicts, the rule uses
    ``present_name_number_pairs`` so that BOTH the display name AND the phone
    number must match for a contact to count as a true positive.
    Falls back to ``present_display_names`` for plain-string items.
    ``absent`` (must-not-be-added contacts) is still supported.  ``starred_exact``
    must not appear in this task's expected_output.
    """
    pairs, names_only = _parse_present(contacts_block)
    absent = [str(x).strip() for x in (contacts_block.get("absent") or []) if str(x).strip()]
    rule: dict[str, Any] = {"kind": "contacts_state", "app": "contacts"}
    if pairs:
        rule["present_name_number_pairs"] = pairs
    if names_only:
        rule["present_display_names"] = names_only
    if absent:
        rule["absent_display_names"] = absent
    return {"scoring_mode": "app_jaccard", "rules": [rule]}


def enrich_task_template(data: dict[str, Any]) -> None:
    """Inject ``rule_validation`` from ``expected_output.contacts`` (in-place)."""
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
        eo = v.get("expected_output")
        if not isinstance(eo, dict):
            continue
        contacts = eo.get("contacts")
        if not isinstance(contacts, dict):
            continue
        cp["rule_validation"] = rule_validation_from_expected_contacts(contacts)


def cascade_validate_variant(variant: dict[str, Any]) -> list[str]:
    """Reject inline ``rule_validation``; ``present`` must not list noise-only seeds.

    Each item in ``present`` must be a ``{"name": ..., "number": ...}`` dict so that
    both the display name and phone number are validated for every contact.
    """
    errs: list[str] = []
    init = variant.get("init_data") or {}
    cp = init.get("custom_params")
    if not isinstance(cp, dict):
        return ["cascade: missing init_data.custom_params"]
    if "rule_validation" in cp:
        errs.append(
            "cascade: remove init_data.custom_params.rule_validation — "
            "use expected_output.contacts only; enrich derives rules"
        )

    eo = variant.get("expected_output")
    if not isinstance(eo, dict):
        return ["cascade: missing expected_output"]
    contacts = eo.get("contacts")
    if not isinstance(contacts, dict):
        errs.append("expected_output.contacts must be a dict")
        return errs

    raw_present = contacts.get("present") or []
    if not raw_present:
        errs.append(
            "expected_output.contacts.present must list at least one "
            "lead contact from target_messages"
        )

    pairs, names_only = _parse_present(contacts)

    # Validate each dict item has both name and number.
    for i, x in enumerate(raw_present):
        if isinstance(x, dict):
            if not str(x.get("name") or "").strip():
                errs.append(f"contacts.present[{i}] dict is missing 'name'")
            if not str(x.get("number") or "").strip():
                errs.append(
                    f"contacts.present[{i}] dict is missing 'number' — "
                    "each entry must include the phone number for validation"
                )
        # Plain strings are allowed (legacy), but we prefer dicts.

    if contacts.get("starred_exact") is not None:
        errs.append(
            "expected_output.contacts must not contain 'starred_exact' — "
            "this task adds contacts, not stars; remove the field"
        )

    # Noise contacts must not appear in present.
    noise = _noise_contact_display_names(cp)
    for item in raw_present:
        n = str(item.get("name") if isinstance(item, dict) else item).strip()
        if n in noise:
            errs.append(
                f"expected_output.contacts.present must not include pre-seeded "
                f"noise contact {n!r} — GT is SMS leads only, not contacts_data.noise_contacts"
            )

    # Verify derived rule contains present_name_number_pairs when pairs exist.
    if pairs:
        derived_rule = rule_validation_from_expected_contacts(contacts)
        rules = derived_rule.get("rules") or []
        if not any("present_name_number_pairs" in r for r in rules):
            errs.append("cascade: derived contacts_state rule is missing present_name_number_pairs")

    if errs:
        return errs

    fake = copy.deepcopy(variant)
    fake_cp = dict(cp)
    fake_cp["rule_validation"] = rule_validation_from_expected_contacts(contacts)
    fake["init_data"]["custom_params"] = fake_cp
    errs.extend(generic_validate_variant(fake))
    return errs


def cascade_validate_task_template(data: dict[str, Any]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    if str(data.get("task_type", "")) != TASK_TYPE:
        return {-1: [f"task_type mismatch: expected {TASK_TYPE!r}"]}
    for v in data.get("variants") or []:
        if isinstance(v, dict):
            out[int(v.get("variant_id", -1))] = cascade_validate_variant(v)
    return out
